//! Playback + live processing. The sound card thread (or, without one, the window thread)
//! pulls audio through the Calmwave processor.
//!
//! The window and the sound card thread share one `Engine` behind a mutex. Two rules keep the
//! sound from stuttering: the window only ever holds the lock for a few microseconds (anything
//! big, such as dropping an old recording or building a processor, is done outside it), and the
//! sound card thread never waits for it for long: after half a millisecond it plays silence for
//! that one buffer and counts a dropout instead.

use crate::applog;
use crate::wavio::Clip;
use calmwave_dsp::{Processor, Settings};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};
use std::time::{Duration, Instant};

pub struct Engine {
    pub clip: Option<Arc<Clip>>,
    pub pos: usize,
    pub playing: bool,
    pub looping: bool,
    pub processor: Processor,
    pub rate: u32,
    buf: Vec<f32>,
}

impl Engine {
    pub fn new(rate: u32) -> Self {
        Self {
            clip: None,
            pos: 0,
            playing: false,
            looping: true,
            processor: Processor::new(rate as f32, 2),
            rate,
            buf: Vec::with_capacity(16_384),
        }
    }

    /// Fill `out` (interleaved, `out_ch` channels) with processed sound.
    pub fn render(&mut self, out: &mut [f32], out_ch: usize) {
        let out_ch = out_ch.max(1);
        let frames = out.len() / out_ch;
        self.buf.resize(frames * 2, 0.0);
        for f in 0..frames {
            let (mut l, mut r) = (0.0, 0.0);
            if self.playing {
                if let Some(clip) = &self.clip {
                    if self.pos >= clip.frames() {
                        if self.looping {
                            self.pos = 0;
                        } else {
                            self.playing = false;
                        }
                    }
                    if self.playing && self.pos < clip.frames() {
                        l = clip.samples[2 * self.pos];
                        r = clip.samples[2 * self.pos + 1];
                        self.pos += 1;
                    }
                }
            }
            self.buf[2 * f] = l;
            self.buf[2 * f + 1] = r;
        }
        self.processor.process_interleaved(&mut self.buf);
        for f in 0..frames {
            let l = self.buf[2 * f];
            let r = self.buf[2 * f + 1];
            let frame = &mut out[f * out_ch..(f + 1) * out_ch];
            if out_ch == 1 {
                frame[0] = 0.5 * (l + r);
            } else {
                frame[0] = l;
                frame[1] = r;
                for v in &mut frame[2..] {
                    *v = 0.0;
                }
            }
        }
    }

    pub fn set_settings(&mut self, s: Settings) {
        if self.processor.settings() != s {
            self.processor.set_settings(s);
        }
    }

    /// Jump to `frame` and start the processor from nothing. Cheap, but the first second or so
    /// sounds different from the same moment of a saved file; use this for the start of the
    /// recording and while scrubbing, and `finish_seek` for a jump the person settles on.
    pub fn seek(&mut self, frame: usize) {
        if let Some(clip) = &self.clip {
            self.pos = frame.min(clip.frames().saturating_sub(1));
            self.processor.reset();
        }
    }

    /// Jump to `frame` with a processor that has already listened to the sound before it
    /// (`calmwave_dsp::warmed_up`, made without holding the engine's lock). Ignored if another
    /// recording was loaded in the meantime. Returns whatever it replaced, for the caller to drop
    /// once the lock is released.
    #[must_use]
    pub fn finish_seek(&mut self, clip: &Arc<Clip>, frame: usize, processor: Processor) -> Option<Processor> {
        match &self.clip {
            Some(current) if Arc::ptr_eq(current, clip) => {
                self.pos = frame.min(current.frames().saturating_sub(1));
                Some(std::mem::replace(&mut self.processor, processor))
            }
            _ => Some(processor), // not wanted: hand it back to be dropped outside the lock
        }
    }

    /// Start playing a newly opened recording from its beginning. Returns the one it replaced,
    /// for the caller to drop once the lock is released.
    #[must_use]
    pub fn replace_clip(&mut self, clip: Arc<Clip>) -> Option<Arc<Clip>> {
        let old = self.clip.replace(clip);
        self.pos = 0;
        self.playing = true;
        self.processor.reset();
        old
    }

    /// The sound card now runs at another rate: continue with the recording prepared for it
    /// (`Clip::retargeted`), at the same place in it. Returns what was replaced.
    #[must_use]
    pub fn change_rate(&mut self, rate: u32, clip: Option<Arc<Clip>>) -> (Option<Arc<Clip>>, Processor) {
        let settings = self.processor.settings();
        let frac = self.clip.as_ref().map_or(0.0, |c| self.pos as f64 / c.frames().max(1) as f64);
        let old_clip = std::mem::replace(&mut self.clip, clip);
        self.pos = self.clip.as_ref().map_or(0, |c| (frac * c.frames() as f64) as usize);
        self.rate = rate;
        let mut p = Processor::new(rate as f32, 2);
        p.set_settings(settings);
        let old_processor = std::mem::replace(&mut self.processor, p);
        (old_clip, old_processor)
    }
}

pub type SharedEngine = Arc<Mutex<Engine>>;

/// The window's way in: waits for the lock (it is only ever held very briefly) and carries on
/// even if some thread once panicked while holding it.
pub fn lock(engine: &SharedEngine) -> MutexGuard<'_, Engine> {
    engine.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What the sound card thread reports back to the window.
#[derive(Default)]
pub struct AudioStatus {
    /// The sound card stream stopped (device unplugged, driver reset, format change).
    pub lost: AtomicBool,
    /// Buffers played as silence because the engine was busy.
    pub dropouts: AtomicU32,
}

/// Holds the live sound card stream, if there is one.
pub struct Output {
    _stream: cpal::Stream,
    pub device_name: String,
    pub rate: u32,
    pub status: Arc<AudioStatus>,
}

/// Turn denormal numbers into zero on this thread: they make the filters much slower when the
/// sound fades out. Done once per thread; the plugin gets the same from its framework.
#[cfg(target_arch = "x86_64")]
fn flush_denormals_once() {
    thread_local! {
        static DONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    DONE.with(|done| {
        if !done.get() {
            done.set(true);
            #[allow(deprecated)]
            // SAFETY: reads and writes this thread's own SSE control register, setting the
            // flush-to-zero (bit 15) and denormals-are-zero (bit 6) flags.
            unsafe {
                let csr = std::arch::x86_64::_mm_getcsr();
                std::arch::x86_64::_mm_setcsr(csr | 0x8040);
            }
        }
    });
}

#[cfg(not(target_arch = "x86_64"))]
fn flush_denormals_once() {}

/// What the sound card callback does: fill `out` from the engine, never waiting long for it.
fn fill(engine: &SharedEngine, status: &AudioStatus, out: &mut [f32], channels: usize) {
    flush_denormals_once();
    let start = Instant::now();
    loop {
        match engine.try_lock() {
            Ok(mut e) => return e.render(out, channels),
            Err(TryLockError::Poisoned(p)) => return p.into_inner().render(out, channels),
            Err(TryLockError::WouldBlock) => {
                if start.elapsed() > Duration::from_micros(500) {
                    status.dropouts.fetch_add(1, Ordering::Relaxed);
                    out.fill(0.0);
                    return;
                }
                std::hint::spin_loop();
            }
        }
    }
}

fn device_label(dev: &cpal::Device) -> String {
    dev.description().map(|d| d.to_string()).unwrap_or_else(|_| "Sound output".into())
}

/// The names of the sound outputs on this computer.
pub fn output_device_names() -> Vec<String> {
    cpal::default_host()
        .output_devices()
        .map(|it| it.map(|d| device_label(&d)).collect())
        .unwrap_or_default()
}

/// The named output, or the system's default when `name` is `None` or no longer there.
fn find_device(name: Option<&str>) -> Option<cpal::Device> {
    let host = cpal::default_host();
    if let Some(n) = name {
        if let Some(d) = host.output_devices().ok().and_then(|mut it| it.find(|d| device_label(d) == n)) {
            return Some(d);
        }
    }
    host.default_output_device()
}

/// The sample rate the named output (or the default one) runs at, without opening it.
pub fn output_rate(name: Option<&str>) -> Option<u32> {
    find_device(name)?.default_output_config().ok().map(|c| c.sample_rate())
}

/// Start sending the engine's sound to the named output (the system's default when `None` or
/// when that one is gone). The engine's rate must match `output_rate` of the same device.
pub fn start_output(engine: SharedEngine, name: Option<&str>) -> Result<Output, String> {
    let dev = find_device(name).ok_or("No sound output found")?;
    let device_name = device_label(&dev);
    let supported = dev.default_output_config().map_err(|e| e.to_string())?;
    let format = supported.sample_format();
    let rate = supported.sample_rate();
    let config = supported.config();
    let ch = config.channels as usize;
    let status = Arc::new(AudioStatus::default());
    let err = {
        let status = status.clone();
        move |e: cpal::Error| {
            status.lost.store(true, Ordering::Relaxed);
            applog::line(format!("sound output error: {e}"));
        }
    };
    let stream = match format {
        cpal::SampleFormat::F32 => {
            let (eng, st) = (engine.clone(), status.clone());
            dev.build_output_stream::<f32, _, _>(config, move |data: &mut [f32], _| fill(&eng, &st, data, ch), err, None)
        }
        cpal::SampleFormat::I16 => {
            let (eng, st) = (engine.clone(), status.clone());
            let mut tmp: Vec<f32> = Vec::with_capacity(16_384);
            dev.build_output_stream::<i16, _, _>(
                config,
                move |data: &mut [i16], _| {
                    tmp.resize(data.len(), 0.0);
                    fill(&eng, &st, &mut tmp, ch);
                    for (d, s) in data.iter_mut().zip(&tmp) {
                        *d = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
                    }
                },
                err,
                None,
            )
        }
        cpal::SampleFormat::I32 => {
            let (eng, st) = (engine.clone(), status.clone());
            let mut tmp: Vec<f32> = Vec::with_capacity(16_384);
            dev.build_output_stream::<i32, _, _>(
                config,
                move |data: &mut [i32], _| {
                    tmp.resize(data.len(), 0.0);
                    fill(&eng, &st, &mut tmp, ch);
                    for (d, s) in data.iter_mut().zip(&tmp) {
                        *d = (s.clamp(-1.0, 1.0) as f64 * 2147483647.0) as i32;
                    }
                },
                err,
                None,
            )
        }
        other => return Err(format!("Unsupported sound format {other:?}")),
    }
    .map_err(|e| e.to_string())?;
    stream.play().map_err(|e| e.to_string())?;
    Ok(Output { _stream: stream, device_name, rate, status })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A jump the person settled on takes the prepared processor, but only for the recording it
    /// was prepared for.
    #[test]
    fn finish_seek_only_for_the_same_clip() {
        let mut e = Engine::new(48_000);
        let clip = Arc::new(Clip::new("a".into(), vec![0.0; 2 * 96_000], 48_000));
        let other = Arc::new(Clip::new("b".into(), vec![0.0; 2 * 96_000], 48_000));
        e.clip = Some(clip.clone());
        let make = || calmwave_dsp::warmed_up(&clip.samples, 2, 48_000.0, Settings::default(), 50_000, 10_000);
        drop(e.finish_seek(&other, 50_000, make()));
        assert_eq!(e.pos, 0, "a processor made for another recording is ignored");
        drop(e.finish_seek(&clip, 50_000, make()));
        assert_eq!(e.pos, 50_000);
        drop(e.finish_seek(&clip, 10_000_000, make()));
        assert_eq!(e.pos, 96_000 - 1, "past the end is clamped");
    }

    #[test]
    fn replacing_and_retargeting_keep_the_place() {
        let mut e = Engine::new(48_000);
        let a = Arc::new(Clip::new("a".into(), vec![0.0; 2 * 48_000], 48_000));
        assert!(e.replace_clip(a.clone()).is_none());
        assert!(e.playing && e.pos == 0);
        e.pos = 24_000; // half way
        let b = Arc::new(a.retargeted(96_000));
        let (old_clip, _old_processor) = e.change_rate(96_000, Some(b));
        assert!(Arc::ptr_eq(old_clip.as_ref().unwrap(), &a));
        assert_eq!((e.rate, e.pos), (96_000, 48_000), "still half way");
        assert_eq!(e.processor.latency(), 1024, "a new processor for the new rate");
        // and with nothing loaded
        let mut e = Engine::new(48_000);
        let (old, _) = e.change_rate(44_100, None);
        assert!(old.is_none() && e.pos == 0);
    }

    /// If the window happens to hold the engine, the sound card thread plays silence for that
    /// buffer instead of waiting, and says so.
    #[test]
    fn sound_card_thread_does_not_wait_for_the_window() {
        let eng: SharedEngine = Arc::new(Mutex::new(Engine::new(48_000)));
        let status = AudioStatus::default();
        let mut out = vec![1.0f32; 480 * 2];
        let guard = lock(&eng);
        let t = Instant::now();
        fill(&eng, &status, &mut out, 2);
        let waited = t.elapsed();
        drop(guard);
        assert!(out.iter().all(|v| *v == 0.0), "silence while busy");
        assert_eq!(status.dropouts.load(Ordering::Relaxed), 1);
        assert!(waited < Duration::from_millis(50), "waited {waited:?}");
        // and when free, it renders (silence from an engine with nothing loaded, but no dropout)
        fill(&eng, &status, &mut out, 2);
        assert_eq!(status.dropouts.load(Ordering::Relaxed), 1);
    }

    /// A thread that panicked while holding the engine must not take the program down with it.
    #[test]
    fn poisoned_engine_is_still_usable() {
        let eng: SharedEngine = Arc::new(Mutex::new(Engine::new(48_000)));
        let e2 = eng.clone();
        let _ = std::thread::spawn(move || {
            let _g = e2.lock().unwrap();
            panic!("on purpose");
        })
        .join();
        assert!(eng.is_poisoned());
        let status = AudioStatus::default();
        let mut out = vec![0.0f32; 960];
        fill(&eng, &status, &mut out, 2);
        assert_eq!(lock(&eng).rate, 48_000);
    }

    /// Opens the sound card for a moment with nothing playing (silent); must not panic.
    #[test]
    fn output_opens_or_reports_cleanly() {
        let rate = output_rate(None).unwrap_or(48_000);
        let eng: SharedEngine = Arc::new(Mutex::new(Engine::new(rate)));
        match start_output(eng.clone(), None) {
            Ok(o) => {
                std::thread::sleep(Duration::from_millis(300));
                eprintln!("opened {} at {rate} Hz (reports {} Hz), dropouts {}", o.device_name, o.rate, o.status.dropouts.load(Ordering::Relaxed));
                assert!(!o.status.lost.load(Ordering::Relaxed));
                drop(o);
            }
            Err(e) => eprintln!("no output: {e}"),
        }
        eprintln!("outputs: {:?}", output_device_names());
    }
}
