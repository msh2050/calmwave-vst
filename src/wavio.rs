//! Reading and writing WAV files.
//!
//! A recording is held twice when it needs to be: once as stereo at the sound card's rate (what
//! the preview plays) and once exactly as the file had it (what "Save cleaned" processes), so
//! the saved file keeps the original sample rate and channel count.

use std::path::Path;

/// How the cleaned recording is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutFormat {
    /// 24-bit integer: for sources stored as integers (8, 16, 24 or 32 bit).
    Int24,
    /// 32-bit float: for sources stored as floats, so louder-than-full-scale results survive.
    Float32,
}

/// The recording as it was in the file (at most the first two channels).
struct Original {
    samples: Vec<f32>,
    channels: usize,
    sample_rate: u32,
}

/// What "Save cleaned" processes and writes.
pub struct ExportSource<'a> {
    /// Interleaved samples.
    pub samples: &'a [f32],
    pub channels: usize,
    pub sample_rate: u32,
    pub format: OutFormat,
}

impl ExportSource<'_> {
    /// For the status line, e.g. "44.1 kHz, mono, 24-bit".
    pub fn describe(&self) -> String {
        let rate = self.sample_rate as f32 / 1000.0;
        let rate = if (rate - rate.round()).abs() < 0.001 { format!("{rate:.0}") } else { format!("{rate:.1}") };
        let ch = match self.channels {
            1 => "mono".to_string(),
            2 => "stereo".to_string(),
            n => format!("{n} channels"),
        };
        let bits = match self.format {
            OutFormat::Int24 => "24-bit",
            OutFormat::Float32 => "32-bit float",
        };
        format!("{rate} kHz, {ch}, {bits}")
    }
}

/// A recording held in memory.
pub struct Clip {
    pub name: String,
    /// Interleaved stereo at `sample_rate` (the sound card's rate): what the preview plays.
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    /// Small min/max overview for the waveform strip (pairs per column).
    pub overview: Vec<(f32, f32)>,
    /// Something the person should know about how the file was read.
    pub note: Option<String>,
    /// The file's own samples, kept when `samples` is not already the same thing.
    original: Option<Original>,
    format: OutFormat,
}

impl Clip {
    /// A clip that is already stereo at the rate it will be saved at (the demo).
    pub fn new(name: String, samples: Vec<f32>, sample_rate: u32) -> Self {
        let overview = make_overview(&samples, 600);
        Self { name, samples, sample_rate, overview, note: None, original: None, format: OutFormat::Int24 }
    }

    pub fn frames(&self) -> usize {
        self.samples.len() / 2
    }

    pub fn seconds(&self) -> f32 {
        self.frames() as f32 / self.sample_rate as f32
    }

    /// The sound "Save cleaned" works on: as the file had it, not as it is played.
    pub fn export_source(&self) -> ExportSource<'_> {
        match &self.original {
            Some(o) => ExportSource { samples: &o.samples, channels: o.channels, sample_rate: o.sample_rate, format: self.format },
            None => ExportSource { samples: &self.samples, channels: 2, sample_rate: self.sample_rate, format: self.format },
        }
    }
}

fn make_overview(stereo: &[f32], cols: usize) -> Vec<(f32, f32)> {
    let frames = stereo.len() / 2;
    if frames == 0 {
        return vec![(0.0, 0.0); cols];
    }
    (0..cols)
        .map(|c| {
            let a = c * frames / cols;
            let b = ((c + 1) * frames / cols).max(a + 1).min(frames);
            let mut lo = 0.0f32;
            let mut hi = 0.0f32;
            for f in a..b {
                let v = 0.5 * (stereo[2 * f] + stereo[2 * f + 1]);
                lo = lo.min(v);
                hi = hi.max(v);
            }
            (lo, hi)
        })
        .collect()
}

/// A WAV file read into memory: at most two channels, interleaved.
struct Decoded {
    samples: Vec<f32>,
    channels: usize,
    sample_rate: u32,
    format: OutFormat,
    /// Channels in the file (more than `channels` when the rest were left out).
    file_channels: usize,
}

fn decode_wav(path: &Path) -> Result<Decoded, String> {
    let mut reader = hound::WavReader::open(path).map_err(|e| format!("Could not open the file: {e}"))?;
    let spec = reader.spec();
    let file_channels = spec.channels.max(1) as usize;
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<Result<_, _>>()
            .map_err(|e| format!("The file looks damaged: {e}"))?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample.max(1) - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 * scale))
                .collect::<Result<_, _>>()
                .map_err(|e| format!("The file looks damaged: {e}"))?
        }
    };
    let frames = raw.len() / file_channels;
    if frames == 0 {
        return Err("The file has no sound in it.".into());
    }
    let channels = file_channels.min(2);
    let mut samples = Vec::with_capacity(frames * channels);
    for f in 0..frames {
        for c in 0..channels {
            samples.push(raw[f * file_channels + c]);
        }
    }
    let format = match spec.sample_format {
        hound::SampleFormat::Float => OutFormat::Float32,
        hound::SampleFormat::Int => OutFormat::Int24,
    };
    Ok(Decoded { samples, channels, sample_rate: spec.sample_rate, format, file_channels })
}

/// Load a WAV file. The clip plays as stereo at `target_rate`; "Save cleaned" uses the file's own
/// rate and channel count.
pub fn load_wav(path: &Path, target_rate: u32) -> Result<Clip, String> {
    let d = decode_wav(path)?;
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "recording.wav".into());
    let note = (d.file_channels > d.channels).then(|| {
        format!("The file has {} channels; only the first two are used.", d.file_channels)
    });
    Ok(build_clip(name, d.samples, d.channels, d.sample_rate, d.format, note, target_rate))
}

/// A clip from a file's own samples (`channels` is 1 or 2), playing as stereo at `target_rate`.
fn build_clip(name: String, samples: Vec<f32>, channels: usize, rate: u32, format: OutFormat, note: Option<String>, target_rate: u32) -> Clip {
    let (playable, original) = if channels == 2 && rate == target_rate {
        (samples, None)
    } else {
        let playable = if channels == 1 {
            let stereo: Vec<f32> = samples.iter().flat_map(|&x| [x, x]).collect();
            resample_stereo(&stereo, rate, target_rate)
        } else {
            resample_stereo(&samples, rate, target_rate)
        };
        (playable, Some(Original { samples, channels, sample_rate: rate }))
    };
    let overview = make_overview(&playable, 600);
    Clip { name, samples: playable, sample_rate: target_rate, overview, note, original, format }
}

impl Clip {
    /// The same recording prepared for a sound card running at another rate (the person chose a
    /// different output, or Windows changed its format). "Save cleaned" still uses the file's own
    /// samples. Takes a moment for a long recording, so call it off the window thread.
    pub fn retargeted(&self, rate: u32) -> Clip {
        let (samples, channels, from) = match &self.original {
            Some(o) => (o.samples.clone(), o.channels, o.sample_rate),
            None => (self.samples.clone(), 2, self.sample_rate),
        };
        build_clip(self.name.clone(), samples, channels, from, self.format, self.note.clone(), rate)
    }
}

/// Zero crossings of the sinc kernel on each side of the output point.
const SINC_ZEROS: f64 = 16.0;
/// Positions between two input samples the kernel is tabulated at (linear in between).
const SINC_PHASES: usize = 512;

/// Four-term Blackman-Harris window (about -92 dB side lobes) at `u` in -1..1.
fn blackman_harris(u: f64) -> f64 {
    if u.abs() >= 1.0 {
        return 0.0;
    }
    let t = std::f64::consts::PI * (u + 1.0); // 0..2*pi across the window
    0.35875 - 0.48829 * t.cos() + 0.14128 * (2.0 * t).cos() - 0.01168 * (3.0 * t).cos()
}

/// Band-limited (windowed-sinc) resampling of interleaved stereo. When the rate goes down, what
/// would fold back as aliasing is filtered out first; when it goes up, no images are made.
pub fn resample_stereo(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || from == 0 || to == 0 {
        return input.to_vec();
    }
    let frames_in = input.len() / 2;
    if frames_in == 0 {
        return Vec::new();
    }
    let ratio = from as f64 / to as f64; // input samples per output sample
    let frames_out = (frames_in as f64 / ratio).floor() as usize;
    // Cutoff as a fraction of the input's Nyquist: a little below the lower of the two Nyquists.
    let fc = (to as f64 / from as f64).min(1.0) * 0.97;
    let half = (SINC_ZEROS / fc).ceil() as i64; // taps each side
    let taps = 2 * half as usize;
    // table[p] holds the kernel for an output point p / SINC_PHASES of the way from input
    // sample `a` to `a + 1`, for the inputs a - half + 1 ..= a + half; each row sums to 1.
    let table: Vec<f32> = (0..=SINC_PHASES)
        .flat_map(|p| {
            let frac = p as f64 / SINC_PHASES as f64;
            let mut row: Vec<f64> = (0..taps)
                .map(|j| {
                    let x = (j as i64 - half + 1) as f64 - frac; // input sample minus output point
                    let y = fc * x;
                    let s = if y.abs() < 1e-12 { 1.0 } else { (std::f64::consts::PI * y).sin() / (std::f64::consts::PI * y) };
                    fc * s * blackman_harris(x / half as f64)
                })
                .collect();
            let sum: f64 = row.iter().sum();
            row.iter_mut().for_each(|v| *v /= sum);
            row.into_iter().map(|v| v as f32)
        })
        .collect();

    let mut out = Vec::with_capacity(frames_out * 2);
    let mut w = vec![0.0f32; taps];
    for i in 0..frames_out {
        let pos = i as f64 * ratio;
        let a = pos.floor() as i64;
        let fp = (pos - a as f64) * SINC_PHASES as f64;
        let p0 = (fp.floor() as usize).min(SINC_PHASES - 1);
        let t = (fp - p0 as f64) as f32;
        let (r0, r1) = (&table[p0 * taps..(p0 + 1) * taps], &table[(p0 + 1) * taps..(p0 + 2) * taps]);
        for j in 0..taps {
            w[j] = r0[j] * (1.0 - t) + r1[j] * t;
        }
        let first = a - half + 1;
        let (mut l, mut r) = (0.0f32, 0.0f32);
        if first >= 0 && first as usize + taps <= frames_in {
            let base = first as usize * 2;
            for (j, wj) in w.iter().enumerate() {
                l += wj * input[base + 2 * j];
                r += wj * input[base + 2 * j + 1];
            }
        } else {
            for (j, wj) in w.iter().enumerate() {
                let idx = first + j as i64;
                if idx >= 0 && (idx as usize) < frames_in {
                    l += wj * input[2 * idx as usize];
                    r += wj * input[2 * idx as usize + 1];
                }
            }
        }
        out.push(l);
        out.push(r);
    }
    out
}

/// Write interleaved `samples` (`channels` per frame) as a WAV file.
pub fn save_wav(path: &Path, samples: &[f32], channels: usize, sample_rate: u32, format: OutFormat) -> Result<(), String> {
    let spec = match format {
        OutFormat::Int24 => hound::WavSpec {
            channels: channels as u16,
            sample_rate,
            bits_per_sample: 24,
            sample_format: hound::SampleFormat::Int,
        },
        OutFormat::Float32 => hound::WavSpec {
            channels: channels as u16,
            sample_rate,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        },
    };
    let mut w = hound::WavWriter::create(path, spec).map_err(|e| format!("Could not save: {e}"))?;
    match format {
        OutFormat::Int24 => {
            let max = ((1 << 23) - 1) as f32;
            for s in samples {
                w.write_sample((s.clamp(-1.0, 1.0) * max).round() as i32)
                    .map_err(|e| format!("Could not save: {e}"))?;
            }
        }
        OutFormat::Float32 => {
            for s in samples {
                w.write_sample(if s.is_finite() { *s } else { 0.0 })
                    .map_err(|e| format!("Could not save: {e}"))?;
            }
        }
    }
    w.finalize().map_err(|e| format!("Could not save: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;
    use std::f64::consts::TAU as TAU64;

    // The tones are computed in f64: in f32 the phase of a 1 kHz tone after a second is already
    // wrong by about -70 dB, which would hide what the resampler does.
    fn tone(freq: f32, rate: u32, seconds: f32) -> Vec<f32> {
        (0..(rate as f32 * seconds) as usize)
            .flat_map(|i| {
                let v = (0.5 * (TAU64 * freq as f64 * i as f64 / rate as f64).sin()) as f32;
                [v, -v]
            })
            .collect()
    }

    /// Level of `got` against the ideal tone `freq` at `rate`, in dB (the middle of the clip only).
    fn error_db(got: &[f32], freq: f32, rate: u32) -> f32 {
        let edge = 400;
        let frames = got.len() / 2;
        let (mut err, mut sig) = (0.0f64, 0.0f64);
        for i in edge..frames - edge {
            let ideal = 0.5 * (TAU64 * freq as f64 * i as f64 / rate as f64).sin();
            let d = got[2 * i] as f64 - ideal;
            err += d * d;
            sig += ideal * ideal;
        }
        10.0 * (err / sig).log10() as f32
    }

    #[test]
    fn resampling_keeps_a_tone_clean() {
        for (from, to, f) in [(44_100, 48_000, 1_000.0), (48_000, 44_100, 1_000.0), (22_050, 48_000, 8_000.0), (48_000, 16_000, 3_000.0)] {
            let out = resample_stereo(&tone(f, from, 1.0), from, to);
            let db = error_db(&out, f, to);
            eprintln!("{from} -> {to} Hz, {f} Hz tone: error {db:.1} dB");
            assert!(db < -95.0, "{from} -> {to}: error {db:.1} dB");
            assert!(((out.len() / 2) as i64 - to as i64).abs() <= 1, "length");
        }
    }

    /// A tone above the new Nyquist must vanish, not fold back into the audible range.
    #[test]
    fn resampling_down_does_not_alias() {
        let out = resample_stereo(&tone(30_000.0, 96_000, 1.0), 96_000, 44_100);
        let mid = &out[2 * 2_000..out.len() - 2 * 2_000];
        let rms = (mid.iter().map(|v| v * v).sum::<f32>() / mid.len() as f32).sqrt();
        let db = 20.0 * (rms / 0.5).log10();
        eprintln!("30 kHz tone into 44.1 kHz: {db:.1} dB");
        assert!(db < -100.0, "aliased tone at {db:.1} dB");
    }

    #[test]
    fn resampling_same_rate_and_empty() {
        let x = tone(500.0, 48_000, 0.1);
        assert_eq!(resample_stereo(&x, 48_000, 48_000), x);
        assert!(resample_stereo(&[], 44_100, 48_000).is_empty());
        // a very short clip must not panic
        assert_eq!(resample_stereo(&[0.5, 0.5], 44_100, 48_000).len() / 2, 1);
    }

    fn temp(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("calmwave-test-{}-{name}.wav", std::process::id()))
    }

    fn write_test_wav(path: &Path, channels: u16, rate: u32, bits: u16, float: bool, frames: usize) {
        let spec = hound::WavSpec {
            channels,
            sample_rate: rate,
            bits_per_sample: bits,
            sample_format: if float { hound::SampleFormat::Float } else { hound::SampleFormat::Int },
        };
        let mut w = hound::WavWriter::create(path, spec).unwrap();
        for i in 0..frames {
            for c in 0..channels {
                let v = 0.4 * (TAU * (300.0 + 100.0 * c as f32) * i as f32 / rate as f32).sin();
                if float {
                    w.write_sample(v).unwrap();
                } else {
                    w.write_sample((v * ((1i64 << (bits - 1)) - 1) as f32) as i32).unwrap();
                }
            }
        }
        w.finalize().unwrap();
    }

    /// The bug this guards against: a 44.1 kHz mono file opened on a 48 kHz sound card was saved
    /// as 48 kHz stereo.
    #[test]
    fn saved_file_keeps_the_original_rate_and_channels() {
        let src = temp("mono44");
        write_test_wav(&src, 1, 44_100, 16, false, 44_100);
        let clip = load_wav(&src, 48_000).unwrap();
        assert_eq!(clip.sample_rate, 48_000, "playback is at the sound card's rate");
        assert_eq!(clip.frames(), 48_000);
        let e = clip.export_source();
        assert_eq!((e.channels, e.sample_rate, e.format), (1, 44_100, OutFormat::Int24));
        assert_eq!(e.samples.len(), 44_100);
        assert_eq!(e.describe(), "44.1 kHz, mono, 24-bit");

        let out = temp("mono44-out");
        save_wav(&out, e.samples, e.channels, e.sample_rate, e.format).unwrap();
        let r = hound::WavReader::open(&out).unwrap();
        let spec = r.spec();
        assert_eq!((spec.channels, spec.sample_rate, spec.bits_per_sample), (1, 44_100, 24));
        assert_eq!(r.len(), 44_100);
        let _ = (std::fs::remove_file(&src), std::fs::remove_file(&out));
    }

    #[test]
    fn float_stereo_at_the_card_rate_stays_float_and_is_not_duplicated() {
        let src = temp("float48");
        write_test_wav(&src, 2, 48_000, 32, true, 4_800);
        let clip = load_wav(&src, 48_000).unwrap();
        let e = clip.export_source();
        assert_eq!((e.channels, e.sample_rate, e.format), (2, 48_000, OutFormat::Float32));
        assert!(std::ptr::eq(e.samples.as_ptr(), clip.samples.as_ptr()), "same buffer, no copy");

        // louder than full scale must survive a float save
        let out = temp("float48-out");
        save_wav(&out, &[1.5, -2.0, f32::NAN, 0.25], 2, 48_000, OutFormat::Float32).unwrap();
        let v: Vec<f32> = hound::WavReader::open(&out).unwrap().samples::<f32>().map(|s| s.unwrap()).collect();
        assert_eq!(v, vec![1.5, -2.0, 0.0, 0.25]);
        let _ = (std::fs::remove_file(&src), std::fs::remove_file(&out));
    }

    #[test]
    fn more_than_two_channels_use_the_first_two_and_say_so() {
        let src = temp("six");
        write_test_wav(&src, 6, 48_000, 24, false, 4_800);
        let clip = load_wav(&src, 48_000).unwrap();
        let e = clip.export_source();
        assert_eq!(e.channels, 2);
        assert!(clip.note.as_deref().unwrap_or("").contains("6 channels"));
        let _ = std::fs::remove_file(&src);
    }

    /// A different sound card rate must change what is played, never what is saved.
    #[test]
    fn retargeting_keeps_the_saved_file_the_same() {
        let src = temp("retarget");
        write_test_wav(&src, 1, 44_100, 16, false, 22_050);
        let a = load_wav(&src, 48_000).unwrap();
        let b = a.retargeted(96_000);
        assert_eq!((b.sample_rate, b.frames()), (96_000, 48_000)); // half a second
        let (ea, eb) = (a.export_source(), b.export_source());
        assert_eq!((ea.channels, ea.sample_rate, eb.channels, eb.sample_rate), (1, 44_100, 1, 44_100));
        assert_eq!(ea.samples, eb.samples, "the file's own samples are untouched");

        // a stereo file at the old card rate: the playing copy is the original, which must be kept
        let st = temp("retarget-st");
        write_test_wav(&st, 2, 48_000, 24, false, 4_800);
        let c = load_wav(&st, 48_000).unwrap();
        let d = c.retargeted(44_100);
        let (ec, ed) = (c.export_source(), d.export_source());
        assert_eq!((ed.channels, ed.sample_rate), (2, 48_000), "saved at the file's rate, not the new card rate");
        assert_eq!(ec.samples, ed.samples);
        assert_eq!(d.sample_rate, 44_100);
        let _ = (std::fs::remove_file(&src), std::fs::remove_file(&st));
    }

    /// Opens any recording on a sound card of a different rate, cleans and saves it, and checks
    /// the saved file against the original. Run by hand on a real file:
    /// `CALMWAVE_TEST_WAV=<file.wav> cargo test --release real_file -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn real_file_round_trip() {
        let Some(path) = std::env::var_os("CALMWAVE_TEST_WAV") else {
            eprintln!("CALMWAVE_TEST_WAV is not set; nothing to check");
            return;
        };
        let path = std::path::PathBuf::from(path);
        let orig = hound::WavReader::open(&path).unwrap().spec();
        let orig_frames = hound::WavReader::open(&path).unwrap().duration();
        // a sound card at a different rate than the file, the case that used to go wrong
        let card = if orig.sample_rate == 44_100 { 48_000 } else { 44_100 };
        let t = std::time::Instant::now();
        let clip = load_wav(&path, card).unwrap();
        eprintln!("loaded at {card} Hz in {:.2} s: {:.1} s of sound", t.elapsed().as_secs_f32(), clip.seconds());
        let src = clip.export_source();
        let t = std::time::Instant::now();
        let out = calmwave_dsp::render_offline(src.samples, src.channels, src.sample_rate as f32, calmwave_dsp::Settings::default());
        eprintln!("cleaned in {:.2} s", t.elapsed().as_secs_f32());
        let saved = temp("real-out");
        save_wav(&saved, &out, src.channels, src.sample_rate, src.format).unwrap();
        let r = hound::WavReader::open(&saved).unwrap();
        let spec = r.spec();
        eprintln!(
            "original: {} ch, {} Hz, {} bit {:?}, {} frames | saved: {} ch, {} Hz, {} bit {:?}, {} frames | {}",
            orig.channels, orig.sample_rate, orig.bits_per_sample, orig.sample_format, orig_frames,
            spec.channels, spec.sample_rate, spec.bits_per_sample, spec.sample_format, r.duration(), src.describe()
        );
        assert_eq!(spec.sample_rate, orig.sample_rate);
        assert_eq!(spec.channels, orig.channels.min(2));
        assert_eq!(r.duration(), orig_frames);
        let _ = std::fs::remove_file(&saved);
    }

    #[test]
    fn int_save_rounds_and_clamps() {
        let out = temp("int");
        save_wav(&out, &[2.0, -2.0, 0.0, 1.0 / 8_388_607.0 * 0.6], 2, 48_000, OutFormat::Int24).unwrap();
        let v: Vec<i32> = hound::WavReader::open(&out).unwrap().samples::<i32>().map(|s| s.unwrap()).collect();
        assert_eq!(v, vec![8_388_607, -8_388_607, 0, 1], "0.6 of a step rounds up to 1");
        let _ = std::fs::remove_file(&out);
    }
}
