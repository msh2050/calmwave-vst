//! Calmwave sound engine.
//!
//! Splits every moment of sound into three parts and lets each be turned up or down:
//!
//! * **Voice**    – the direct, changing sound (speech, singing).
//! * **Ambience** – the steady background (hiss, hum, air-con, traffic bed).
//! * **Echo**     – the room's late reflections that trail behind the voice.
//!
//! It works on short overlapping slices of sound (an STFT). For every frequency it estimates
//! the background level (a slowly rising minimum tracker) and the echo level (a delayed,
//! decayed copy of earlier energy, after Lebart et al.). Whatever remains is treated as voice.
//! The three shares always add up to the whole, so with every gain at 0 dB the sound passes
//! through unchanged (apart from the fixed latency).

pub mod net;
pub mod presets;

use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use std::f32::consts::PI;
use std::sync::Arc;

/// Lowest gain in dB; at or below this a part is fully removed.
pub const MIN_DB: f32 = -60.0;
/// Highest boost in dB for a part.
pub const MAX_DB: f32 = 12.0;
/// Room reserved for the phase-aware filter (bins, frames of history).
const DF_MAX: usize = 64;
const DF_ORDER_MAX: usize = 7;
/// Voice share below which the phase-aware correction works at full strength (1 - DF_GATE).
const DF_GATE: f32 = 0.3;
/// Largest sample magnitude the engine accepts (about +120 dBFS). Anything bigger would
/// overflow when squared; anything not a number is treated as silence.
const SAMPLE_LIMIT: f32 = 1.0e6;

/// A sample safe to feed to the engine: NaN and infinities become 0, huge values are clamped.
#[inline]
fn sanitize(x: f32) -> f32 {
    if x.is_finite() {
        x.clamp(-SAMPLE_LIMIT, SAMPLE_LIMIT)
    } else {
        0.0
    }
}

/// User controls of the engine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Gain for the voice part, in dB (MIN_DB = off).
    pub voice_db: f32,
    /// Gain for the steady background, in dB (MIN_DB = off).
    pub ambience_db: f32,
    /// Gain for the room echo, in dB (MIN_DB = off).
    pub echo_db: f32,
    /// Final output gain, in dB.
    pub output_db: f32,
    /// How eagerly sound is called background / echo, 0..1.
    pub sensitivity: f32,
    /// Assumed room decay time in seconds (0.2 .. 2.0).
    pub room_size: f32,
    /// Pass the sound through untouched (latency kept).
    pub bypass: bool,
    /// Let Calmwave's own network split voice / echo / background (otherwise the classic trackers do).
    pub ai: bool,
    /// Silence cleanup, 0..1: in pauses (AI on) leftover noise is handed to the background and
    /// background and echo are turned down further, up to three times their knob setting.
    pub silence: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            voice_db: 0.0,
            ambience_db: 0.0,
            echo_db: 0.0,
            output_db: 0.0,
            sensitivity: 0.5,
            room_size: 0.6,
            bypass: false,
            ai: true,
            silence: 0.5,
        }
    }
}

impl Settings {
    /// The same settings with every value kept inside its legal range and any value that is
    /// not a number replaced by its default, so a bad value from a host can never reach the
    /// filters. (Minus infinity dB therefore means "off".)
    pub fn sanitized(mut self) -> Self {
        let d = Settings::default();
        let fix = |v: f32, default: f32, lo: f32, hi: f32| if v.is_nan() { default } else { v.clamp(lo, hi) };
        self.voice_db = fix(self.voice_db, d.voice_db, MIN_DB, MAX_DB);
        self.ambience_db = fix(self.ambience_db, d.ambience_db, MIN_DB, MAX_DB);
        self.echo_db = fix(self.echo_db, d.echo_db, MIN_DB, MAX_DB);
        self.output_db = fix(self.output_db, d.output_db, MIN_DB, MAX_DB);
        self.sensitivity = fix(self.sensitivity, d.sensitivity, 0.0, 1.0);
        self.room_size = fix(self.room_size, d.room_size, 0.1, 3.0);
        self.silence = fix(self.silence, d.silence, 0.0, 1.0);
        self
    }
}

/// dB to linear gain, with MIN_DB (or lower) meaning silence.
pub fn db_to_gain(db: f32) -> f32 {
    if db.is_nan() || db <= MIN_DB + 0.01 {
        0.0
    } else {
        // 100 dB is far beyond any knob; the cap only stops absurd values turning into infinity
        10f32.powf(db.min(100.0) / 20.0)
    }
}

/// What the engine is hearing right now, for drawing.
#[derive(Clone, Debug, Default)]
pub struct Analysis {
    pub sample_rate: f32,
    /// Bin centre frequencies (Hz).
    pub freqs: Vec<f32>,
    /// Smoothed power per bin of each part (input side).
    pub voice: Vec<f32>,
    pub ambience: Vec<f32>,
    pub echo: Vec<f32>,
    /// Smoothed power per bin of the output.
    pub output: Vec<f32>,
    /// Peak-ish levels (linear) for meters.
    pub in_level: f32,
    pub out_level: f32,
    /// Share of energy (0..1) in each part, smoothed.
    pub share_voice: f32,
    pub share_ambience: f32,
    pub share_echo: f32,
    /// The network's smoothed voice-activity probability (0..1).
    pub voice_activity: f32,
    /// Whether the network is steering the split right now.
    pub ai_active: bool,
}

impl Analysis {
    /// The sound picture's data, bucketed along a logarithmic frequency axis from `f_lo` to
    /// `f_hi` Hz so every column covers the same musical width. `out` receives the average power
    /// per column for voice, ambience, echo and output (all four slices must be as long as the
    /// number of columns); `counts` is scratch space of the same length. Columns that no
    /// frequency falls into (the lowest ones, where bins are far apart) are filled in by
    /// interpolation. Returns the first and last column that hold data, or `None` if there is
    /// nothing to show. Allocates nothing, so it can run on the audio thread.
    pub fn log_columns(&self, f_lo: f32, f_hi: f32, out: [&mut [f32]; 4], counts: &mut [u32]) -> Option<(usize, usize)> {
        let cols = counts.len();
        if cols == 0 || self.freqs.len() < 4 || out.iter().any(|o| o.len() != cols) {
            return None;
        }
        let [voice, amb, echo, outp] = out;
        for o in [&mut *voice, &mut *amb, &mut *echo, &mut *outp] {
            o.iter_mut().for_each(|v| *v = 0.0);
        }
        counts.iter_mut().for_each(|c| *c = 0);
        let span = (f_hi / f_lo).ln();
        for k in 1..self.freqs.len() {
            let f = self.freqs[k];
            if !(f_lo..=f_hi).contains(&f) {
                continue;
            }
            let c = ((((f / f_lo).ln() / span) * cols as f32) as usize).min(cols - 1);
            voice[c] += self.voice[k];
            amb[c] += self.ambience[k];
            echo[c] += self.echo[k];
            outp[c] += self.output[k];
            counts[c] += 1;
        }
        let mut first = None;
        let mut last: Option<usize> = None;
        for c in 0..cols {
            if counts[c] == 0 {
                continue;
            }
            for v in [&mut *voice, &mut *amb, &mut *echo, &mut *outp] {
                v[c] /= counts[c] as f32;
            }
            if let Some(l) = last {
                for m in l + 1..c {
                    let t = (m - l) as f32 / (c - l) as f32;
                    for v in [&mut *voice, &mut *amb, &mut *echo, &mut *outp] {
                        v[m] = v[l] * (1.0 - t) + v[c] * t;
                    }
                }
            }
            first.get_or_insert(c);
            last = Some(c);
        }
        first.zip(last)
    }
}

/// The real-time processor. Feed it audio in blocks of any size.
pub struct Processor {
    sample_rate: f32,
    channels: usize,
    n: usize,
    hop: usize,
    bins: usize,
    window: Vec<f32>,
    fft: Arc<dyn RealToComplex<f32>>,
    ifft: Arc<dyn ComplexToReal<f32>>,
    in_fifo: Vec<Vec<f32>>,
    out_fifo: Vec<Vec<f32>>,
    out_accum: Vec<Vec<f32>>,
    rover: usize,
    time_buf: Vec<f32>,
    spec: Vec<Vec<Complex32>>,
    scratch_f: Vec<Complex32>,
    scratch_i: Vec<Complex32>,
    // estimation state
    smooth_pow: Vec<f32>,
    slow_pow: Vec<f32>,
    prev_clean: Vec<f32>,
    noise: Vec<f32>,
    noise_ready: bool,
    sub_mins: Vec<Vec<f32>>,
    cur_min: Vec<f32>,
    sub_count: u32,
    sub_pos: usize,
    history: Vec<Vec<f32>>,
    hist_pos: usize,
    reverb: Vec<f32>,
    mask_v: Vec<f32>,
    mask_n: Vec<f32>,
    mask_r: Vec<f32>,
    tmp: Vec<f32>,
    net: Option<net::NetRunner>,
    presence: f32,
    // phase-aware filter state: mono low bins, voice scale, current and past input spectra
    df_low: Vec<Complex32>,
    df_sv: Vec<f32>,
    df_cur: Vec<Vec<Complex32>>,
    df_hist: Vec<Vec<Vec<Complex32>>>,
    // output gain smoothing
    out_gain: f32,
    settings: Settings,
    analysis: Analysis,
    frames_seen: u64,
    /// How many times the engine found itself producing garbage and started over.
    recoveries: u32,
}

impl Processor {
    pub fn new(sample_rate: f32, channels: usize) -> Self {
        Self::with_model(sample_rate, channels, net::builtin_model())
    }

    /// Like `new`, but with a network of your choosing (or none: classic trackers only), for
    /// comparing a freshly trained model with the built-in one.
    pub fn with_model(sample_rate: f32, channels: usize, model: Option<&'static net::NetModel>) -> Self {
        let channels = channels.max(1);
        // ~10.7 ms analysis window with 50 % overlap (was 21 ms at 75 %): half the delay, same
        // frame rate, so every per-frame time constant below keeps its meaning.
        let n = if sample_rate > 100_000.0 {
            2048
        } else if sample_rate > 50_000.0 {
            1024
        } else {
            512
        };
        let hop = n / 2;
        let bins = n / 2 + 1;
        let mut planner = RealFftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(n);
        let ifft = planner.plan_fft_inverse(n);
        let scratch_f = fft.make_scratch_vec();
        let scratch_i = ifft.make_scratch_vec();
        // sqrt-Hann for analysis and synthesis -> Hann overall, sums to 2 at 75 % overlap.
        let window: Vec<f32> = (0..n)
            .map(|i| (0.5 - 0.5 * (2.0 * PI * i as f32 / n as f32).cos()).sqrt())
            .collect();
        let hist_len = 64;
        let freqs = (0..bins).map(|k| k as f32 * sample_rate / n as f32).collect();
        let mut p = Self {
            net: model.map(|m| net::NetRunner::new(m, sample_rate, n)),
            df_low: vec![Complex32::new(0.0, 0.0); DF_MAX],
            df_sv: vec![1.0; DF_MAX],
            df_cur: vec![vec![Complex32::new(0.0, 0.0); DF_MAX]; channels],
            df_hist: vec![vec![vec![Complex32::new(0.0, 0.0); DF_MAX]; DF_ORDER_MAX]; channels],
            sample_rate,
            channels,
            n,
            hop,
            bins,
            window,
            fft,
            ifft,
            in_fifo: vec![vec![0.0; n]; channels],
            out_fifo: vec![vec![0.0; n]; channels],
            out_accum: vec![vec![0.0; 2 * n]; channels],
            rover: n - hop,
            time_buf: vec![0.0; n],
            spec: vec![vec![Complex32::new(0.0, 0.0); bins]; channels],
            scratch_f,
            scratch_i,
            smooth_pow: vec![0.0; bins],
            slow_pow: vec![0.0; bins],
            prev_clean: vec![0.0; bins],
            noise: vec![0.0; bins],
            noise_ready: false,
            sub_mins: vec![vec![f32::MAX; bins]; 6],
            cur_min: vec![f32::MAX; bins],
            sub_count: 0,
            sub_pos: 0,
            history: vec![vec![0.0; bins]; hist_len],
            hist_pos: 0,
            reverb: vec![0.0; bins],
            mask_v: vec![1.0; bins],
            mask_n: vec![0.0; bins],
            mask_r: vec![0.0; bins],
            tmp: vec![0.0; bins],
            out_gain: 1.0,
            settings: Settings::default(),
            analysis: Analysis {
                sample_rate,
                freqs,
                voice: vec![0.0; bins],
                ambience: vec![0.0; bins],
                echo: vec![0.0; bins],
                output: vec![0.0; bins],
                ..Default::default()
            },
            frames_seen: 0,
            presence: 0.0,
            recoveries: 0,
        };
        p.out_gain = db_to_gain(p.settings.output_db);
        p
    }

    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Delay the engine adds, in samples.
    pub fn latency(&self) -> usize {
        self.n
    }

    /// Write one multi-channel input frame (one sample per channel) at the current position.
    #[inline]
    fn feed(&mut self, frame: &[f32]) {
        let ch = frame.len().max(1);
        for c in 0..self.channels {
            self.in_fifo[c][self.rover] = sanitize(frame[c.min(ch - 1)]);
        }
    }

    pub fn set_settings(&mut self, s: Settings) {
        self.settings = s.sanitized();
    }

    /// How many times the engine detected garbage in its own state or output and started
    /// over (should stay 0; shown for diagnostics and tests).
    pub fn recoveries(&self) -> u32 {
        self.recoveries
    }

    pub fn settings(&self) -> Settings {
        self.settings
    }

    pub fn analysis(&self) -> &Analysis {
        &self.analysis
    }

    /// Forget everything heard so far (call when jumping in a file).
    pub fn reset(&mut self) {
        for c in 0..self.channels {
            self.in_fifo[c].iter_mut().for_each(|v| *v = 0.0);
            self.out_fifo[c].iter_mut().for_each(|v| *v = 0.0);
            self.out_accum[c].iter_mut().for_each(|v| *v = 0.0);
        }
        self.rover = self.n - self.hop;
        self.reset_state();
    }

    /// Forget what the engine has learned about the sound (background level, echo history,
    /// network memory) but leave the audio buffers and their timing alone.
    fn reset_state(&mut self) {
        self.smooth_pow.iter_mut().for_each(|v| *v = 0.0);
        self.slow_pow.iter_mut().for_each(|v| *v = 0.0);
        self.prev_clean.iter_mut().for_each(|v| *v = 0.0);
        self.noise.iter_mut().for_each(|v| *v = 0.0);
        self.noise_ready = false;
        for w in &mut self.sub_mins {
            w.iter_mut().for_each(|v| *v = f32::MAX);
        }
        self.cur_min.iter_mut().for_each(|v| *v = f32::MAX);
        self.sub_count = 0;
        self.sub_pos = 0;
        for h in &mut self.history {
            h.iter_mut().for_each(|v| *v = 0.0);
        }
        self.reverb.iter_mut().for_each(|v| *v = 0.0);
        self.mask_v.iter_mut().for_each(|v| *v = 1.0);
        self.mask_n.iter_mut().for_each(|v| *v = 0.0);
        self.mask_r.iter_mut().for_each(|v| *v = 0.0);
        if let Some(r) = &mut self.net {
            r.reset();
        }
        for h in &mut self.df_hist {
            for f in h.iter_mut() {
                f.iter_mut().for_each(|v| *v = Complex32::new(0.0, 0.0));
            }
        }
        self.frames_seen = 0;
        self.presence = 0.0;
    }

    /// Process interleaved audio in place (`data.len()` must be a multiple of channels).
    pub fn process_interleaved(&mut self, data: &mut [f32]) {
        let ch = self.channels;
        let target_gain = if self.settings.bypass {
            1.0
        } else {
            db_to_gain(self.settings.output_db)
        };
        let gain_step = 1.0 - (-1.0 / (0.01 * self.sample_rate)).exp();
        let lat = self.n - self.hop;
        let mut in_peak = 0.0f32;
        let mut out_peak = 0.0f32;
        if !self.out_gain.is_finite() {
            self.out_gain = target_gain;
        }
        for frame in data.chunks_mut(ch) {
            self.out_gain += (target_gain - self.out_gain) * gain_step;
            for s in frame.iter() {
                in_peak = in_peak.max(sanitize(*s).abs());
            }
            self.feed(frame);
            for (c, s) in frame.iter_mut().enumerate() {
                let y = self.out_fifo[c][self.rover - lat] * self.out_gain;
                out_peak = out_peak.max(y.abs());
                *s = y;
            }
            self.rover += 1;
            if self.rover >= self.n {
                self.rover = lat;
                self.process_frame();
            }
        }
        self.update_meters(in_peak, out_peak);
    }

    /// Process separate channel buffers in place (plugin style).
    pub fn process_planar(&mut self, buffers: &mut [&mut [f32]]) {
        let ch = self.channels.min(buffers.len());
        if ch == 0 {
            return;
        }
        let len = buffers[0].len();
        let target_gain = if self.settings.bypass {
            1.0
        } else {
            db_to_gain(self.settings.output_db)
        };
        let gain_step = 1.0 - (-1.0 / (0.01 * self.sample_rate)).exp();
        let lat = self.n - self.hop;
        let mut in_peak = 0.0f32;
        let mut out_peak = 0.0f32;
        if !self.out_gain.is_finite() {
            self.out_gain = target_gain;
        }
        for i in 0..len {
            self.out_gain += (target_gain - self.out_gain) * gain_step;
            // mono host buffer feeding a stereo engine: `feed` reuses channel 0
            let mut frame = [0.0f32; 16];
            let fc = ch.min(16);
            for c in 0..fc {
                let x = sanitize(buffers[c][i]);
                in_peak = in_peak.max(x.abs());
                frame[c] = x;
            }
            self.feed(&frame[..fc]);
            for c in 0..ch {
                let y = self.out_fifo[c][self.rover - lat] * self.out_gain;
                out_peak = out_peak.max(y.abs());
                buffers[c][i] = y;
            }
            self.rover += 1;
            if self.rover >= self.n {
                self.rover = lat;
                self.process_frame();
            }
        }
        self.update_meters(in_peak, out_peak);
    }

    fn update_meters(&mut self, in_peak: f32, out_peak: f32) {
        let a = &mut self.analysis;
        a.in_level = if in_peak > a.in_level { in_peak } else { a.in_level * 0.9 + in_peak * 0.1 };
        a.out_level = if out_peak > a.out_level { out_peak } else { a.out_level * 0.9 + out_peak * 0.1 };
    }

    fn process_frame(&mut self) {
        let n = self.n;
        let hop = self.hop;
        let bins = self.bins;
        let s = self.settings;

        // 1. Forward transforms.
        for c in 0..self.channels {
            for i in 0..n {
                self.time_buf[i] = self.in_fifo[c][i] * self.window[i];
            }
            let _ = self
                .fft
                .process_with_scratch(&mut self.time_buf, &mut self.spec[c], &mut self.scratch_f);
        }
        // 2. Shared power spectrum.
        let inv_ch = 1.0 / self.channels as f32;
        let norm = 1.0 / (n as f32 * n as f32);
        for k in 0..bins {
            let mut p = 0.0;
            for c in 0..self.channels {
                p += self.spec[c][k].norm_sqr();
            }
            self.tmp[k] = p * inv_ch * norm;
        }

        // 3. Background estimate: minimum of the slow power over ~1.8 s (six sub-windows),
        //    corrected for the bias of taking a minimum.
        let frame_sec = hop as f32 / self.sample_rate;
        let sub_len = ((0.3 / frame_sec) as u32).max(4);
        // skip the start-up frames that still hold the initial silence
        let warm = (n / hop + 1) as u64;
        const MIN_BIAS: f32 = 2.5;
        let sens = s.sensitivity.clamp(0.0, 1.0);
        let over_n = 0.6 + 1.2 * sens;
        let over_r = 0.5 + 1.5 * sens;
        let rt60 = s.room_size.clamp(0.1, 3.0);
        let delta = 3.0 * std::f32::consts::LN_10 / rt60;
        let td = 0.05f32;
        let d_frames = ((td / frame_sec).round() as usize).clamp(1, self.history.len() - 1);
        let att = (-2.0 * delta * td).exp();
        let hist_len = self.history.len();
        let delayed = (self.hist_pos + hist_len - d_frames) % hist_len;

        for k in 0..bins {
            let p = self.tmp[k];
            // the first few slices are still partly empty (start-up), so skip them
            let slow = if self.frames_seen <= warm { p } else { 0.9 * self.slow_pow[k] + 0.1 * p };
            self.slow_pow[k] = slow;
            if self.frames_seen >= warm && slow < self.cur_min[k] {
                self.cur_min[k] = slow;
            }
            let mut m = self.cur_min[k];
            for w in &self.sub_mins {
                m = m.min(w[k]);
            }
            let target = m * MIN_BIAS;
            if !self.noise_ready || target < self.noise[k] {
                self.noise[k] = target;
            } else {
                self.noise[k] = 0.9 * self.noise[k] + 0.1 * target;
            }
        }
        self.noise_ready = self.frames_seen > warm + 2;
        self.sub_count += 1;
        if self.sub_count >= sub_len {
            self.sub_count = 0;
            let slot = self.sub_pos % self.sub_mins.len();
            self.sub_mins[slot].copy_from_slice(&self.cur_min);
            self.sub_pos += 1;
            self.cur_min.iter_mut().for_each(|v| *v = f32::MAX);
        }

        // 4. Shares of each part.
        //    Background vs. the rest: decision-directed Wiener rule (Ephraim & Malah), which keeps
        //    random background flicker from leaking through.
        //    Echo vs. voice: late reverb predicted from earlier non-background energy (Lebart).
        // Calmwave's own 3-way network (when AI is on and the model loaded).
        let use_net = s.ai && self.net.is_some();
        let mut net_voice = 0.0f32;
        let df_bins = if use_net { self.net.as_ref().map_or(0, |r| r.df_bins()) } else { 0 };
        if df_bins > 0 {
            // mono mix of the lowest bins, scaled like the training spectra (divided by n)
            let sc = 1.0 / (self.channels as f32 * n as f32);
            for k in 0..df_bins {
                let mut z = Complex32::new(0.0, 0.0);
                for c in 0..self.channels {
                    z += self.spec[c][k];
                }
                self.df_low[k] = z * sc;
            }
        }
        if let (true, Some(r)) = (use_net, self.net.as_mut()) {
            r.step(&self.tmp, &self.df_low);
            let (mut num, mut den) = (0.0f32, 0.0f32);
            for k in 0..bins {
                let f = self.analysis.freqs[k];
                if (250.0..4000.0).contains(&f) {
                    num += self.tmp[k] * r.bin_mask(k, net::VOICE);
                    den += self.tmp[k];
                }
            }
            net_voice = if den > 1e-12 { num / den } else { 0.0 };
        }
        // biases from the knobs, applied to the network's shares
        let bias_bg = ((sens - 0.5) * 3.0).exp();
        let bias_echo = bias_bg * (rt60 / 0.6).powf(0.7);
        // Pause detector for Silence cleanup: rises at once with the network's voice share,
        // falls over ~0.2 s so word endings are never cut.
        let pause = if use_net {
            let fall = (-(hop as f32) / self.sample_rate / 0.2).exp();
            self.presence = net_voice.max(self.presence * fall);
            ((0.45 - self.presence) / 0.25).clamp(0.0, 1.0) * s.silence.clamp(0.0, 1.0)
        } else {
            0.0
        };
        for k in 0..bins {
            let p = self.tmp[k].max(1e-20);
            let noise_k = self.noise[k];
            let nz = (noise_k * over_n).max(1e-20);
            let gamma = p / nz;
            let xi = (0.96 * self.prev_clean[k] / nz + 0.04 * (gamma - 1.0).max(0.0)).max(1e-3);
            let g = xi / (1.0 + xi);
            self.prev_clean[k] = g * g * p;
            let sig = g * p;
            // smoothed non-background power feeds the echo model
            let ss = 0.5 * self.smooth_pow[k] + 0.5 * sig;
            self.smooth_pow[k] = ss;
            let late = att * self.history[delayed][k];
            self.reverb[k] = 0.5 * self.reverb[k] + 0.5 * late;
            let rr = self.reverb[k] * over_r;
            let direct = if ss > 1e-20 { ((ss - rr) / ss).clamp(0.0, 1.0) } else { 1.0 };
            let (mv, mn, mr) = match (use_net, self.net.as_ref()) {
                (true, Some(r)) => {
                    let v_raw = r.bin_mask(k, net::VOICE);
                    let v = v_raw;
                    let e = r.bin_mask(k, net::ECHO) * bias_echo;
                    let b = r.bin_mask(k, net::BACKGROUND) * bias_bg;
                    let t = (v + e + b).max(1e-9);
                    let (v, e, b) = (v / t, e / t, b / t);
                    // Safety floor: where the network hears little voice, the classic tracker's
                    // background share may raise the background (never during speech). Measured:
                    // loud room rumble -0.8 -> 2.1 dB, pure hiss left 21 % -> 7.5 %, voices unchanged.
                    let cb = ((1.0 - g) * (1.0 - v)).clamp(0.0, 1.0);
                    let (v, b, e) = if cb > b && b < 1.0 {
                        let s = (1.0 - cb) / (1.0 - b);
                        (v * s, cb, e * s)
                    } else {
                        (v, b, e)
                    };
                    // Silence cleanup: in pauses, what the network still calls voice is leftover
                    // noise, so hand it to the background.
                    let mv_ = v * pause;
                    let (v, b) = (v - mv_, b + mv_);
                    if k < df_bins {
                        // how much the knobs and the floor scaled the network's voice share
                        self.df_sv[k] = (v / v_raw.max(1e-6)).clamp(0.0, 4.0);
                    }
                    (v, b, e)
                }
                _ => (g * direct, 1.0 - g, g * (1.0 - direct)),
            };
            // gentle smoothing over time keeps the sound from "twinkling"
            self.mask_v[k] = 0.4 * self.mask_v[k] + 0.6 * mv;
            self.mask_n[k] = 0.4 * self.mask_n[k] + 0.6 * mn;
            self.mask_r[k] = 0.4 * self.mask_r[k] + 0.6 * mr;
        }
        // store this frame's non-background power for the echo model
        self.history[self.hist_pos].copy_from_slice(&self.smooth_pow);
        self.hist_pos = (self.hist_pos + 1) % hist_len;

        // 5. Gains per bin (spectral smoothing over 3 bins).
        let (gv, gn, gr) = if s.bypass {
            (1.0, 1.0, 1.0)
        } else {
            // Silence cleanup: in pauses, turn the background and echo down further, up to
            // three times the knob's setting (only when they are being turned down at all).
            let deeper = |db: f32| if db < 0.0 { db_to_gain((db * (1.0 + 2.0 * pause)).max(MIN_DB)) } else { db_to_gain(db) };
            (db_to_gain(s.voice_db), deeper(s.ambience_db), deeper(s.echo_db))
        };
        let mut sum_v = 0.0;
        let mut sum_n = 0.0;
        let mut sum_r = 0.0;
        for k in 0..bins {
            let a = k.saturating_sub(1);
            let b = (k + 1).min(bins - 1);
            let mv = 0.25 * self.mask_v[a] + 0.5 * self.mask_v[k] + 0.25 * self.mask_v[b];
            let mn = 0.25 * self.mask_n[a] + 0.5 * self.mask_n[k] + 0.25 * self.mask_n[b];
            let mr = 0.25 * self.mask_r[a] + 0.5 * self.mask_r[k] + 0.25 * self.mask_r[b];
            let total = (mv + mn + mr).max(1e-9);
            let (mut mv, mut mn, mut mr) = (mv / total, mn / total, mr / total);
            let mut g = gv * mv + gn * mn + gr * mr;
            if k < df_bins {
                // Phase-aware voice: V = s * (v * X(t) + sum_l c_l * X(t - l)). The rest, X - V,
                // is shared between background and echo, so V + rest = X exactly at 0 dB.
                let r = self.net.as_ref().unwrap();
                let v_raw = r.bin_mask(k, net::VOICE);
                let sv = self.df_sv[k];
                let bn = if mn + mr > 1e-9 { mn / (mn + mr) } else { 0.5 };
                let g_rest = gn * bn + gr * (1.0 - bn);
                let (mut pv, mut px) = (0.0f32, 0.0f32);
                for c in 0..self.channels {
                    let x = self.spec[c][k];
                    // Ease the phase-aware correction off where the network is sure the sound is
                    // clean voice: there the plain mask is already right, and on held-out human
                    // speech the gate keeps clean recordings as good as masks alone while keeping
                    // the full gain in heavy noise.
                    let a = ((1.0 - v_raw) / DF_GATE).clamp(0.0, 1.0);
                    let mut corr = r.df_coef(0, k) * x;
                    for l in 1..r.df_order() {
                        corr += r.df_coef(l, k) * self.df_hist[c][l - 1][k];
                    }
                    let mut v = x * v_raw + corr * a;
                    v *= sv;
                    pv += v.norm_sqr();
                    px += x.norm_sqr();
                    self.df_cur[c][k] = x;
                    self.spec[c][k] = v * gv + (x - v) * g_rest;
                }
                let fv = if px > 1e-30 { (pv / px).clamp(0.0, 1.0) } else { mv };
                mv = fv;
                mn = (1.0 - fv) * bn;
                mr = (1.0 - fv) * (1.0 - bn);
                g = gv * mv + gn * mn + gr * mr;
            } else {
                for c in 0..self.channels {
                    self.spec[c][k] *= g;
                }
            }
            let p = self.tmp[k];
            // display (input parts and output)
            let a_ = &mut self.analysis;
            a_.voice[k] = 0.7 * a_.voice[k] + 0.3 * p * mv;
            a_.ambience[k] = 0.7 * a_.ambience[k] + 0.3 * p * mn;
            a_.echo[k] = 0.7 * a_.echo[k] + 0.3 * p * mr;
            a_.output[k] = 0.7 * a_.output[k] + 0.3 * p * g * g;
            sum_v += p * mv;
            sum_n += p * mn;
            sum_r += p * mr;
        }
        // remember this frame's original low bins for the phase-aware filter
        if df_bins > 0 {
            for c in 0..self.channels {
                let h = &mut self.df_hist[c];
                h.rotate_right(1);
                h[0][..df_bins].copy_from_slice(&self.df_cur[c][..df_bins]);
            }
        }
        let tot = sum_v + sum_n + sum_r;
        if tot > 1e-12 {
            let a_ = &mut self.analysis;
            a_.share_voice = 0.9 * a_.share_voice + 0.1 * (sum_v / tot) as f32;
            a_.share_ambience = 0.9 * a_.share_ambience + 0.1 * (sum_n / tot) as f32;
            a_.share_echo = 0.9 * a_.share_echo + 0.1 * (sum_r / tot) as f32;
        }

        // 6. Back to sound, overlap-add.
        // sqrt-Hann in and out = Hann overall, which sums to n / (2 hop) across overlaps
        let scale = (2.0 * hop as f32 / n as f32) / n as f32;
        for c in 0..self.channels {
            // the DC and Nyquist bins must be real for the inverse transform
            self.spec[c][0].im = 0.0;
            self.spec[c][bins - 1].im = 0.0;
            let _ = self.ifft.process_with_scratch(
                &mut self.spec[c],
                &mut self.time_buf,
                &mut self.scratch_i,
            );
            let acc = &mut self.out_accum[c];
            for i in 0..n {
                acc[i] += self.time_buf[i] * self.window[i] * scale;
            }
            self.out_fifo[c][..hop].copy_from_slice(&acc[..hop]);
            acc.copy_within(hop..2 * n, 0);
            for v in &mut acc[2 * n - hop..] {
                *v = 0.0;
            }
            self.in_fifo[c].copy_within(hop..n, 0);
        }
        {
            let a_ = &mut self.analysis;
            a_.ai_active = use_net && !s.bypass;
            let vad = if use_net { net_voice } else { 0.0 };
            a_.voice_activity = if vad > a_.voice_activity { 0.5 * a_.voice_activity + 0.5 * vad } else { 0.9 * a_.voice_activity + 0.1 * vad };
        }
        self.frames_seen += 1;

        // Safety net: if anything above produced garbage (this frame's output, the network's
        // memory, the meters), start over instead of carrying it into every later frame.
        let healthy = self.out_fifo.iter().all(|f| f[..hop].iter().all(|v| v.is_finite()))
            && self.net.as_ref().is_none_or(|r| r.is_finite())
            && self.analysis_is_finite();
        if !healthy {
            self.recover();
        }
    }

    fn analysis_is_finite(&self) -> bool {
        let a = &self.analysis;
        [a.share_voice, a.share_ambience, a.share_echo, a.voice_activity, a.in_level, a.out_level]
            .iter()
            .all(|v| v.is_finite())
            && [&a.voice, &a.ambience, &a.echo, &a.output].iter().all(|s| s.iter().all(|v| v.is_finite()))
    }

    /// Drop everything that may hold garbage: the estimates, the network's memory, this
    /// frame's output and the overlap tail (a few milliseconds of silence once), the pictures.
    fn recover(&mut self) {
        self.recoveries = self.recoveries.saturating_add(1);
        self.reset_state();
        let hop = self.hop;
        for c in 0..self.channels {
            self.out_fifo[c][..hop].iter_mut().for_each(|v| *v = 0.0);
            self.out_accum[c].iter_mut().for_each(|v| *v = 0.0);
        }
        let a = &mut self.analysis;
        for s in [&mut a.voice, &mut a.ambience, &mut a.echo, &mut a.output] {
            s.iter_mut().for_each(|v| *v = 0.0);
        }
        a.share_voice = 0.0;
        a.share_ambience = 0.0;
        a.share_echo = 0.0;
        a.voice_activity = 0.0;
        a.in_level = 0.0;
        a.out_level = 0.0;
    }

    /// Test hook: put garbage into the engine's memory the way a numerical accident would.
    #[cfg(test)]
    fn poison_for_test(&mut self) {
        self.mask_v[5] = f32::NAN;
        self.smooth_pow[7] = f32::NAN;
        self.analysis.share_voice = f32::NAN;
        if let Some(r) = &mut self.net {
            r.poison_for_test();
        }
    }
}

/// Process a whole recording (interleaved) with the given settings, returning a new buffer of
/// the same length with the latency removed.
pub fn render_offline(input: &[f32], channels: usize, sample_rate: f32, settings: Settings) -> Vec<f32> {
    render_offline_with_model(input, channels, sample_rate, settings, net::builtin_model())
}

/// `render_offline` with a network of your choosing (see `Processor::with_model`).
pub fn render_offline_with_model(
    input: &[f32],
    channels: usize,
    sample_rate: f32,
    settings: Settings,
    model: Option<&'static net::NetModel>,
) -> Vec<f32> {
    render_offline_progress(input, channels, sample_rate, settings, model, |_| true).expect("never cancelled")
}

/// `render_offline` for a long recording: `progress` is called now and then with the share done
/// (0..1); return `false` from it to cancel, in which case the result is `None`.
pub fn render_offline_progress(
    input: &[f32],
    channels: usize,
    sample_rate: f32,
    settings: Settings,
    model: Option<&'static net::NetModel>,
    mut progress: impl FnMut(f32) -> bool,
) -> Option<Vec<f32>> {
    let mut p = Processor::with_model(sample_rate, channels, model);
    p.set_settings(settings);
    let lat = p.latency();
    let mut data = input.to_vec();
    data.extend(std::iter::repeat_n(0.0, lat * channels));
    let total = data.len().max(1) as f32;
    let block = 512 * channels;
    let mut done = 0usize;
    for (i, chunk) in data.chunks_mut(block).enumerate() {
        p.process_interleaved(chunk);
        done += chunk.len();
        if i % 256 == 0 && !progress(done as f32 / total) {
            return None;
        }
    }
    progress(1.0);
    data.drain(..lat * channels);
    data.truncate(input.len());
    Some(data)
}

/// How much of the recording before a jump the engine listens to (silently) so that it
/// knows the background and the room again: a little longer than its 1.8 s background memory.
pub const SEEK_PREROLL_SECONDS: f32 = 2.5;

/// A processor that is ready to carry on playing `input` (interleaved, `channels` per frame)
/// from frame `position`, as if it had been playing all along: it first listens, with the
/// output thrown away, to up to `preroll` frames before that point.
///
/// A plain `reset()` would start the background tracker and the network from nothing, so the
/// first second after every jump would sound different from the same moment of a saved file.
/// The listening starts on a whole number of hops from the start of the recording, so the
/// frames line up exactly as they do when the file is played or rendered from the beginning.
pub fn warmed_up(
    input: &[f32],
    channels: usize,
    sample_rate: f32,
    settings: Settings,
    position: usize,
    preroll: usize,
) -> Processor {
    let mut p = Processor::new(sample_rate, channels);
    p.set_settings(settings);
    let ch = p.channels();
    let frames = input.len() / ch;
    let position = position.min(frames);
    let hop = p.hop;
    let start = position.saturating_sub(preroll) / hop * hop;
    let mut scratch: Vec<f32> = Vec::with_capacity(4096 * ch);
    let mut at = start;
    while at < position {
        let end = (at + 4096).min(position);
        scratch.clear();
        scratch.extend_from_slice(&input[at * ch..end * ch]);
        p.process_interleaved(&mut scratch);
        at = end;
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unity_gains_pass_sound_through() {
        let sr = 48_000.0;
        let input: Vec<f32> = (0..48_000)
            .map(|i| (i as f32 * 0.031).sin() * 0.5 + ((i * 7919) % 101) as f32 / 404.0 - 0.125)
            .collect();
        let out = render_offline(&input, 1, sr, Settings::default());
        let mut err = 0.0f32;
        for i in 2048..input.len() - 2048 {
            err = err.max((out[i] - input[i]).abs());
        }
        eprintln!("unity (mono, AI on): max error {err:.2e}");
        assert!(err < 2e-6, "max error {err}");
    }

    #[test]
    fn removing_background_lowers_steady_noise() {
        let sr = 48_000.0;
        let mut seed = 1u32;
        let input: Vec<f32> = (0..96_000)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / (1u32 << 24) as f32 * 0.2 - 0.1
            })
            .collect();
        let mut s = Settings::default();
        s.ambience_db = MIN_DB;
        let out = render_offline(&input, 1, sr, s);
        let e_in: f32 = input[48_000..].iter().map(|v| v * v).sum();
        let e_out: f32 = out[48_000..].iter().map(|v| v * v).sum();
        assert!(e_out < e_in * 0.25, "in {e_in} out {e_out}");
    }
}

#[cfg(test)]
mod ai_tests {
    use super::*;

    /// A rough synthetic voice: a gliding pitch with harmonics shaped by three formants, in
    /// syllable-like bursts.
    fn voice_like(len: usize, sr: f32) -> Vec<f32> {
        let mut phase = 0.0f32;
        (0..len)
            .map(|i| {
                let t = i as f32 / sr;
                let f0 = 130.0 + 40.0 * (2.0 * PI * 0.7 * t).sin();
                phase += 2.0 * PI * f0 / sr;
                let syl = (t * 3.0) % 1.0;
                let env = if syl < 0.6 { (syl / 0.6 * PI).sin().powf(0.7) } else { 0.0 };
                let mut v = 0.0;
                for h in 1..40 {
                    let f = h as f32 * f0;
                    if f > 7000.0 {
                        break;
                    }
                    let form = |c: f32, bw: f32| 1.0 / (1.0 + ((f - c) / bw).powi(2));
                    let a = form(600.0, 150.0) + 0.6 * form(1400.0, 200.0) + 0.3 * form(2600.0, 300.0);
                    v += a / h as f32 * (phase * h as f32).sin();
                }
                0.15 * env * v
            })
            .collect()
    }

    fn hiss(len: usize, amp: f32, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * amp
            })
            .collect()
    }

    #[test]
    fn passthrough_with_ai_at_44k_and_48k() {
        for &sr in &[44_100.0f32, 48_000.0] {
            let input: Vec<f32> = (0..sr as usize)
                .map(|i| (i as f32 * 0.031).sin() * 0.5 + ((i * 7919) % 101) as f32 / 404.0 - 0.125)
                .collect();
            let out = render_offline(&input, 2, sr, Settings::default());
            let mut err = 0.0f32;
            for i in 4096..input.len() - 4096 {
                err = err.max((out[i] - input[i]).abs());
            }
            eprintln!("unity (stereo, AI on) at {sr}: max error {err:.2e}");
            assert!(err < 2e-6, "sr {sr}: max error {err}");
        }
    }

    /// Reports SNR before/after for classic and AI, and requires the AI to clean at least as well.
    #[test]
    fn ai_cleans_noisy_voice_at_least_as_well_as_classic() {
        for &sr in &[48_000.0f32, 44_100.0] {
            let len = (sr * 6.0) as usize;
            let voice = voice_like(len, sr);
            let noise = hiss(len, 0.03, 11);
            let mix: Vec<f32> = voice.iter().zip(&noise).map(|(v, n)| v + n).collect();
            let snr = |out: &[f32]| {
                let start = (sr * 2.0) as usize;
                let es: f32 = voice[start..].iter().map(|v| v * v).sum();
                let ee: f32 = out[start..].iter().zip(&voice[start..]).map(|(o, v)| (o - v) * (o - v)).sum();
                10.0 * (es / ee.max(1e-12)).log10()
            };
            let mut s = Settings::default();
            s.ambience_db = MIN_DB;
            s.echo_db = 0.0;
            s.ai = false;
            let classic = render_offline(&mix, 1, sr, s);
            s.ai = true;
            let ai = render_offline(&mix, 1, sr, s);
            let (a, b, c) = (snr(&mix), snr(&classic), snr(&ai));
            eprintln!("sr {sr}: input SNR {a:.1} dB, classic {b:.1} dB, AI {c:.1} dB");
            assert!(b > a, "classic made it worse");
            assert!(c > a + 3.0, "AI should clean clearly: {a} -> {c}");
            assert!(c >= b - 0.5, "AI {c} vs classic {b}");
        }
    }

    /// Noise that keeps changing level (people moving, traffic passing): the classic tracker
    /// lags behind, the network follows.
    #[test]
    fn ai_follows_changing_noise() {
        let sr = 48_000.0;
        let len = (sr * 8.0) as usize;
        let voice = voice_like(len, sr);
        let base = hiss(len, 1.0, 21);
        let mut lp = 0.0f32;
        let noise: Vec<f32> = base
            .iter()
            .enumerate()
            .map(|(i, n)| {
                lp = 0.85 * lp + 0.15 * n; // darker, more like a room than white hiss
                let seg = (i as f32 / (0.7 * sr)) as usize;
                let lvl = if seg % 2 == 0 { 0.02 } else { 0.12 };
                lvl * lp
            })
            .collect();
        let mix: Vec<f32> = voice.iter().zip(&noise).map(|(v, n)| v + n).collect();
        let snr = |out: &[f32]| {
            let start = (sr * 2.0) as usize;
            let es: f32 = voice[start..].iter().map(|v| v * v).sum();
            let ee: f32 = out[start..].iter().zip(&voice[start..]).map(|(o, v)| (o - v) * (o - v)).sum();
            10.0 * (es / ee.max(1e-12)).log10()
        };
        let mut s = Settings::default();
        s.ambience_db = MIN_DB;
        s.ai = false;
        let classic = render_offline(&mix, 1, sr, s);
        s.ai = true;
        let ai = render_offline(&mix, 1, sr, s);
        let (a, b, c) = (snr(&mix), snr(&classic), snr(&ai));
        eprintln!("changing noise: input SNR {a:.1} dB, classic {b:.1} dB, AI {c:.1} dB");
        assert!(c > b, "AI {c} should beat classic {b} on changing noise");
    }

    #[test]
    fn ai_removes_steady_hiss() {
        let sr = 48_000.0;
        let input = hiss(96_000, 0.1, 5);
        let mut s = Settings::default();
        s.ambience_db = MIN_DB;
        let out = render_offline(&input, 1, sr, s);
        s.ai = false;
        let classic = render_offline(&input, 1, sr, s);
        let e_in: f32 = input[48_000..].iter().map(|v| v * v).sum();
        let e_out: f32 = out[48_000..].iter().map(|v| v * v).sum();
        let e_cl: f32 = classic[48_000..].iter().map(|v| v * v).sum();
        eprintln!("hiss kept: AI {:.4}, classic {:.4}", e_out / e_in, e_cl / e_in);
        assert!(e_out < e_in * 0.3 && e_out < e_cl + 0.05 * e_in, "in {e_in} out {e_out} classic {e_cl}");
    }
}

#[cfg(test)]
mod voice_tests {
    use super::*;

    #[test]
    fn removing_background_keeps_speech_like_bursts() {
        let sr = 48_000.0;
        let mut seed = 7u32;
        // 0.2 s bursts every 0.5 s, like syllables
        let tone: Vec<f32> = (0..96_000)
            .map(|i| {
                let ph = (i % 24_000) as f32 / 24_000.0;
                let env = if ph < 0.4 { (ph / 0.4 * PI).sin() } else { 0.0 };
                0.3 * env * (i as f32 * 2.0 * PI * 1000.0 / sr).sin()
            })
            .collect();
        let input: Vec<f32> = tone
            .iter()
            .map(|t| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                t + (seed >> 8) as f32 / (1u32 << 24) as f32 * 0.1 - 0.05
            })
            .collect();
        // pure beeps aren't speech: this checks the classic tracker (the network treats them as noise)
        let mut s = Settings::default();
        s.ambience_db = MIN_DB;
        s.ai = false;
        let out = render_offline(&input, 1, sr, s);
        let e_tone: f32 = tone[48_000..].iter().map(|v| v * v).sum();
        let e_out: f32 = out[48_000..].iter().map(|v| v * v).sum();
        let e_err: f32 = out[48_000..].iter().zip(&tone[48_000..]).map(|(o, t)| (o - t) * (o - t)).sum();
        assert!(e_out > 0.85 * e_tone, "tone {e_tone} out {e_out}");
        assert!(e_err < 0.2 * e_tone, "error {e_err}");
    }
}

#[cfg(test)]
mod robustness_tests {
    use super::*;

    /// First `seconds` of the held-out human speaker, peak-normalised, with a little hiss.
    fn speech_with_hiss(seconds: f32) -> Vec<f32> {
        let path = format!("{}/testdata/heldout_speaker48k.wav", env!("CARGO_MANIFEST_DIR"));
        let mut r = hound::WavReader::open(&path).expect(&path);
        let v: Vec<f32> = r.samples::<i16>().map(|s| s.unwrap() as f32 / 32768.0).collect();
        let peak = v.iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-6);
        let mut seed = 5u32;
        v.iter()
            .take((seconds * 48_000.0) as usize)
            .map(|x| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                x * 0.5 / peak + ((seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * 0.01
            })
            .collect()
    }

    fn cleaning() -> Settings {
        Settings { ambience_db: -12.0, echo_db: -12.0, ..Settings::default() }
    }

    fn snr_db(reference: &[f32], x: &[f32]) -> f32 {
        let es: f32 = reference.iter().map(|v| v * v).sum();
        let ee: f32 = x.iter().zip(reference).map(|(a, b)| (a - b) * (a - b)).sum();
        10.0 * (es / ee.max(1e-20)).log10()
    }

    /// A few garbage samples from a host (NaN, infinities, huge values) must not leave the
    /// engine producing garbage afterwards.
    #[test]
    fn bad_input_samples_do_not_poison_the_output() {
        let sr = 48_000.0;
        let clean_in = speech_with_hiss(6.0);
        let mut bad_in = clean_in.clone();
        let at = 96_000;
        let junk = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e30, f32::NAN, f32::MAX, -f32::MAX, 0.0];
        bad_in[at..at + junk.len()].copy_from_slice(&junk);

        let clean = render_offline(&clean_in, 1, sr, cleaning());
        let bad = render_offline(&bad_in, 1, sr, cleaning());

        let nonfinite = bad.iter().filter(|v| !v.is_finite()).count();
        assert_eq!(nonfinite, 0, "{nonfinite} non-finite output samples");
        // 1.5 s after the glitch the engine must be back to what it would have produced anyway
        let from = (3.5 * sr) as usize;
        let snr = snr_db(&clean[from..], &bad[from..]);
        eprintln!("after bad samples: output matches the clean run to {snr:.1} dB");
        assert!(snr > 30.0, "engine did not recover: {snr:.1} dB");
    }

    /// Bypass must hand back the input untouched, however far everything is turned down.
    #[test]
    fn bypass_passes_real_speech_through_untouched() {
        let sr = 48_000.0;
        let input = speech_with_hiss(3.0);
        let st = Settings {
            voice_db: MIN_DB,
            ambience_db: MIN_DB,
            echo_db: MIN_DB,
            output_db: -24.0,
            bypass: true,
            ..Settings::default()
        };
        let out = render_offline(&input, 1, sr, st);
        let err = input[4096..input.len() - 4096]
            .iter()
            .zip(&out[4096..])
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        eprintln!("bypass on speech: max error {err:.2e}");
        assert!(err < 2e-6, "bypass changed the sound: {err}");
    }

    /// Bad input is dealt with at the door, so the self-check never has to fire for it, and
    /// ordinary audio never trips the self-check either.
    #[test]
    fn self_check_stays_quiet_on_good_and_bad_input() {
        let sr = 48_000.0;
        let mut data = speech_with_hiss(4.0);
        data[50_000] = f32::NAN;
        data[50_001] = f32::INFINITY;
        data[50_002] = 3.0e38;
        let mut p = Processor::new(sr, 2);
        p.set_settings(cleaning());
        let mut stereo: Vec<f32> = data.iter().flat_map(|&x| [x, x]).collect();
        for chunk in stereo.chunks_mut(960) {
            p.process_interleaved(chunk);
        }
        assert_eq!(p.recoveries(), 0);
        assert!(stereo.iter().all(|v| v.is_finite()));
        assert!(p.analysis().in_level.is_finite() && p.analysis().in_level <= SAMPLE_LIMIT);
    }

    /// If the engine's own memory ever does turn to NaN, it must notice and start over,
    /// once, and the output must stay clean.
    #[test]
    fn poisoned_memory_recovers_once() {
        let sr = 48_000.0;
        let mut data = speech_with_hiss(4.0);
        let (first, second) = data.split_at_mut(96_000);
        let mut p = Processor::new(sr, 1);
        p.set_settings(cleaning());
        p.process_interleaved(first);
        p.poison_for_test();
        for chunk in second.chunks_mut(480) {
            p.process_interleaved(chunk);
            assert!(chunk.iter().all(|v| v.is_finite()), "non-finite output after poison");
        }
        assert_eq!(p.recoveries(), 1);
        let a = p.analysis();
        assert!(a.share_voice.is_finite() && a.voice.iter().all(|v| v.is_finite()));
        // and it is working again, not just quiet
        let tail: f32 = second[second.len() - 48_000..].iter().map(|v| v * v).sum();
        assert!(tail > 1e-3, "output is silent after recovery: {tail}");
    }

    /// Values that are not numbers in the settings (a host glitch) must not reach the filters.
    #[test]
    fn nonsense_settings_are_ignored() {
        let sr = 48_000.0;
        let mut data = speech_with_hiss(2.0);
        let mut p = Processor::new(sr, 1);
        p.set_settings(Settings {
            voice_db: f32::NAN,
            ambience_db: f32::INFINITY,
            echo_db: f32::NEG_INFINITY,
            output_db: f32::NAN,
            sensitivity: f32::NAN,
            room_size: f32::NAN,
            silence: f32::NAN,
            ..Settings::default()
        });
        for chunk in data.chunks_mut(480) {
            p.process_interleaved(chunk);
        }
        assert_eq!(p.recoveries(), 0);
        assert!(data.iter().all(|v| v.is_finite()));
        let s = p.settings();
        assert_eq!(s.voice_db, 0.0, "NaN falls back to the default");
        assert_eq!(s.ambience_db, MAX_DB, "+infinity is the loudest allowed");
        assert_eq!(s.echo_db, MIN_DB, "-infinity means off");
        assert_eq!((s.output_db, s.sensitivity, s.room_size, s.silence), (0.0, 0.5, 0.6, 0.5));
    }
}

#[cfg(test)]
mod seek_tests {
    use super::*;

    fn speech(seconds: f32) -> Vec<f32> {
        let path = format!("{}/testdata/heldout_speaker48k.wav", env!("CARGO_MANIFEST_DIR"));
        let mut r = hound::WavReader::open(&path).expect(&path);
        let v: Vec<f32> = r.samples::<i16>().map(|s| s.unwrap() as f32 / 32768.0).collect();
        let peak = v.iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-6);
        let mut seed = 9u32;
        v.iter()
            .take((seconds * 48_000.0) as usize)
            .map(|x| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                x * 0.5 / peak + ((seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * 0.02
            })
            .collect()
    }

    fn run(p: &mut Processor, input: &[f32]) -> Vec<f32> {
        let mut out = input.to_vec();
        for chunk in out.chunks_mut(480) {
            p.process_interleaved(chunk);
        }
        out
    }

    fn snr_db(reference: &[f32], x: &[f32]) -> f32 {
        let es: f32 = reference.iter().map(|v| v * v).sum();
        let ee: f32 = x.iter().zip(reference).map(|(a, b)| (a - b) * (a - b)).sum();
        10.0 * (es / ee.max(1e-20)).log10()
    }

    /// After a jump, the sound must match what continuous playback gives at that moment (and so
    /// what a saved file contains), which a cold restart does not.
    #[test]
    fn warm_start_matches_continuous_playback() {
        let sr = 48_000.0;
        let input = speech(10.0);
        let st = Settings { ambience_db: -12.0, echo_db: -12.0, ..Settings::default() };

        let mut cont = Processor::new(sr, 1);
        cont.set_settings(st);
        let reference = run(&mut cont, &input);

        let pos = (6.0 * sr) as usize + 137; // deliberately not on a frame boundary
        let span = (1.0 * sr) as usize;
        let preroll = (SEEK_PREROLL_SECONDS * sr) as usize;

        let mut warm = warmed_up(&input, 1, sr, st, pos, preroll);
        let warm_out = run(&mut warm, &input[pos..pos + span]);
        let mut cold = Processor::new(sr, 1);
        cold.set_settings(st);
        let cold_out = run(&mut cold, &input[pos..pos + span]);

        let want = &reference[pos..pos + span];
        let (w, c) = (snr_db(want, &warm_out), snr_db(want, &cold_out));
        eprintln!("1 s after a jump, match with continuous playback: warm start {w:.1} dB, cold start {c:.1} dB");
        assert!(w > 45.0, "warm start does not match continuous playback: {w:.1} dB");
        assert!(w > c + 15.0, "warm start {w:.1} dB is not clearly better than cold {c:.1} dB");
    }

    /// Jumping to the very start, or past the end, must not misbehave.
    #[test]
    fn warm_start_edges() {
        let sr = 48_000.0;
        let input = speech(2.0);
        let st = Settings::default();
        let mut a = warmed_up(&input, 1, sr, st, 0, 120_000);
        let mut b = warmed_up(&input, 1, sr, st, input.len() + 5_000, 120_000);
        let mut c = warmed_up(&[], 1, sr, st, 100, 100);
        for p in [&mut a, &mut b, &mut c] {
            let out = run(p, &input[..4800]);
            assert!(out.iter().all(|v| v.is_finite()));
            assert_eq!(p.recoveries(), 0);
        }
    }
}

#[cfg(test)]
mod column_tests {
    use super::*;

    fn analysis(sr: f32, n: usize) -> Analysis {
        let bins = n / 2 + 1;
        Analysis {
            sample_rate: sr,
            freqs: (0..bins).map(|k| k as f32 * sr / n as f32).collect(),
            voice: vec![1.0; bins],
            ambience: (0..bins).map(|k| k as f32).collect(),
            echo: vec![0.0; bins],
            output: vec![2.0; bins],
            ..Default::default()
        }
    }

    #[test]
    fn columns_cover_the_axis_and_fill_the_gaps() {
        let a = analysis(48_000.0, 512); // bins 93.75 Hz apart: the low columns have no bin of their own
        let cols = 120;
        let (mut v, mut m, mut e, mut o, mut n) = (vec![0.0; cols], vec![0.0; cols], vec![0.0; cols], vec![0.0; cols], vec![0u32; cols]);
        let (first, last) = a.log_columns(30.0, 20_000.0, [&mut v, &mut m, &mut e, &mut o], &mut n).expect("data");
        // the first bin above 30 Hz is 93.75 Hz, a bit under a third of the way along the axis
        assert!(first > 10 && first < 40, "first column {first}");
        assert_eq!(last, cols - 1, "the top bin (24 kHz) is out of range, but 20 kHz is not");
        for c in first..=last {
            assert!((v[c] - 1.0).abs() < 1e-5 && (o[c] - 2.0).abs() < 1e-5 && e[c] == 0.0, "column {c}");
        }
        // the ambience grows with frequency, and no column inside the range is left empty
        assert!(m[first..=last].windows(2).all(|w| w[1] >= w[0] - 1e-3), "not rising");
        assert!(m[first..=last].iter().all(|x| *x > 0.0));
    }

    #[test]
    fn columns_refuse_nonsense() {
        let a = analysis(48_000.0, 512);
        let mut one = vec![0.0; 10];
        let mut other = vec![0.0; 11];
        let mut n = vec![0u32; 10];
        assert!(a.log_columns(30.0, 20_000.0, [&mut one.clone(), &mut one.clone(), &mut one.clone(), &mut other], &mut n).is_none());
        assert!(Analysis::default().log_columns(30.0, 20_000.0, [&mut one.clone(), &mut one.clone(), &mut one.clone(), &mut one], &mut n).is_none());
        assert!(a.log_columns(30.0, 20_000.0, [&mut [], &mut [], &mut [], &mut []], &mut []).is_none());
    }
}

#[cfg(test)]
mod progress_tests {
    use super::*;

    #[test]
    fn progress_reports_and_can_cancel() {
        let input: Vec<f32> = (0..48_000 * 4).map(|i| 0.2 * (i as f32 * 0.02).sin()).collect();
        let mut seen = Vec::new();
        let full = render_offline_progress(&input, 1, 48_000.0, Settings::default(), net::builtin_model(), |p| {
            seen.push(p);
            true
        })
        .expect("finishes");
        assert_eq!(full, render_offline(&input, 1, 48_000.0, Settings::default()), "same result as before");
        assert!(seen.len() >= 2 && seen.windows(2).all(|w| w[1] >= w[0]) && *seen.last().unwrap() == 1.0, "{seen:?}");
        let mut calls = 0;
        let cancelled = render_offline_progress(&input, 1, 48_000.0, Settings::default(), net::builtin_model(), |_| {
            calls += 1;
            false
        });
        assert!(cancelled.is_none());
        assert_eq!(calls, 1, "stops at the first refusal");
    }
}
