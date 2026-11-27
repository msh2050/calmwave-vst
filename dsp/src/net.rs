//! Calmwave's own 3-way network: for every frequency band below 8 kHz it says how much of the
//! sound is voice, echo and background (a softmax, so the three shares always add up to 1).
//!
//! Version 2 models are also phase-aware ("deep filtering", the idea behind DeepFilterNet): for
//! the lowest `df_bins` bins the network gives a small complex filter over the current and the
//! previous `df_order - 1` frames, which rebuilds the voice with its phase:
//! `V = v_mask * X(t) + sum_l c_l * X(t - l)`.
//!
//! Trained by `app/train/train.py` on LibriSpeech speech (CC BY 4.0) with generated rooms and
//! backgrounds. The model file carries the band edges, the floor-tracker settings, the deep-filter
//! size and the feature normalisation, so this file and `app/train/common.py` stay in step.

use realfft::num_complex::Complex32;
use std::sync::OnceLock;

static MODEL_BYTES: &[u8] = include_bytes!("../model/calmwave_net.bin");
static MODEL: OnceLock<Option<NetModel>> = OnceLock::new();

/// The built-in trained model (parsed once).
pub fn builtin_model() -> Option<&'static NetModel> {
    MODEL.get_or_init(|| NetModel::parse(MODEL_BYTES).ok()).as_ref()
}

pub const VOICE: usize = 0;
pub const ECHO: usize = 1;
pub const BACKGROUND: usize = 2;
const PHASE_EPS: f32 = 1e-14;

pub struct NetModel {
    pub bands: usize,
    pub nfeat: usize,
    pub embed: usize,
    pub hidden: usize,
    pub parts: usize,
    /// Bins the phase-aware filter covers (0 for a version 1 model).
    pub df_bins: usize,
    /// Frames each phase-aware filter spans.
    pub df_order: usize,
    pub rise_slow_db_s: f32,
    pub rise_fast_db_s: f32,
    pub gap_db: f32,
    pub edges: Vec<f32>,
    mean: Vec<f32>,
    std: Vec<f32>,
    w_in: Vec<f32>,
    b_in: Vec<f32>,
    w_ih: Vec<f32>,
    w_hh: Vec<f32>,
    b_ih: Vec<f32>,
    b_hh: Vec<f32>,
    w_out: Vec<f32>,
    b_out: Vec<f32>,
}

impl NetModel {
    pub fn parse(b: &[u8]) -> Result<Self, String> {
        if b.len() < 40 || &b[..4] != b"CWN1" {
            return Err("not a Calmwave network file".into());
        }
        let u = |i: usize| u32::from_le_bytes(b[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize;
        let ver = u(0);
        let (nb, nfeat, embed, hidden, parts) = (u(1), u(2), u(3), u(4), u(5));
        let (df_bins, df_order, header) = match ver {
            1 => (0, 0, 28),
            2 => (u(6), u(7), 36),
            _ => return Err(format!("unsupported network file version {ver}")),
        };
        if parts != 3 {
            return Err("network must have 3 parts".into());
        }
        let f = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let (rs, rf, gap) = (f(header), f(header + 4), f(header + 8));
        let mut off = header + 12;
        let mut take = |count: usize| -> Result<Vec<f32>, String> {
            let end = off + 4 * count;
            if end > b.len() {
                return Err("network file is cut short".into());
            }
            let v = b[off..end].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            off = end;
            Ok(v)
        };
        let nout = nb * parts + 2 * df_order * df_bins;
        let m = NetModel {
            bands: nb,
            nfeat,
            embed,
            hidden,
            parts,
            df_bins,
            df_order,
            rise_slow_db_s: rs,
            rise_fast_db_s: rf,
            gap_db: gap,
            edges: take(nb + 1)?,
            mean: take(nfeat)?,
            std: take(nfeat)?,
            w_in: take(embed * nfeat)?,
            b_in: take(embed)?,
            w_ih: take(3 * hidden * embed)?,
            w_hh: take(3 * hidden * hidden)?,
            b_ih: take(3 * hidden)?,
            b_hh: take(3 * hidden)?,
            w_out: take(nout * hidden)?,
            b_out: take(nout)?,
        };
        if off != b.len() || nfeat != 2 * nb + 2 * df_bins {
            return Err("network file has an unexpected layout".into());
        }
        Ok(m)
    }

    /// Highest frequency the network covers (Hz).
    pub fn top_hz(&self) -> f32 {
        *self.edges.last().unwrap()
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Runs the network frame by frame on the engine's spectrum. All buffers are made up front.
pub struct NetRunner {
    m: &'static NetModel,
    band_of_bin: Vec<i32>,
    band_count: Vec<f32>,
    bp: Vec<f32>,
    floor: Vec<f32>,
    started: bool,
    rise_slow: f32,
    rise_fast: f32,
    gap: f32,
    prev_low: Vec<Complex32>,
    feat: Vec<f32>,
    e: Vec<f32>,
    gx: Vec<f32>,
    gh: Vec<f32>,
    h: Vec<f32>,
    /// Latest masks per band: `masks[b * 3 + part]`.
    pub masks: Vec<f32>,
    /// Latest phase-aware filter: `coef[((l * df_bins + k) * 2) + 0/1]` (real, imaginary).
    pub coef: Vec<f32>,
    // per-bin interpolation: (lower band, upper band, weight of upper) or high-band marker
    interp: Vec<(i32, i32, f32)>,
}

impl NetRunner {
    pub fn new(m: &'static NetModel, sample_rate: f32, n: usize) -> Self {
        let bins = n / 2 + 1;
        let nb = m.bands;
        let mut band_of_bin = vec![-1i32; bins];
        let mut band_count = vec![0.0f32; nb];
        for k in 0..bins {
            let f = k as f64 * sample_rate as f64 / n as f64;
            for b in 0..nb {
                if m.edges[b] as f64 <= f && f < m.edges[b + 1] as f64 {
                    band_of_bin[k] = b as i32;
                    band_count[b] += 1.0;
                    break;
                }
            }
        }
        let centres: Vec<f32> = (0..nb).map(|b| 0.5 * (m.edges[b] + m.edges[b + 1])).collect();
        let interp = (0..bins)
            .map(|k| {
                let f = k as f32 * sample_rate / n as f32;
                if f >= m.top_hz() {
                    (-1, -1, 0.0)
                } else if f <= centres[0] {
                    (0, 0, 0.0)
                } else if f >= centres[nb - 1] {
                    (nb as i32 - 1, nb as i32 - 1, 0.0)
                } else {
                    let mut b = 0;
                    while centres[b + 1] < f {
                        b += 1;
                    }
                    let w = (f - centres[b]) / (centres[b + 1] - centres[b]);
                    (b as i32, b as i32 + 1, w)
                }
            })
            .collect();
        let fps = sample_rate / (n / 2) as f32;
        let mut r = NetRunner {
            m,
            band_of_bin,
            band_count,
            bp: vec![0.0; nb],
            floor: vec![0.0; nb],
            started: false,
            rise_slow: m.rise_slow_db_s / 10.0 / fps,
            rise_fast: m.rise_fast_db_s / 10.0 / fps,
            gap: m.gap_db / 10.0,
            prev_low: vec![Complex32::new(0.0, 0.0); m.df_bins],
            feat: vec![0.0; m.nfeat],
            e: vec![0.0; m.embed],
            gx: vec![0.0; 3 * m.hidden],
            gh: vec![0.0; 3 * m.hidden],
            h: vec![0.0; m.hidden],
            masks: vec![1.0 / 3.0; nb * 3],
            coef: vec![0.0; 2 * m.df_order * m.df_bins],
            interp,
        };
        r.reset();
        r
    }

    pub fn reset(&mut self) {
        self.h.iter_mut().for_each(|v| *v = 0.0);
        self.started = false;
        self.masks.iter_mut().for_each(|v| *v = 1.0 / 3.0);
        self.coef.iter_mut().for_each(|v| *v = 0.0);
        self.prev_low.iter_mut().for_each(|v| *v = Complex32::new(0.0, 0.0));
    }

    /// False if the network's memory or latest answers contain NaN or infinity.
    pub fn is_finite(&self) -> bool {
        self.h.iter().chain(&self.masks).chain(&self.coef).all(|v| v.is_finite())
    }

    /// Test hook: make the memory garbage.
    #[cfg(test)]
    pub(crate) fn poison_for_test(&mut self) {
        self.h[0] = f32::NAN;
    }

    pub fn bands(&self) -> usize {
        self.m.bands
    }

    pub fn df_bins(&self) -> usize {
        self.m.df_bins
    }

    pub fn df_order(&self) -> usize {
        self.m.df_order
    }

    /// Complex filter tap `l` (0 = current frame) for bin `k`.
    #[inline]
    pub fn df_coef(&self, l: usize, k: usize) -> Complex32 {
        let i = (l * self.m.df_bins + k) * 2;
        Complex32::new(self.coef[i], self.coef[i + 1])
    }

    /// Raw (un-normalised) features of the latest frame, for tests.
    pub fn features(&self) -> &[f32] {
        &self.feat
    }

    /// Feed one frame: its power spectrum (per bin) and the complex spectrum of the mono mix,
    /// divided by the FFT size (at least `df_bins` bins). Updates `masks` and `coef`.
    pub fn step(&mut self, power: &[f32], low: &[Complex32]) {
        let m = self.m;
        let nb = m.bands;
        self.bp.iter_mut().for_each(|v| *v = 0.0);
        for (k, &b) in self.band_of_bin.iter().enumerate() {
            if b >= 0 {
                self.bp[b as usize] += power[k];
            }
        }
        for b in 0..nb {
            let c = self.band_count[b];
            let p = if c > 0.0 { self.bp[b] / c } else { 0.0 };
            let lp = (p + 1e-12).log10();
            if !self.started {
                self.floor[b] = lp;
            }
            let rise = if lp - self.floor[b] > self.gap { self.rise_fast } else { self.rise_slow };
            self.floor[b] = lp.min(self.floor[b] + rise);
            self.feat[b] = lp;
            self.feat[nb + b] = lp - self.floor[b];
        }
        // inter-frame phase advance of the lowest bins
        let kd = m.df_bins;
        for k in 0..kd {
            let z = low[k] * self.prev_low[k].conj();
            let mag = z.norm() + PHASE_EPS;
            self.feat[2 * nb + k] = z.re / mag;
            self.feat[2 * nb + kd + k] = z.im / mag;
            self.prev_low[k] = low[k];
        }
        self.started = true;
        // input layer
        let nf = m.nfeat;
        for j in 0..m.embed {
            let row = &m.w_in[j * nf..(j + 1) * nf];
            let mut s = m.b_in[j];
            for i in 0..nf {
                s += row[i] * (self.feat[i] - m.mean[i]) / m.std[i];
            }
            self.e[j] = s.tanh();
        }
        // GRU (PyTorch gate order r, z, n)
        let hs = m.hidden;
        for j in 0..3 * hs {
            let row = &m.w_ih[j * m.embed..(j + 1) * m.embed];
            let mut s = m.b_ih[j];
            for i in 0..m.embed {
                s += row[i] * self.e[i];
            }
            self.gx[j] = s;
            let row = &m.w_hh[j * hs..(j + 1) * hs];
            let mut s = m.b_hh[j];
            for i in 0..hs {
                s += row[i] * self.h[i];
            }
            self.gh[j] = s;
        }
        for j in 0..hs {
            let r = sigmoid(self.gx[j] + self.gh[j]);
            let z = sigmoid(self.gx[hs + j] + self.gh[hs + j]);
            let nn = (self.gx[2 * hs + j] + r * self.gh[2 * hs + j]).tanh();
            self.h[j] = (1.0 - z) * nn + z * self.h[j];
        }
        let out = |o: usize, h: &[f32]| -> f32 {
            let row = &m.w_out[o * hs..(o + 1) * hs];
            let mut s = m.b_out[o];
            for i in 0..hs {
                s += row[i] * h[i];
            }
            s
        };
        // masks: softmax over the 3 parts of each band
        for b in 0..nb {
            let l = [out(b * 3, &self.h), out(b * 3 + 1, &self.h), out(b * 3 + 2, &self.h)];
            let mx = l[0].max(l[1]).max(l[2]);
            let ex = [(l[0] - mx).exp(), (l[1] - mx).exp(), (l[2] - mx).exp()];
            let sum = ex[0] + ex[1] + ex[2];
            for p in 0..3 {
                self.masks[b * 3 + p] = ex[p] / sum;
            }
        }
        // phase-aware filter coefficients
        let base = nb * 3;
        for i in 0..self.coef.len() {
            self.coef[i] = out(base + i, &self.h);
        }
    }

    /// Mask of `part` at bin `k`: interpolated between band centres; above the network's top
    /// frequency, the average of its top three bands (the voice's top end and hiss carry on).
    pub fn bin_mask(&self, k: usize, part: usize) -> f32 {
        let nb = self.m.bands;
        let (a, b, w) = self.interp[k];
        if a < 0 {
            let mut s = 0.0;
            for bb in nb - 3..nb {
                s += self.masks[bb * 3 + part];
            }
            s / 3.0
        } else {
            let (a, b) = (a as usize, b as usize);
            self.masks[a * 3 + part] * (1.0 - w) + self.masks[b * 3 + part] * w
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use realfft::RealFftPlanner;

    /// The engine's framing: (n - hop) zeros, then a frame every hop samples; spectrum / n.
    fn spectra(x: &[f32], sr: f32) -> (usize, Vec<Vec<Complex32>>) {
        let n = if sr > 100_000.0 { 2048 } else if sr > 50_000.0 { 1024 } else { 512 };
        let hop = n / 2;
        let w: Vec<f32> = (0..n)
            .map(|i| (0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos()).sqrt())
            .collect();
        let mut xp = vec![0.0f32; n - hop];
        xp.extend_from_slice(x);
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(n);
        let mut out = Vec::new();
        let mut t = 0;
        while t * hop + n <= xp.len() {
            let mut buf: Vec<f32> = (0..n).map(|i| xp[t * hop + i] * w[i]).collect();
            let mut spec = fft.make_output_vec();
            fft.process(&mut buf, &mut spec).unwrap();
            out.push(spec.iter().map(|c| c / n as f32).collect());
            t += 1;
        }
        (n, out)
    }

    #[test]
    fn matches_python_reference() {
        let m = builtin_model().expect("model parses");
        let ncoef = 2 * m.df_order * m.df_bins;
        for sr in [48_000u32, 44_100] {
            let path = format!("{}/testdata/testvec_{sr}.bin", env!("CARGO_MANIFEST_DIR"));
            let b = std::fs::read(&path).expect("test vector");
            let u = |i: usize| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()) as usize;
            let (srr, ns, frames) = (u(0), u(1), u(2));
            assert_eq!(srr as u32, sr);
            let fl = |o: usize, c: usize| -> Vec<f32> {
                b[o..o + 4 * c].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
            };
            let mut o = 12;
            let x = fl(o, ns);
            o += 4 * ns;
            let feats = fl(o, frames * m.nfeat);
            o += 4 * frames * m.nfeat;
            let masks = fl(o, frames * m.bands * 3);
            o += 4 * frames * m.bands * 3;
            let coefs = fl(o, frames * ncoef);
            let (n, sp) = spectra(&x, sr as f32);
            assert_eq!(sp.len(), frames, "frame count");
            let mut r = NetRunner::new(m, sr as f32, n);
            let (mut fe, mut me, mut ce) = (0.0f32, 0.0f32, 0.0f32);
            for t in 0..frames {
                let pw: Vec<f32> = sp[t].iter().map(|c| c.norm_sqr()).collect();
                r.step(&pw, &sp[t]);
                for i in 0..m.nfeat {
                    fe = fe.max((r.features()[i] - feats[t * m.nfeat + i]).abs());
                }
                for i in 0..m.bands * 3 {
                    me = me.max((r.masks[i] - masks[t * m.bands * 3 + i]).abs());
                }
                for i in 0..ncoef {
                    ce = ce.max((r.coef[i] - coefs[t * ncoef + i]).abs());
                }
            }
            eprintln!("sr {sr}: max feature diff {fe:.2e}, mask diff {me:.2e}, filter diff {ce:.2e}");
            assert!(fe < 2e-3, "features differ by {fe}");
            assert!(me < 2e-3, "masks differ by {me}");
            assert!(ce < 2e-3, "filters differ by {ce}");
        }
    }
}
