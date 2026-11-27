"""Make training clips for the 3-way network from LibriSpeech dev-clean (CC BY 4.0) speech plus
generated rooms and backgrounds. Writes features, target shares and loss weights to an .npz.

usage: python -I make_data.py <librispeech_root> <out.npz> <clips> <seed> <train|val>
Speakers are split by id: the last 5 speakers (sorted) are validation only.

Backgrounds: the original seven kinds (steady noise, hum, fan, changing level, babble, rumble,
clicks) plus, from synth_train.py, sirens, music, machines (fans, vacuum cleaners, engines),
alarms and wind / rain. The voice is varied too (pitch / speed, tilt, loud and clipped speech,
telephone band) so the network does not learn one kind of speaker.
"""
import sys
import os
import glob
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, fftconvolve, butter, sosfilt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DF_BINS, power_frames, spectra, band_powers, features  # noqa: E402
import synth_train  # noqa: E402

CLIP_S = 4.0


def load_speakers(root):
    spk = {}
    for f in glob.glob(os.path.join(root, "**", "*.flac"), recursive=True):
        sid = os.path.basename(f).split("-")[0]
        spk.setdefault(sid, []).append(f)
    return spk


class SpeechPool:
    def __init__(self, files, rng):
        self.files = files
        self.rng = rng
        self.cache = {}

    def get(self, seconds, sr):
        f = self.files[self.rng.integers(len(self.files))]
        if f not in self.cache:
            x, fs = sf.read(f, dtype="float64")
            self.cache[f] = x
        x = self.cache[f]
        need = int(seconds * 16000)
        if len(x) > need:
            s = self.rng.integers(len(x) - need)
            x = x[s:s + need]
        else:
            x = np.concatenate([x, np.zeros(need - len(x))])
        y = resample_poly(x, 441, 160) if sr == 44100 else resample_poly(x, 3, 1)
        n = int(seconds * sr)
        y = y[:n] if len(y) >= n else np.concatenate([y, np.zeros(n - len(y))])
        return y / (np.sqrt(np.mean(y ** 2)) + 1e-9)


def shaped_noise(rng, n, sr, slope_db_oct, peaks=0):
    w = rng.standard_normal(n)
    W = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1 / sr)
    f[0] = f[1]
    g = (f / 1000.0) ** (slope_db_oct / 6.02)
    for _ in range(peaks):
        c = rng.uniform(100, 6000)
        bw = c * rng.uniform(0.1, 0.5)
        g *= 1 + rng.uniform(1, 6) * np.exp(-0.5 * ((f - c) / bw) ** 2)
    y = np.fft.irfft(W * g, n)
    return y / (np.sqrt(np.mean(y ** 2)) + 1e-12)


def make_rir(rng, sr):
    """Direct + early reflections + frequency-dependent late tail. Returns (early, late)."""
    rt = rng.uniform(0.15, 1.2)
    n = int(sr * min(1.5 * rt + 0.05, 1.8))
    d0 = int(sr * rng.uniform(0.0005, 0.004))
    h = np.zeros(n)
    h[d0] = 1.0
    for _ in range(rng.integers(3, 13)):
        t = d0 + int(sr * rng.uniform(0.002, 0.05))
        if t < n:
            h[t] += rng.choice([-1, 1]) * rng.uniform(0.1, 0.7) * np.exp(-6.9 * (t - d0) / sr / rt)
    tail = rng.standard_normal(n)
    T = np.fft.rfft(tail)
    f = np.fft.rfftfreq(n, 1 / sr)
    out = np.zeros(n)
    t = np.arange(n) / sr
    for lo, hi, k in [(0, 500, 1.3), (500, 2000, 1.0), (2000, 6000, 0.8), (6000, sr, 0.55)]:
        band = np.fft.irfft(T * ((f >= lo) & (f < hi)), n)
        out += band * np.exp(-6.9 * t / (rt * k))
    start = d0 + int(sr * 0.005)
    out[:start] = 0
    ramp = int(sr * 0.01)
    out[start:start + ramp] *= np.linspace(0, 1, ramp)
    drr = 10 ** (rng.uniform(-8, 10) / 10)  # direct-to-reverberant energy ratio
    out *= np.sqrt(np.sum(h ** 2) / (np.sum(out ** 2) * drr + 1e-12))
    h = h + out
    split = d0 + int(sr * 0.05)
    early = h.copy()
    early[split:] = 0
    late = h.copy()
    late[:split] = 0
    return early, late


def background(rng, n, sr, babble_pool):
    old_kinds = rng.choice(7, size=rng.integers(1, 4), replace=False)
    # each slot is one of the original kinds, or (-1) one of the new ones from synth_train.py
    kinds = [int(k) if rng.random() < 0.4 else -1 for k in old_kinds]
    y = np.zeros(n)
    t = np.arange(n) / sr
    for k in kinds:
        if k < 0:  # siren, music, machine, alarm or weather
            c = synth_train.pick(rng)[2](rng, n, sr)
        elif k == 0:  # steady coloured noise
            c = shaped_noise(rng, n, sr, rng.uniform(-12, 3), peaks=rng.integers(0, 3))
        elif k == 1:  # mains hum
            f0 = rng.choice([50.0, 60.0])
            c = sum(rng.uniform(0.1, 1) / h * np.sin(2 * np.pi * f0 * h * t + rng.uniform(0, 6.3))
                    for h in range(1, rng.integers(2, 12)))
            c = c + 0.05 * shaped_noise(rng, n, sr, -3)
        elif k == 2:  # fan / air-con
            c = shaped_noise(rng, n, sr, rng.uniform(-9, -3))
            for _ in range(rng.integers(1, 4)):
                c += rng.uniform(0.1, 0.5) * np.sin(2 * np.pi * rng.uniform(80, 600) * t)
            c *= 1 + 0.2 * np.sin(2 * np.pi * rng.uniform(0.1, 2) * t)
        elif k == 3:  # noise that changes level
            c = shaped_noise(rng, n, sr, rng.uniform(-8, 0))
            env = np.ones(n)
            pos = 0
            lvl = 1.0
            while pos < n:
                seg = int(sr * rng.uniform(0.3, 2.0))
                new = 10 ** (rng.uniform(-15, 5) / 20)
                ramp = np.linspace(lvl, new, min(seg, n - pos))
                env[pos:pos + seg] = ramp
                lvl = new
                pos += seg
            c *= env
        elif k == 4:  # babble
            c = sum(babble_pool.get(n / sr, sr) * rng.uniform(0.3, 1) for _ in range(rng.integers(3, 9)))
            e, l_ = make_rir(rng, sr)
            c = fftconvolve(c, e + l_)[:n]
        elif k == 6:  # room rumble: traffic, building noise, strong below 300 Hz
            c = shaped_noise(rng, n, sr, rng.uniform(-14, -8))
            c += rng.uniform(0.3, 1.0) * shaped_noise(rng, n, sr, -6, peaks=1)
            c *= 1 + rng.uniform(0, 0.5) * np.sin(2 * np.pi * rng.uniform(0.05, 0.5) * t)
        else:  # knocks, clicks, keyboard
            c = 0.05 * shaped_noise(rng, n, sr, -6)
            for _ in range(rng.integers(3, 25)):
                p = rng.integers(n)
                ln = int(sr * rng.uniform(0.003, 0.06))
                burst = shaped_noise(rng, ln, sr, rng.uniform(-6, 3)) * np.exp(-np.arange(ln) / (ln / 5))
                c[p:p + ln] += burst[:n - p] * rng.uniform(0.5, 4)
        c = c / (np.sqrt(np.mean(c ** 2)) + 1e-12) * 10 ** (rng.uniform(-10, 0) / 20)
        y += c
    return y


def vary_voice(rng, x, sr):
    """Make the speaker less typical: another pitch / speed, a tilted tone, sometimes loud and
    clipped (shouting), sometimes through a telephone band. Keeps the length."""
    n = len(x)
    if rng.random() < 0.5:
        ratio = rng.uniform(0.88, 1.14)
        y = resample_poly(x, 100, int(round(100 * ratio)))
        x = y[:n] if len(y) >= n else np.concatenate([y, np.zeros(n - len(y))])
    if rng.random() < 0.3:
        tilt = rng.uniform(-4, 4)  # dB per octave around 1 kHz
        X = np.fft.rfft(x)
        f = np.fft.rfftfreq(n, 1 / sr)
        f[0] = f[1]
        gain = np.clip(tilt * np.log2(f / 1000.0), -10, 10)
        x = np.fft.irfft(X * 10 ** (gain / 20), n)
    if rng.random() < 0.08:  # shouting: loud and clipped
        x = np.tanh(rng.uniform(2.0, 6.0) * x / (np.sqrt(np.mean(x ** 2)) + 1e-9))
    if rng.random() < 0.07:  # telephone
        x = sosfilt(butter(4, [300, 3400], "band", fs=sr, output="sos"), x)
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-9)


def one_clip(rng, pool, babble_pool):
    sr = int(rng.choice([44100, 48000]))
    n = int(CLIP_S * sr)
    mode = rng.random()
    speech = vary_voice(rng, pool.get(CLIP_S, sr), sr)
    if mode < 0.08:
        speech *= 0.0  # background only
    if rng.random() < 0.75:
        early, late = make_rir(rng, sr)
        voice = fftconvolve(speech, early)[:n]
        echo = fftconvolve(speech, late)[:n]
    else:
        voice, echo = speech, np.zeros(n)
    noise = background(rng, n, sr, babble_pool)
    if 0.08 <= mode < 0.15:
        noise *= 0.0  # clean (maybe reverberant) speech
    else:
        vs = np.sqrt(np.mean((voice + echo) ** 2)) + 1e-12
        snr = rng.uniform(-10, 25)
        noise *= vs / (np.sqrt(np.mean(noise ** 2)) + 1e-12) * 10 ** (-snr / 20) if vs > 1e-6 else 1.0
    if rng.random() < 0.25:  # the background gets louder or quieter during the clip
        noise = noise * 10 ** (np.linspace(rng.uniform(-8, 8), rng.uniform(-8, 8), n) / 20)
    mix = voice + echo + noise
    lvl = 10 ** (rng.uniform(-45, -12) / 20) / (np.sqrt(np.mean(mix ** 2)) + 1e-12)
    voice, echo, noise, mix = voice * lvl, echo * lvl, noise * lvl, mix * lvl
    Sm = spectra(mix, sr)
    Sv = spectra(voice, sr)
    pm = band_powers(Sm.real ** 2 + Sm.imag ** 2, sr)
    parts = np.stack([band_powers(power_frames(s, sr), sr) for s in (voice, echo, noise)], axis=-1)
    tot = parts.sum(-1, keepdims=True)
    share = np.where(tot > 1e-14, parts / np.maximum(tot, 1e-30), 1.0 / 3.0)
    w = np.where(pm > 1e-11, pm ** 0.25, 0.0)
    w = w / (w.mean() + 1e-12)
    xl = np.stack([Sm[:, :DF_BINS].real, Sm[:, :DF_BINS].imag], -1)
    vl = np.stack([Sv[:, :DF_BINS].real, Sv[:, :DF_BINS].imag], -1)
    return (features(Sm, sr).astype(np.float32), share.astype(np.float32), w.astype(np.float32),
            xl.astype(np.float32), vl.astype(np.float32), sr)


def main():
    root, out, clips, seed, split = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    rng = np.random.default_rng(seed)
    # real recordings as extra backgrounds, if ESC-50 has been unpacked: train folds 1-3, validation
    # fold 4; fold 5 is kept for the benchmark only
    import esc50
    esc_clips = esc50.load(folds=(4,) if split == "val" else (1, 2, 3))
    synth_train.use_esc(esc_clips)
    print(f"{split}: {len(esc_clips)} real background recordings", flush=True)
    spk = {}
    for r in root.split(";"):  # several LibriSpeech folders, separated by ';'
        spk.update(load_speakers(r))
    ids = sorted(spk)
    use = ids[-5:] if split == "val" else ids[:-5]
    files = [f for s in use for f in spk[s]]
    pool = SpeechPool(files, rng)
    babble = SpeechPool(files, rng)
    X, Y, W, XL, VL, SR = [], [], [], [], [], []
    for i in range(clips):
        x, y, w, xl, vl, sr = one_clip(rng, pool, babble)
        T = 688  # equal length for batching (44.1 kHz clips have 689 frames)
        X.append(x[:T]); Y.append(y[:T]); W.append(w[:T]); XL.append(xl[:T]); VL.append(vl[:T]); SR.append(sr)
        if i % 200 == 0:
            print(f"{split}: {i}/{clips}", flush=True)
    np.savez(out, X=np.stack(X), Y=np.stack(Y), W=np.stack(W), XL=np.stack(XL), VL=np.stack(VL),
             SR=np.array(SR, dtype=np.int32))
    print("saved", out, np.stack(X).shape, flush=True)


if __name__ == "__main__":
    main()
