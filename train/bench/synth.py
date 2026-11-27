"""Interfering sounds for the benchmark: police sirens, fans and appliances, music.

These are written separately from the generators in make_data.py (different constructions and
parameter ranges), so the benchmark is not simply the training data again. They are still
synthetic: they say how the engine copes with these kinds of sound, not how it sounds on a
particular real recording.
"""
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve

SR = 48000
TAU = 2 * np.pi


def _rms(x):
    return float(np.sqrt(np.mean(x ** 2)) + 1e-12)


def unit(x):
    return x / _rms(x)


def lowpass(x, fc, sr=SR, order=4):
    return sosfilt(butter(order, fc, "low", fs=sr, output="sos"), x)


def highpass(x, fc, sr=SR, order=4):
    return sosfilt(butter(order, fc, "high", fs=sr, output="sos"), x)


def bandpass(x, lo, hi, sr=SR, order=3):
    return sosfilt(butter(order, [lo, hi], "band", fs=sr, output="sos"), x)


def pink(n, rng):
    w = rng.standard_normal(n)
    W = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1 / SR)
    f[0] = f[1]
    return unit(np.fft.irfft(W / np.sqrt(f / 100.0), n))


def drift(n, rng, amount, seconds=3.0):
    """Slow random wander around 1.0, e.g. fan speed or the pitch of a passing car."""
    w = lowpass(rng.standard_normal(n), 1.0 / seconds, order=2)
    return 1.0 + amount * w / (np.abs(w).max() + 1e-12)


def street(x, rng, rt=0.6, wet=0.35):
    """A little outdoor / room reverberation."""
    n = int(SR * rt * 1.2)
    t = np.arange(n) / SR
    ir = rng.standard_normal(n) * np.exp(-6.9 * t / rt)
    ir[0] = 0
    y = fftconvolve(x, ir)[: len(x)]
    return (1 - wet) * x + wet * y * (_rms(x) / _rms(y))


def passing(n, rng):
    """Amplitude and pitch of something driving past: louder, then quieter, and a little lower."""
    t = np.linspace(-1.0, 1.0, n)
    close = rng.uniform(0.15, 0.5)
    amp = 1.0 / np.sqrt(close + (1.4 * t) ** 2)
    pitch = 1.0 - 0.05 * np.tanh(2.5 * t)
    return amp / amp.max(), pitch


def _harmonics(phase, weights):
    return sum(w * np.sin((i + 1) * phase) for i, w in enumerate(weights) if w)


# ---------------------------------------------------------------- sirens

def siren(kind, n, rng):
    t = np.arange(n) / SR
    if kind == "wail":
        period = rng.uniform(4.5, 8.0)
        lo, hi = rng.uniform(600, 760), rng.uniform(1300, 1650)
        f = lo + (hi - lo) * (0.5 - 0.5 * np.cos(TAU * t / period + rng.uniform(0, TAU)))
        weights = [1.0, 0.45, 0.2, 0.08]
    elif kind == "yelp":
        period = rng.uniform(0.25, 0.35)
        lo, hi = rng.uniform(650, 800), rng.uniform(1400, 1700)
        ph = (t / period + rng.uniform(0, 1)) % 1.0
        f = lo + (hi - lo) * (1 - np.abs(2 * ph - 1))
        weights = [1.0, 0.5, 0.25, 0.1]
    elif kind == "hilo":
        f1 = rng.uniform(560, 720)
        f2 = f1 * rng.uniform(1.25, 1.4)
        period = rng.uniform(0.55, 0.8)
        sq = np.sign(np.sin(TAU * t / period + rng.uniform(0, TAU)))
        sm = lowpass(sq, 25, order=2)
        f = f1 + (f2 - f1) * (0.5 + 0.5 * np.clip(sm * 1.5, -1, 1))
        weights = [1.0, 0.0, 0.33, 0.0, 0.2, 0.0, 0.14]  # odd harmonics, like a square-ish electronic horn
    else:
        raise ValueError(kind)
    amp, pitch = passing(n, rng)
    phase = TAU * np.cumsum(f * pitch) / SR
    x = _harmonics(phase, weights) * (0.35 + 0.65 * amp)
    x = bandpass(x, 300, 7000)
    return unit(street(x, rng, rt=rng.uniform(0.3, 0.9), wet=rng.uniform(0.2, 0.5)))


# ---------------------------------------------------------------- fans and appliances

def fan(kind, n, rng):
    if kind == "fan":
        blades = int(rng.integers(5, 8))
        bpf = rng.uniform(900, 2200) / 60.0 * blades
        spd = drift(n, rng, 0.03)
        phase = TAU * np.cumsum(bpf * spd) / SR
        tones = sum((1.0 / h ** 1.3) * rng.uniform(0.5, 1.0) * np.sin(h * phase + rng.uniform(0, TAU))
                    for h in range(1, 11))
        air = lowpass(pink(n, rng), rng.uniform(4000, 7500))
        return unit(unit(tones) * rng.uniform(0.7, 1.4) + unit(air) * rng.uniform(0.6, 1.2))
    if kind == "oscillating_fan":
        base = fan("fan", n, rng)
        t = np.arange(n) / SR
        return unit(base * (1.0 + 0.35 * np.sin(TAU * rng.uniform(0.08, 0.2) * t + rng.uniform(0, TAU))))
    if kind == "vacuum":
        f0 = rng.uniform(170, 330)
        spd = drift(n, rng, 0.02, seconds=1.5)
        phase = TAU * np.cumsum(f0 * spd) / SR
        whine = sum((1.0 / h) * np.sin(h * phase + rng.uniform(0, TAU)) for h in range(1, 9))
        rush = bandpass(rng.standard_normal(n), 400, 6500)
        return unit(unit(whine) * 0.6 + unit(rush))
    if kind == "aircon":
        rumble = lowpass(rng.standard_normal(n), 180)
        hiss = lowpass(pink(n, rng), 7000)
        t = np.arange(n) / SR
        breath = 1.0 + 0.3 * np.sin(TAU * rng.uniform(0.1, 0.25) * t + rng.uniform(0, TAU))
        hum = sum((1.0 / h) * np.sin(TAU * 100.0 * h * t + rng.uniform(0, TAU)) for h in range(1, 5))
        return unit(unit(rumble) * 0.9 + unit(hiss) * breath * 0.8 + unit(hum) * 0.5)
    raise ValueError(kind)


# ---------------------------------------------------------------- music

def _env(n, a=0.01, d=0.15, s=0.6, r=0.2, sr=SR):
    """Attack-decay-sustain-release curve over n samples."""
    na, nd, nr = int(a * sr), int(d * sr), int(r * sr)
    e = np.ones(n)
    na = min(na, n)
    if na:
        e[:na] = np.linspace(0, 1, na, endpoint=False)
    nd = min(nd, n - na)
    if nd:
        e[na:na + nd] = np.linspace(1, s, nd)
    e[na + nd:] = s
    nr = min(nr, n)
    if nr:
        e[n - nr:] *= np.linspace(1, 0, nr)
    return e


def _note(freq, dur, kind, rng, sr=SR):
    n = int(dur * sr)
    t = np.arange(n) / sr
    ph = TAU * freq * t
    if kind == "saw":
        x = sum(np.sin(h * ph) / h for h in range(1, 14) if h * freq < 9000)
        x = x * _env(n, 0.02, 0.2, 0.7, 0.15)
    elif kind == "pluck":
        x = sum(np.sin(h * ph + rng.uniform(0, 0.3)) * np.exp(-t * (2.5 + 0.9 * h)) / h ** 0.8
                for h in range(1, 14) if h * freq < 9000)
    elif kind == "bass":
        x = (np.sin(ph) + 0.4 * np.sin(2 * ph) + 0.15 * np.sin(3 * ph)) * _env(n, 0.005, 0.1, 0.8, 0.08)
    elif kind == "square":
        x = sum(np.sin(h * ph) / h for h in range(1, 12, 2) if h * freq < 9000) * _env(n, 0.01, 0.1, 0.8, 0.1)
    else:
        raise ValueError(kind)
    return x


def _place(buf, x, start):
    i = int(start * SR)
    if i >= len(buf):
        return
    j = min(len(buf), i + len(x))
    buf[i:j] += x[: j - i]


def _drums(n, bpm, rng, level=1.0):
    beat = 60.0 / bpm
    out = np.zeros(n)
    tt = np.arange(int(0.2 * SR)) / SR
    kick = np.sin(TAU * np.cumsum(45 + 90 * np.exp(-tt * 30)) / SR) * np.exp(-tt * 14)
    snare = (bandpass(rng.standard_normal(len(tt)), 1200, 7000) * 0.7 + 0.5 * np.sin(TAU * 190 * tt)) * np.exp(-tt * 22)
    th = np.arange(int(0.05 * SR)) / SR
    hat = highpass(rng.standard_normal(len(th)), 6500) * np.exp(-th * 90) * 0.4
    dur = n / SR
    b = 0
    while b * beat < dur:
        pos = b * beat
        if b % 4 in (0, 2):
            _place(out, kick, pos)
        if b % 4 in (1, 3):
            _place(out, snare, pos)
        _place(out, hat, pos)
        _place(out, hat * 0.7, pos + beat / 2)
        b += 1
    return out * level


MAJOR = [0, 2, 4, 5, 7, 9, 11]


def _chords(root, bars, rng):
    prog = [0, 4, 5, 3] if rng.random() < 0.6 else [0, 5, 3, 4]
    out = []
    for b in range(bars):
        deg = prog[b % 4]
        tones = [MAJOR[(deg + k) % 7] + 12 * ((deg + k) // 7) for k in (0, 2, 4)]
        out.append([root + t for t in tones])
    return out


def _hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12.0)


def music(kind, n, rng):
    dur = n / SR
    bpm = rng.uniform(80, 128)
    beat = 60.0 / bpm
    bar = 4 * beat
    root = int(rng.integers(45, 58))
    bars = int(dur / bar) + 2
    chords = _chords(root, bars, rng)
    buf = np.zeros(n)
    if kind == "pop":
        for i, ch in enumerate(chords):
            for m in ch:
                _place(buf, _note(_hz(m + 12), bar, "saw", rng) * 0.28, i * bar)
            for k in range(8):  # eighth-note bass
                _place(buf, _note(_hz(ch[0] - 12), beat / 2 * 0.9, "bass", rng) * 0.9, i * bar + k * beat / 2)
        scale = [root + 12 + s + 12 * o for o in (0, 1) for s in (0, 2, 4, 7, 9)]
        t = 0.0
        while t < dur:
            L = float(rng.choice([0.5, 1.0, 1.0, 1.5])) * beat
            m = int(rng.choice(scale))
            lead = _note(_hz(m + 12), L * 0.95, "square", rng)
            vib = 1 + 0.004 * np.sin(TAU * 5.5 * np.arange(len(lead)) / SR)
            _place(buf, lead * 0.35 * vib, t)
            t += L
        buf = buf + _drums(n, bpm, rng, 0.9)
    elif kind == "piano":
        for i, ch in enumerate(chords):
            notes = ch + [ch[1] + 12, ch[2] + 12, ch[1] + 12, ch[0] + 12]
            for k, m in enumerate(notes[:8]):
                _place(buf, _note(_hz(m + 12), 1.6, "pluck", rng) * 0.5, i * bar + k * beat / 2)
        buf = lowpass(buf, 6500, order=2)
    elif kind == "sung":
        vowels = [[(730, 90), (1090, 110), (2440, 170)], [(300, 60), (870, 90), (2240, 150)],
                  [(530, 60), (1840, 100), (2480, 150)], [(570, 70), (840, 80), (2410, 170)]]
        for i, ch in enumerate(chords):
            for m in ch:
                _place(buf, _note(_hz(m), bar, "saw", rng) * 0.12, i * bar)
        scale = [root + 12 + s + 12 * o for o in (0, 1) for s in MAJOR]
        voice = np.zeros(n)
        t = 0.2
        while t < dur:
            L = float(rng.uniform(0.5, 1.4))
            if rng.random() < 0.2:
                t += L * 0.5
                continue
            f0 = _hz(int(rng.choice(scale)))
            m = int(L * SR)
            tt = np.arange(m) / SR
            vib = 1 + 0.012 * np.sin(TAU * 5.6 * tt) * np.minimum(1, tt / 0.3)
            ph = TAU * np.cumsum(f0 * vib) / SR
            src = sum(np.sin(h * ph) / h for h in range(1, 40) if h * f0 < 8000)
            seg = np.zeros(m)
            for fc, bw in vowels[int(rng.integers(len(vowels)))]:
                seg += bandpass(src, max(60, fc - bw), fc + bw, order=2) * (1.0 if fc < 1500 else 0.5)
            _place(voice, seg * _env(m, 0.05, 0.1, 0.8, 0.12) / (_rms(seg) + 1e-9) * 0.5, t)
            t += L
        buf = buf + voice + _drums(n, bpm, rng, 0.35)
    else:
        raise ValueError(kind)
    buf = street(buf, rng, rt=rng.uniform(0.3, 0.8), wet=0.2)
    return unit(buf)


SIRENS = ["wail", "yelp", "hilo"]
FANS = ["fan", "oscillating_fan", "vacuum", "aircon"]
MUSICS = ["pop", "piano", "sung"]


def make(kind, n, seed):
    rng = np.random.default_rng(seed)
    if kind in SIRENS:
        return siren(kind, n, rng)
    if kind in FANS:
        return fan(kind, n, rng)
    if kind in MUSICS:
        return music(kind, n, rng)
    raise ValueError(kind)
