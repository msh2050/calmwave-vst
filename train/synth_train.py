"""Background sounds for training the network: sirens, fans and appliances, music, alarms, wind.

Everything is generated (nothing is downloaded), with wide random parameters so the network
learns the *kind* of sound (a tone that sweeps, a machine hum with harmonics, notes with a
beat) rather than one recipe. The benchmark in `bench/synth.py` is written separately, with
different constructions, to check that what the network learned carries over.

Each generator takes (rng, n, sr) and returns n samples with unit RMS.
"""
from functools import lru_cache

import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve

TAU = 2 * np.pi


def unit(x):
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12)


@lru_cache(maxsize=512)
def _sos(kind, lo, hi, sr, order):
    if kind == "band":
        return butter(order, [lo, hi], "band", fs=sr, output="sos")
    return butter(order, lo, kind, fs=sr, output="sos")


def lowpass(x, fc, sr, order=3):
    return sosfilt(_sos("low", round(float(fc), 1), 0, sr, order), x)


def highpass(x, fc, sr, order=3):
    return sosfilt(_sos("high", round(float(fc), 1), 0, sr, order), x)


def bandpass(x, lo, hi, sr, order=2):
    hi = min(hi, 0.45 * sr)
    return sosfilt(_sos("band", round(float(lo), 1), round(float(hi), 1), sr, order), x)


def coloured(rng, n, sr, slope_db_oct=None):
    w = rng.standard_normal(n)
    W = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1 / sr)
    f[0] = f[1]
    slope = rng.uniform(-9, 0) if slope_db_oct is None else slope_db_oct
    return unit(np.fft.irfft(W * (f / 1000.0) ** (slope / 6.02), n))


def wander(rng, n, sr, depth, rate_hz):
    """Slow random drift around 1.0 (a machine's speed, a car's pitch): random values every
    1 / rate_hz seconds, joined by straight lines."""
    spacing = max(int(sr / max(rate_hz, 0.02)), 64)
    k = n // spacing + 3
    vals = rng.uniform(-1, 1, k)
    return 1.0 + depth * np.interp(np.arange(n), np.arange(k) * spacing, vals)


def reverb(x, rng, sr, rt, wet):
    m = int(sr * rt * 1.2)
    t = np.arange(m) / sr
    ir = rng.standard_normal(m) * np.exp(-6.9 * t / rt)
    ir[0] = 0
    y = fftconvolve(x, ir)[: len(x)]
    return (1 - wet) * x + wet * y * (np.sqrt(np.mean(x ** 2)) / (np.sqrt(np.mean(y ** 2)) + 1e-12))


def distance(x, rng, sr):
    """Far away: duller and quieter changes, as heard through air and buildings."""
    return lowpass(x, rng.uniform(1800, 6000), sr, 2)


def pass_by(rng, n):
    """Amplitude and pitch change of something driving past (or just a slow swell)."""
    t = np.linspace(-1, 1, n)
    k = rng.uniform(0.05, 1.0)
    amp = 1.0 / np.sqrt(k + (rng.uniform(0.8, 2.5) * (t - rng.uniform(-0.5, 0.5))) ** 2)
    pitch = 1.0 - rng.uniform(0, 0.06) * np.tanh(2.5 * t)
    return amp / amp.max(), pitch


def waveform(phase, rng):
    """One cycle shape per sound: a sine with some harmonics, a clipped sine, a triangle or a pulse."""
    shape = rng.choice(["harm", "clip", "tri", "pulse"])
    if shape == "harm":
        k = int(rng.integers(1, 7))
        decay = rng.uniform(0.6, 2.0)
        return sum(np.sin((h + 1) * phase + rng.uniform(0, TAU)) / (h + 1) ** decay for h in range(k))
    if shape == "clip":
        return np.tanh(rng.uniform(1.5, 6.0) * np.sin(phase))
    if shape == "tri":
        return 2 / np.pi * np.arcsin(np.sin(phase))
    duty = rng.uniform(0.2, 0.5)
    return np.sign(np.sin(phase) - np.cos(np.pi * duty) + 1e-9) * 0.7 + 0.3 * np.sin(phase)


# ------------------------------------------------------------------ sirens

def _contour(rng, n, sr):
    """Frequency over time (Hz) of one siren."""
    t = np.arange(n) / sr
    kind = rng.choice(["wail", "yelp", "hilo", "phaser", "saw"], p=[0.3, 0.2, 0.25, 0.1, 0.15])
    lo = rng.uniform(380, 900)
    hi = lo * rng.uniform(1.6, 2.8)
    if kind == "wail":
        period = rng.uniform(3.0, 12.0)
        s = 0.5 - 0.5 * np.cos(TAU * t / period + rng.uniform(0, TAU))
        s = s ** rng.uniform(0.7, 1.4)
        return lo * (hi / lo) ** s if rng.random() < 0.5 else lo + (hi - lo) * s
    if kind == "yelp":
        period = rng.uniform(0.15, 0.5)
        ph = (t / period + rng.uniform(0, 1)) % 1.0
        s = 1 - np.abs(2 * ph - 1) if rng.random() < 0.5 else ph
        return lo + (hi - lo) * s
    if kind == "hilo":
        f1 = rng.uniform(380, 800)
        f2 = f1 * rng.uniform(1.2, 1.7)
        period = rng.uniform(0.35, 1.1)
        sq = np.sign(np.sin(TAU * t / period + rng.uniform(0, TAU)))
        s = lowpass(sq, rng.uniform(8, 40), sr, 2)
        return f1 + (f2 - f1) * (0.5 + 0.5 * np.clip(1.4 * s, -1, 1))
    if kind == "phaser":  # a wail that switches to a yelp and back
        slow = 0.5 - 0.5 * np.cos(TAU * t / rng.uniform(4, 9))
        ph = (t / rng.uniform(0.2, 0.4)) % 1.0
        fast = 1 - np.abs(2 * ph - 1)
        gate = lowpass((np.sin(TAU * t / rng.uniform(6, 14)) > 0).astype(float), 3.0, sr, 2)
        return lo + (hi - lo) * (slow * (1 - gate) + fast * gate)
    period = rng.uniform(0.6, 3.0)  # rising sawtooth sweep
    return lo + (hi - lo) * ((t / period + rng.uniform(0, 1)) % 1.0)


def siren(rng, n, sr):
    x = np.zeros(n)
    for _ in range(1 if rng.random() < 0.8 else 2):  # sometimes two vehicles
        f = _contour(rng, n, sr)
        f = f * (1 + rng.uniform(0, 0.012) * np.sin(TAU * rng.uniform(4, 7) * np.arange(n) / sr))
        amp, pitch = pass_by(rng, n) if rng.random() < 0.7 else (wander(rng, n, sr, 0.25, 0.3), np.ones(n))
        phase = TAU * np.cumsum(np.minimum(f * pitch, 0.45 * sr)) / sr
        s = waveform(phase, rng) * amp
        s = bandpass(s, rng.uniform(250, 600), rng.uniform(3500, 8000), sr)
        x += unit(s) * rng.uniform(0.5, 1.0)
    if rng.random() < 0.5:
        x = distance(x, rng, sr)
    return unit(reverb(x, rng, sr, rng.uniform(0.2, 1.4), rng.uniform(0.05, 0.6)))


# ------------------------------------------------------------------ fans and other machines

def machine(rng, n, sr):
    """Fans, vacuum cleaners, air conditioners, engines, compressors, servers: a tone with
    harmonics that rides on broadband noise, with a slowly changing speed."""
    f0 = float(np.exp(rng.uniform(np.log(30), np.log(420))))
    harmonics = int(rng.integers(3, 25))
    law = rng.uniform(0.4, 2.0)
    speed = wander(rng, n, sr, rng.uniform(0.002, 0.06), rng.uniform(0.1, 1.0))
    if rng.random() < 0.3:  # speed change during the clip
        t = np.arange(n) / sr
        t0 = rng.uniform(0.2, 0.7) * n / sr
        speed = speed * (1 + rng.uniform(-0.2, 0.2) * np.clip((t - t0) / rng.uniform(0.3, 2.0), 0, 1))
    phase = TAU * np.cumsum(f0 * speed) / sr
    tones = np.zeros(n)
    for h in range(1, harmonics + 1):
        if h * f0 > 0.45 * sr or rng.random() < 0.15:
            continue
        tones += rng.uniform(0.3, 1.0) / h ** law * np.sin(h * phase * (1 + rng.uniform(0, 0.002)) + rng.uniform(0, TAU))
    air = coloured(rng, n, sr)
    air = lowpass(air, rng.uniform(1500, 9000), sr, 2)
    if rng.random() < 0.3:
        air = highpass(air, rng.uniform(100, 600), sr, 2)
    mixed = unit(tones) * rng.uniform(0.3, 1.5) + unit(air) * rng.uniform(0.2, 1.5)
    depth = rng.uniform(0, 0.4)
    t = np.arange(n) / sr
    mixed = mixed * (1 + depth * np.sin(TAU * rng.uniform(0.05, 2.0) * t + rng.uniform(0, TAU)))
    if rng.random() < 0.3:
        mixed = reverb(mixed, rng, sr, rng.uniform(0.15, 0.7), rng.uniform(0.05, 0.4))
    return unit(mixed)


# ------------------------------------------------------------------ alarms, horns, beeps

def alarm(rng, n, sr):
    out = np.zeros(n)
    kind = rng.choice(["beeper", "horn", "ring", "smoke"])
    t = np.arange(n) / sr
    if kind == "beeper":
        f = rng.uniform(900, 2800)
        on, off = rng.uniform(0.15, 0.6), rng.uniform(0.15, 0.6)
        gate = ((t + rng.uniform(0, on + off)) % (on + off)) < on
        out = waveform(TAU * f * t, rng) * lowpass(gate.astype(float), 150, sr, 2)
    elif kind == "horn":
        f = rng.uniform(300, 520)
        pos = rng.uniform(0, 0.6) * n / sr
        while pos < n / sr:
            dur = rng.uniform(0.2, 1.8)
            seg = (t >= pos) & (t < pos + dur)
            out += seg * (np.sin(TAU * f * t) + 0.8 * np.sin(TAU * f * 1.26 * t) + 0.3 * np.sin(TAU * f * 2 * t))
            pos += dur + rng.uniform(0.3, 2.5)
        out = lowpass(out, 3500, sr, 2)
    elif kind == "ring":
        f1, f2 = rng.uniform(380, 480), rng.uniform(1000, 2200)
        burst = rng.uniform(0.8, 2.0)
        gate = ((t % (burst + rng.uniform(1.5, 3.5))) < burst)
        out = (np.sin(TAU * f1 * t) + np.sin(TAU * f2 * t)) * (np.sin(TAU * rng.uniform(15, 30) * t) > 0) * gate
    else:
        f = rng.uniform(2800, 3600)
        gate = (t % rng.uniform(0.9, 1.6)) < rng.uniform(0.25, 0.5)
        out = np.sin(TAU * f * t) * gate
    return unit(reverb(out, rng, sr, rng.uniform(0.1, 0.8), rng.uniform(0.0, 0.4)))


# ------------------------------------------------------------------ wind and rain

def weather(rng, n, sr):
    if rng.random() < 0.5:  # wind: low rumble in gusts
        gust = np.clip(wander(rng, n, sr, 1.0, rng.uniform(0.1, 0.6)), 0.05, None)
        x = lowpass(coloured(rng, n, sr, rng.uniform(-12, -6)), rng.uniform(300, 2500), sr, 2) * gust
    else:  # rain: dense small clicks on a hiss
        drops = (rng.random(n) < rng.uniform(0.002, 0.03)).astype(float) * rng.exponential(1.0, n)
        x = highpass(drops, rng.uniform(1000, 3500), sr, 2) + 0.15 * highpass(rng.standard_normal(n), 2000, sr, 2)
    return unit(x)


# ------------------------------------------------------------------ music

def _hz(midi):
    return 440.0 * 2 ** ((np.asarray(midi) - 69) / 12.0)


def _adsr(m, sr, a, d, s, r):
    na, nd, nr = min(int(a * sr), m), int(d * sr), min(int(r * sr), m)
    e = np.full(m, s, dtype=float)
    if na:
        e[:na] = np.linspace(0, 1, na, endpoint=False)
    nd = min(nd, m - na)
    if nd:
        e[na:na + nd] = np.linspace(1, s, nd)
    if nr:
        e[m - nr:] *= np.linspace(1, 0, nr)
    return e


def _voice(rng, timbre, f, dur, sr):
    """One note. `timbre` picks how the harmonics are built."""
    m = max(int(dur * sr), 8)
    t = np.arange(m) / sr
    ph = TAU * f * t
    if timbre == "fm":      # electric piano / bell
        ratio = rng.choice([1, 2, 3.5, 7, 14])
        idx = rng.uniform(0.5, 4.0) * np.exp(-t * rng.uniform(1, 6))
        x = np.sin(ph + idx * np.sin(ratio * ph)) * np.exp(-t * rng.uniform(0.5, 3.0))
    elif timbre == "string":  # plucked
        k = int(min(14, 0.4 * sr / f))
        x = sum(np.sin(h * ph * (1 + 4e-4 * h * h) + rng.uniform(0, 1)) / h ** rng.uniform(0.6, 1.2) * np.exp(-t * (1.5 + 0.7 * h))
                for h in range(1, max(k, 1) + 1))
    elif timbre == "pad":     # slow saw-ish with detune
        x = sum(np.sin(h * ph * d_) / h for d_ in (0.997, 1.003) for h in range(1, int(min(12, 0.4 * sr / f)) + 1))
        x = x * _adsr(m, sr, rng.uniform(0.05, 0.4), 0.2, 0.8, rng.uniform(0.1, 0.5))
    elif timbre == "bass":
        x = (np.sin(ph) + rng.uniform(0.2, 0.8) * np.sin(2 * ph) + 0.2 * np.sin(3 * ph)) * _adsr(m, sr, 0.005, 0.1, 0.8, 0.05)
    elif timbre == "lead":    # square or saw with vibrato
        vib = 1 + rng.uniform(0.002, 0.012) * np.sin(TAU * rng.uniform(4.5, 6.5) * t) * np.minimum(1, t / 0.25)
        ph = TAU * np.cumsum(f * vib) / sr
        x = waveform(ph, rng) * _adsr(m, sr, 0.01, 0.1, 0.8, 0.08)
    else:                     # organ
        x = sum(np.sin(h * ph) * rng.uniform(0.2, 1.0) for h in (1, 2, 3, 4, 6, 8) if h * f < 0.45 * sr)
        x = x * _adsr(m, sr, 0.01, 0.05, 0.9, 0.08)
    return x


def _put(buf, x, t, sr):
    i = int(t * sr)
    if 0 <= i < len(buf):
        j = min(len(buf), i + len(x))
        buf[i:j] += x[: j - i]


def _drum_kit(rng, n, sr, bpm, level, style):
    beat = 60.0 / bpm
    out = np.zeros(n)
    k = np.arange(int(0.25 * sr)) / sr
    kick = np.sin(TAU * np.cumsum(rng.uniform(40, 60) + rng.uniform(60, 120) * np.exp(-k * rng.uniform(20, 40))) / sr) * np.exp(-k * rng.uniform(8, 18))
    snare = (bandpass(rng.standard_normal(len(k)), 1000, 8000, sr) * 0.7 + 0.5 * np.sin(TAU * rng.uniform(160, 240) * k)) * np.exp(-k * rng.uniform(14, 30))
    h = np.arange(int(0.06 * sr)) / sr
    hat = highpass(rng.standard_normal(len(h)), 6500, sr) * np.exp(-h * rng.uniform(60, 120)) * 0.4
    steps = int(n / sr / (beat / 2)) + 2
    pattern_k = rng.random(16) < 0.35
    pattern_k[0] = pattern_k[8] = True
    for s_ in range(steps):
        pos = s_ * beat / 2
        step = s_ % 8
        if style == "four":
            if step % 2 == 0:
                _put(out, kick, pos, sr)
        elif pattern_k[s_ % 16]:
            _put(out, kick, pos, sr)
        if step in (2, 6):
            _put(out, snare, pos, sr)
        if style != "none":
            _put(out, hat * (1.0 if step % 2 == 0 else 0.6), pos, sr)
    return out * level


def music(rng, n, sr):
    """A short piece: chords, bass, a melody and drums in varying mixes and styles; sometimes a
    voice-like singing line; sometimes played through a small speaker or radio."""
    dur = n / sr
    bpm = rng.uniform(60, 170)
    beat = 60.0 / bpm
    bar = 4 * beat
    root = int(rng.integers(36, 60))
    scale = [0, 2, 4, 5, 7, 9, 11] if rng.random() < 0.55 else [0, 2, 3, 5, 7, 8, 10]
    prog = [int(d) for d in rng.choice(7, size=4)]
    style = rng.choice(["band", "piano", "ambient", "edm", "acoustic", "sung"], p=[0.25, 0.2, 0.1, 0.15, 0.15, 0.15])
    buf = np.zeros(n)
    chord_timbre = {"band": "pad", "piano": "fm", "ambient": "pad", "edm": "lead", "acoustic": "string", "sung": "pad"}[style]
    nbars = int(dur / bar) + 2
    for b in range(nbars):
        deg = prog[b % 4]
        tones = [scale[(deg + k) % 7] + 12 * ((deg + k) // 7) for k in (0, 2, 4)]
        for k, m_ in enumerate(tones):
            if chord_timbre in ("fm", "string"):  # arpeggiate
                for s_ in range(8):
                    if rng.random() < 0.85:
                        _put(buf, _voice(rng, chord_timbre, _hz(root + 12 + tones[(s_ + k) % 3]), beat * rng.uniform(0.8, 2.0), sr) * 0.3, b * bar + s_ * beat / 2, sr)
                break
            _put(buf, _voice(rng, chord_timbre, _hz(root + 12 + m_), bar, sr) * 0.3, b * bar, sr)
        if style in ("band", "edm", "sung", "acoustic"):
            for s_ in range(8):
                if rng.random() < 0.8:
                    _put(buf, _voice(rng, "bass", _hz(root + tones[0] - 12 * (1 if root > 45 else 0)), beat / 2 * 0.9, sr) * 0.8, b * bar + s_ * beat / 2, sr)
    if style in ("band", "edm", "acoustic"):  # melody
        t = 0.0
        notes = [root + 12 + s + 12 * o for o in (0, 1) for s in scale]
        while t < dur:
            L = float(rng.choice([0.5, 1.0, 1.0, 1.5, 2.0])) * beat
            if rng.random() < 0.8:
                _put(buf, _voice(rng, "lead" if style != "acoustic" else "string", _hz(int(rng.choice(notes)) + 12), L * 0.95, sr) * 0.4, t, sr)
            t += L
    if style == "sung":  # vowel-like singing line with vibrato
        vowels = [[(730, 90), (1090, 110), (2440, 170)], [(300, 60), (870, 90), (2240, 150)],
                  [(530, 60), (1840, 100), (2480, 150)], [(570, 70), (840, 80), (2410, 170)],
                  [(660, 90), (1720, 100), (2410, 150)]]
        notes = [root + 12 + s + 12 * o for o in (0, 1) for s in scale]
        voice = np.zeros(n)
        t = rng.uniform(0, 0.5)
        while t < dur:
            L = float(rng.uniform(0.3, 1.6))
            if rng.random() < 0.15:
                t += L * 0.5
                continue
            f0 = float(_hz(int(rng.choice(notes))))
            m = int(L * sr)
            tt = np.arange(m) / sr
            vib = 1 + rng.uniform(0.005, 0.02) * np.sin(TAU * rng.uniform(4.8, 6.4) * tt) * np.minimum(1, tt / 0.3)
            ph = TAU * np.cumsum(np.minimum(f0 * vib, 0.4 * sr)) / sr
            src = sum(np.sin(h * ph) / h for h in range(1, int(min(40, 0.4 * sr / f0)) + 1))
            seg = np.zeros(m)
            for fc, bw in vowels[int(rng.integers(len(vowels)))]:
                seg += bandpass(src, max(60, fc - bw), fc + bw, sr) * (1.0 if fc < 1500 else 0.5)
            seg = seg * _adsr(m, sr, 0.04, 0.1, 0.8, 0.1)
            _put(voice, seg / (np.sqrt(np.mean(seg ** 2)) + 1e-9) * 0.6, t, sr)
            t += L
        buf = buf + voice
    if style in ("band", "edm", "sung", "acoustic"):
        buf = buf + _drum_kit(rng, n, sr, bpm, rng.uniform(0.3, 1.0), "four" if style == "edm" else "rock")
    buf = unit(buf)
    if rng.random() < 0.25:  # small speaker, radio or phone: narrow band, a little distortion
        buf = bandpass(buf, rng.uniform(150, 400), rng.uniform(3000, 6500), sr)
        buf = unit(np.tanh(rng.uniform(1.0, 3.0) * unit(buf)))
    return unit(reverb(buf, rng, sr, rng.uniform(0.2, 1.2), rng.uniform(0.05, 0.4)))


# kind, weight: the new kinds come up often because they are what the network must learn
KINDS = [("siren", 3.0, siren), ("music", 4.0, music), ("machine", 3.5, machine),
         ("alarm", 1.2, alarm), ("weather", 1.0, weather)]

# real recordings (ESC-50, see esc50.py), when they are available: [(category, 44.1 kHz samples)]
_ESC = []
_ESC_AT = {}
ESC_WEIGHT = 6.0


def use_esc(clips, weight=ESC_WEIGHT):
    """Let real recordings be picked as backgrounds too."""
    global _ESC, KINDS
    _ESC = list(clips)
    _ESC_AT.clear()
    KINDS = [k for k in KINDS if k[0] != "esc"]
    if _ESC:
        KINDS.append(("esc", weight, esc))


def esc(rng, n, sr):
    """A real environmental recording, looped if short, at a random place, sometimes in a room."""
    from esc50 import EMPHASIS, at_rate, tile
    w = np.array([EMPHASIS.get(c, 1.0) for c, _ in _ESC])
    i = int(rng.choice(len(_ESC), p=w / w.sum()))
    if (i, sr) not in _ESC_AT:
        _ESC_AT[(i, sr)] = at_rate(_ESC[i][1], sr)
    x = tile(_ESC_AT[(i, sr)], n, rng, sr=sr)
    x = unit(x + 1e-9 * rng.standard_normal(n))
    if rng.random() < 0.2:
        x = reverb(x, rng, sr, rng.uniform(0.15, 0.8), rng.uniform(0.05, 0.4))
    return unit(x)


def pick(rng):
    w = np.array([k[1] for k in KINDS])
    return KINDS[int(rng.choice(len(KINDS), p=w / w.sum()))]
