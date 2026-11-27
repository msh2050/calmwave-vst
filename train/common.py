"""Shared definitions for the Calmwave 3-way network (voice / echo / background).

Everything here must match app/dsp/src/net.rs exactly; the exported model file carries the
band edges, the floor-tracker settings, the deep-filter size and the feature normalisation, so
Rust never hard-codes them.
"""
import numpy as np

# Bands (Hz) the network sees and predicts. Voice-band only (0-8 kHz): the training speech
# (LibriSpeech) is 16 kHz audio, so nothing is learned above 8 kHz; the engine extends the
# top bands' masks upward instead.
# Version 3 bands: 100 Hz wide up to 4 kHz (about one frequency bin each at 44.1 / 48 kHz, so the
# network sees and answers almost bin by bin where voice and tonal noise such as sirens, fan
# whine and music notes overlap), then 200-300 Hz wide up to 8 kHz. Never narrower than 100 Hz,
# so every band holds at least one bin at any sample rate (bins are at most 93.75 Hz apart).
EDGES = (list(range(0, 4000, 100)) + [4000, 4200, 4400, 4600, 4800, 5000]
         + [5300, 5600, 5900, 6200, 6500, 6800, 7100, 7400, 7700, 8000])
NB = len(EDGES) - 1          # 55 bands
PARTS = 3                    # 0 voice, 1 echo, 2 background

# Phase-aware part ("deep filtering"): for the lowest DF_BINS bins the network also gives a
# complex filter over the current and DF_ORDER-1 previous frames that rebuilds the voice
# (magnitude AND phase): V = v_mask * X(t) + sum_l c_l * X(t - l).
DF_BINS = 32                 # bins 0..31: up to ~3 kHz at 44.1/48 kHz
DF_ORDER = 4

NFEAT = 2 * NB + 2 * DF_BINS  # band level, level above floor, inter-frame phase advance (cos, sin)
NOUT_MASK = NB * PARTS
NOUT_DF = 2 * DF_ORDER * DF_BINS

# Running floor tracker (in log10 power units): falls instantly, rises slowly,
# or quickly when far below the signal.
FLOOR_RISE_SLOW_DB_S = 3.0
FLOOR_RISE_FAST_DB_S = 30.0
FLOOR_GAP_DB = 15.0
LOG_EPS = 1e-12
PHASE_EPS = 1e-14


def stft_size(sr):
    """Same rule as Processor::new: ~10.7 ms window, 50 % overlap."""
    if sr > 100_000:
        n = 2048
    elif sr > 50_000:
        n = 1024
    else:
        n = 512
    return n, n // 2


def window(n):
    i = np.arange(n)
    return np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * i / n))


def spectra(x, sr):
    """Complex spectrum per frame, divided by n, framed exactly as the engine frames it:
    (n - hop) zeros first, then one frame every hop samples. |S|^2 is the engine's power."""
    n, hop = stft_size(sr)
    xp = np.concatenate([np.zeros(n - hop), np.asarray(x, dtype=np.float64)])
    count = (len(xp) - n) // hop + 1
    idx = np.arange(n)[None, :] + hop * np.arange(count)[:, None]
    fr = xp[idx] * window(n)[None, :]
    return np.fft.rfft(fr, axis=1) / n


def power_frames(x, sr):
    S = spectra(x, sr)
    return S.real ** 2 + S.imag ** 2


def band_index(sr, n):
    """For each bin, its band (or -1 when at/above 8 kHz)."""
    bins = n // 2 + 1
    out = np.full(bins, -1, dtype=np.int64)
    for k in range(bins):
        f = k * sr / n
        for b in range(NB):
            if EDGES[b] <= f < EDGES[b + 1]:
                out[k] = b
                break
    return out


def band_powers(P, sr):
    n, _ = stft_size(sr)
    bi = band_index(sr, n)
    out = np.zeros((P.shape[0], NB))
    for b in range(NB):
        sel = bi == b
        out[:, b] = P[:, sel].mean(axis=1)
    return out


def interp_matrix(sr, nbins=DF_BINS):
    """(nbins, NB) matrix: a bin's mask from the band masks, as NetRunner::bin_mask does."""
    n, _ = stft_size(sr)
    centres = [0.5 * (EDGES[b] + EDGES[b + 1]) for b in range(NB)]
    M = np.zeros((nbins, NB))
    for k in range(nbins):
        f = k * sr / n
        if f <= centres[0]:
            M[k, 0] = 1.0
        elif f >= centres[-1]:
            M[k, NB - 1] = 1.0
        else:
            b = 0
            while centres[b + 1] < f:
                b += 1
            w = (f - centres[b]) / (centres[b + 1] - centres[b])
            M[k, b] = 1 - w
            M[k, b + 1] = w
    return M


def features(S, sr):
    """S: (T, bins) complex spectra of the (mono) mix -> (T, NFEAT) raw features."""
    _, hop = stft_size(sr)
    fps = sr / hop
    slow = FLOOR_RISE_SLOW_DB_S / 10.0 / fps
    fast = FLOOR_RISE_FAST_DB_S / 10.0 / fps
    gap = FLOOR_GAP_DB / 10.0
    Pb = band_powers(S.real ** 2 + S.imag ** 2, sr)
    lp = np.log10(Pb + LOG_EPS)
    T = lp.shape[0]
    feat = np.zeros((T, NFEAT))
    fl = lp[0].copy()
    low = S[:, :DF_BINS]
    prev = np.zeros(DF_BINS, dtype=complex)
    for t in range(T):
        cur = lp[t]
        rise = np.where(cur - fl > gap, fast, slow)
        fl = np.minimum(cur, fl + rise)
        feat[t, :NB] = cur
        feat[t, NB:2 * NB] = cur - fl
        z = low[t] * np.conj(prev)
        mag = np.abs(z) + PHASE_EPS
        feat[t, 2 * NB:2 * NB + DF_BINS] = z.real / mag
        feat[t, 2 * NB + DF_BINS:] = z.imag / mag
        prev = low[t]
    return feat
