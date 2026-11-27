"""Reading the ESC-50 collection of real environmental sounds (sirens, vacuum cleaners, engines,
car horns, machines, weather, ...) for training and for the real-sound part of the benchmark.

ESC-50 is 2,000 five-second recordings in 5 folds. Folds 1-3 are used for training, fold 4 for
checking progress while training and fold 5 only for the benchmark, so the benchmark never
contains a clip the network has seen. Clips that are
shorter than 5 s are padded with digital silence in the collection; that padding is trimmed.
Human sounds (crying baby, coughing, laughing, ...) are left out: they are voices, not background.

Get it from https://github.com/karoldvl/ESC-50 (Creative Commons BY-NC: personal and
non-commercial use) and unpack it anywhere below train/data/esc50.
"""
import csv
import glob
import os

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BASE = os.path.join(HERE, "data", "esc50")

HUMAN = {"crying_baby", "sneezing", "breathing", "coughing", "laughing", "snoring", "clapping"}
# classes that matter most for a voice cleaner come up more often in training
EMPHASIS = {"siren": 4.0, "car_horn": 3.0, "vacuum_cleaner": 3.0, "engine": 3.0, "washing_machine": 3.0,
            "helicopter": 2.0, "airplane": 2.0, "train": 2.0, "clock_alarm": 2.0, "chainsaw": 2.0, "hand_saw": 2.0}


def find_root(base=DEFAULT_BASE):
    """The folder that holds meta/esc50.csv and audio/, or None if the collection is not there."""
    hits = glob.glob(os.path.join(base, "**", "meta", "esc50.csv"), recursive=True)
    return os.path.dirname(os.path.dirname(hits[0])) if hits else None


def trim_padding(x, floor=1e-5):
    nz = np.flatnonzero(np.abs(x) > floor)
    return x[: nz[-1] + 1] if len(nz) else x[:0]


def load(base=DEFAULT_BASE, folds=(1, 2, 3, 4), min_seconds=0.5):
    """[(category, samples at 44.1 kHz), ...] for the wanted folds."""
    root = find_root(base)
    if root is None:
        return []
    clips = []
    with open(os.path.join(root, "meta", "esc50.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["fold"]) not in folds or row["category"] in HUMAN:
                continue
            x, sr = sf.read(os.path.join(root, "audio", row["filename"]), dtype="float32")
            if x.ndim > 1:
                x = x.mean(1)
            x = trim_padding(x)
            if sr == 44100 and len(x) >= min_seconds * sr:
                clips.append((row["category"], x))
    return clips


def at_rate(x, sr):
    """The 44.1 kHz clip at another sample rate."""
    if sr == 44100:
        return x
    from math import gcd
    g = gcd(sr, 44100)
    return resample_poly(x, sr // g, 44100 // g)


def tile(x, n, rng, fade_s=0.05, sr=44100):
    """n samples from the clip: a random start, repeating the clip (cross-faded) if it is too short."""
    if len(x) >= n:
        s = int(rng.integers(0, len(x) - n + 1))
        return x[s:s + n].copy()
    fade = min(int(fade_s * sr), len(x) // 4)
    out = np.empty(0)
    ramp = np.linspace(0, 1, fade) if fade else np.empty(0)
    start = int(rng.integers(0, len(x)))
    x = np.concatenate([x[start:], x[:start]])  # rotate so the loop point is random
    while len(out) < n:
        if len(out) == 0 or fade == 0:
            out = np.concatenate([out, x])
        else:
            mixed = out[-fade:] * (1 - ramp) + x[:fade] * ramp
            out = np.concatenate([out[:-fade], mixed, x[fade:]])
    return out[:n]
