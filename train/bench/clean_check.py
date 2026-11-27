"""Does the engine leave clean speech alone? (A cleaner that eats the voice is worse than none.)

usage:
  python clean_check.py make                       write the clean test files to ../data/bench/clean
  python clean_check.py score name=out_dir ...     compare cleaned outputs with the untouched speech

The files are three held-out LibriSpeech speakers (real people) and a text-to-speech voice, with
no background at all, run through the engine with Ambience off and Echo off, like a cleaning run.
Two numbers per system: how close the output is to the input (SI-SDR, higher is better) and how
much quieter the speech got (dB).
"""
import os
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data", "bench", "clean")
SOURCES = [("speaker0", os.path.join(HERE, "..", "data", "heldout_0.wav")),
           ("speaker1", os.path.join(HERE, "..", "data", "heldout_1.wav")),
           ("speaker2", os.path.join(HERE, "..", "data", "heldout_2.wav")),
           ("tts", os.path.join(HERE, "..", "..", "dsp", "testdata", "speech48k.wav"))]


def make():
    os.makedirs(OUT, exist_ok=True)
    for name, path in SOURCES:
        x, sr = sf.read(path, dtype="float64")
        x = x[: 12 * sr]
        x = x / (np.sqrt(np.mean(x ** 2)) + 1e-12) * 0.06
        sf.write(os.path.join(OUT, name + ".wav"), x.astype("float32"), sr, subtype="FLOAT")
    print("wrote", len(SOURCES), "clean files to", OUT)


def si_sdr(est, ref):
    a = (est @ ref) / (ref @ ref + 1e-20)
    t = a * ref
    e = est - t
    return 10 * np.log10((t @ t + 1e-20) / (e @ e + 1e-20))


def score(systems):
    print(f"{'':10}" + "".join(f"{n:>28}" for n, _ in systems))
    print(f"{'speech':10}" + "".join(f"{'SI-SDR dB':>16}{'level dB':>12}" for _ in systems))
    totals = {n: [] for n, _ in systems}
    for name, _ in SOURCES:
        ref, sr = sf.read(os.path.join(OUT, name + ".wav"), dtype="float64")
        s = int(1.0 * sr)
        line = f"{name:10}"
        for n, d in systems:
            out, _ = sf.read(os.path.join(d, name + ".wav"), dtype="float64")
            r, o = ref[s:], out[s:len(ref)]
            sd = si_sdr(o, r)
            lv = 10 * np.log10((o @ o + 1e-20) / (r @ r + 1e-20))
            totals[n].append((sd, lv))
            line += f"{sd:>16.1f}{lv:>12.1f}"
        print(line)
    print(f"{'mean':10}" + "".join(f"{np.mean([t[0] for t in totals[n]]):>16.1f}{np.mean([t[1] for t in totals[n]]):>12.1f}" for n, _ in systems))


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make()
    else:
        score([a.split("=", 1) for a in sys.argv[2:]])
