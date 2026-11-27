"""Build the benchmark: three held-out speakers mixed with sirens, fans/appliances and music.

usage: python make_bench.py [--real] [out_dir]     (default: ../data/bench/set, or ../data/bench/real)

The default set is made of generated sounds (see synth.py). With --real the interferers are real
recordings from ESC-50 fold 5 (sirens, car horns, vacuum cleaners, engines, ...), which the
network never saw in training; this needs ESC-50 unpacked below train/data/esc50.

Writes NAME.wav (the mix), NAME.voice.wav (the clean voice, for scoring) and index.json.
Everything is seeded, so the same files come out every time. The speakers are LibriSpeech
speakers the network was never trained on.
"""
import json
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import synth  # noqa: E402
import esc50  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SPEAKERS = [os.path.join(HERE, "..", "data", f"heldout_{i}.wav") for i in range(3)]
SECONDS = 8
SNRS = [10, 3, -3]          # voice level minus interferer level, dB
SPEECH_RMS = 0.06           # about -24 dBFS

# name, category, parts (each part is an interferer kind with a relative level in dB)
CASES = [
    ("wail", "siren", [("wail", 0)]),
    ("yelp", "siren", [("yelp", 0)]),
    ("hilo", "siren", [("hilo", 0)]),
    ("fan", "fan", [("fan", 0)]),
    ("oscfan", "fan", [("oscillating_fan", 0)]),
    ("vacuum", "fan", [("vacuum", 0)]),
    ("aircon", "fan", [("aircon", 0)]),
    ("pop", "music", [("pop", 0)]),
    ("piano", "music", [("piano", 0)]),
    ("sung", "music", [("sung", 0)]),
    ("siren_fan", "mixed", [("wail", 0), ("fan", -3)]),
    ("music_fan", "mixed", [("pop", 0), ("aircon", -4)]),
]


# real recordings: ESC-50 category, shown as "real_<name>"
REAL_CASES = [
    ("real_siren", "real", [("esc:siren", 0)]),
    ("real_horn", "real", [("esc:car_horn", 0)]),
    ("real_vacuum", "real", [("esc:vacuum_cleaner", 0)]),
    ("real_engine", "real", [("esc:engine", 0)]),
    ("real_washing", "real", [("esc:washing_machine", 0)]),
    ("real_helicopter", "real", [("esc:helicopter", 0)]),
    ("real_alarm", "real", [("esc:clock_alarm", 0)]),
    ("real_siren_vacuum", "real", [("esc:siren", 0), ("esc:vacuum_cleaner", -3)]),
]


def make_noise(kind, n, seed, esc_clips):
    """One interferer of unit level: generated, or a real ESC-50 recording ("esc:<category>")."""
    if not kind.startswith("esc:"):
        return synth.make(kind, n, seed)
    rng = np.random.default_rng(seed)
    pool = [x for c, x in esc_clips if c == kind[4:]]
    x = esc50.at_rate(pool[seed % len(pool)], synth.SR)
    x = esc50.tile(x, n, rng, sr=synth.SR)
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12)


def main():
    args = [a for a in sys.argv[1:] if a != "--real"]
    real = "--real" in sys.argv
    default = os.path.join(HERE, "..", "data", "bench", "real" if real else "set")
    out = args[0] if args else default
    os.makedirs(out, exist_ok=True)
    n = synth.SR * SECONDS
    cases = REAL_CASES if real else CASES
    esc_clips = esc50.load(folds=(5,)) if real else []
    if real:
        assert esc_clips, "ESC-50 fold 5 not found below train/data/esc50"
    index = []
    for si, path in enumerate(SPEAKERS):
        x, sr = sf.read(path, dtype="float64")
        assert sr == synth.SR and x.ndim == 1, (path, sr, x.shape)
        start = int((2 + 3 * si) * sr)
        voice = x[start:start + n]
        voice = voice / (np.sqrt(np.mean(voice ** 2)) + 1e-12) * SPEECH_RMS
        for ci, (name, cat, parts) in enumerate(cases):
            noise = np.zeros(n)
            for pi, (kind, rel_db) in enumerate(parts):
                noise += make_noise(kind, n, 1000 * si + 10 * ci + pi, esc_clips) * 10 ** (rel_db / 20)
            noise = noise / (np.sqrt(np.mean(noise ** 2)) + 1e-12)
            for snr in SNRS:
                mix = voice + noise * SPEECH_RMS * 10 ** (-snr / 20)
                case = f"s{si}_{name}_{snr:+d}dB"
                sf.write(os.path.join(out, case + ".wav"), mix.astype("float32"), sr, subtype="FLOAT")
                sf.write(os.path.join(out, case + ".voice.wav"), voice.astype("float32"), sr, subtype="FLOAT")
                index.append({"case": case, "category": cat, "interferer": name, "speaker": si, "snr": snr})
    with open(os.path.join(out, "index.json"), "w") as f:
        json.dump(index, f, indent=1)
    print(f"wrote {len(index)} cases to {out}")


if __name__ == "__main__":
    main()
