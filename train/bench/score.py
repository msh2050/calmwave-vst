"""Score cleaned recordings against the benchmark.

usage: python score.py <set_dir> <name=out_dir> [<name=out_dir> ...] [--csv file]

For every case, three numbers per system:
  SI-SDR gain   how much closer to the clean voice the output is than the mix was, in dB
                (scale-invariant signal-to-distortion ratio; higher is better)
  gap cut       how far the sound in the pauses of the speech was turned down, in dB
                (pauses = frames where the clean voice is 40 dB below its loudest; higher is better)
  hurt voice    the share of the clean voice's energy the output lost or distorted, as SI-SDR
                of the output against the clean voice in speech frames only is not enough alone,
                so this is the voice-only error: 10 log10(|o_s - v_s|^2 / |v_s|^2) in loud frames
                (lower is better; negative numbers are good)
The first second is skipped (the engine is still listening to the background).
"""
import json
import os
import sys

import numpy as np
import soundfile as sf

SKIP_S = 1.0
FRAME_S = 0.02


def si_sdr(est, ref):
    ref = ref - ref.mean()
    est = est - est.mean()
    a = (est @ ref) / (ref @ ref + 1e-20)
    target = a * ref
    err = est - target
    return 10 * np.log10((target @ target + 1e-20) / (err @ err + 1e-20))


def frames(x, n):
    k = len(x) // n
    return x[: k * n].reshape(k, n)


def score_case(mix, voice, out, sr):
    s = int(SKIP_S * sr)
    mix, voice, out = mix[s:], voice[s:], out[s:]
    m = min(len(mix), len(voice), len(out))
    mix, voice, out = mix[:m], voice[:m], out[:m]
    n = int(FRAME_S * sr)
    fv = frames(voice, n)
    rms = np.sqrt((fv ** 2).mean(1))
    loud = rms > rms.max() * 10 ** (-20 / 20)
    pause = rms < rms.max() * 10 ** (-40 / 20)
    fm, fo = frames(mix, n), frames(out, n)
    gain = si_sdr(out, voice) - si_sdr(mix, voice)
    gap = 10 * np.log10((fm[pause] ** 2).sum() / ((fo[pause] ** 2).sum() + 1e-20) + 1e-20) if pause.sum() > 10 else float("nan")
    # the voice-only error in loud frames, after removing the overall gain the engine applied
    a = (fo[loud].ravel() @ fv[loud].ravel()) / (fv[loud].ravel() @ fv[loud].ravel() + 1e-20)
    err = fo[loud] - a * fv[loud]
    hurt = 10 * np.log10((err ** 2).sum() / ((a * fv[loud]) ** 2).sum() + 1e-20)
    return gain, gap, hurt, si_sdr(mix, voice), si_sdr(out, voice)


def main():
    args = [a for a in sys.argv[1:]]
    csv_path = None
    if "--csv" in args:
        i = args.index("--csv")
        csv_path = args[i + 1]
        del args[i:i + 2]
    set_dir = args[0]
    systems = [a.split("=", 1) for a in args[1:]]
    index = json.load(open(os.path.join(set_dir, "index.json")))
    table = {}
    for name, d in systems:
        rows = []
        for c in index:
            mix, sr = sf.read(os.path.join(set_dir, c["case"] + ".wav"), dtype="float64")
            voice, _ = sf.read(os.path.join(set_dir, c["case"] + ".voice.wav"), dtype="float64")
            out, _ = sf.read(os.path.join(d, c["case"] + ".wav"), dtype="float64")
            rows.append((c, score_case(mix, voice, out, sr)))
        table[name] = rows
    cats = [c for c in ["siren", "fan", "music", "mixed", "real"] if any(i["category"] == c for i in index)]
    snrs = sorted({c["snr"] for c in index}, reverse=True)
    names = [n for n, _ in systems]

    def mean_of(rows, pick, col):
        v = [r[col] for c, r in rows if pick(c)]
        return float(np.nanmean(v)) if v else float("nan")

    print("\nSI-SDR gain in dB (higher is better) | gap cut in dB (higher is better) | voice error in dB (lower is better)")
    head = f"{'':22}" + "".join(f"{n:>26}" for n in names)
    print(head)
    sections = [("all cases", lambda c: True)] + [(c_, (lambda c_: lambda c: c["category"] == c_)(c_)) for c_ in cats]
    sections += [(f"snr {s:+d} dB", (lambda s: lambda c: c["snr"] == s)(s)) for s in snrs]
    for label, pick in sections:
        line = f"{label:22}"
        for n in names:
            g, p, h = (mean_of(table[n], pick, i) for i in (0, 1, 2))
            line += f"{g:>9.1f} {p:>7.1f} {h:>8.1f}  "
        print(line)
    print("\nper interferer (SI-SDR gain, averaged over speakers and levels):")
    kinds = []
    for c in index:
        if c["interferer"] not in kinds:
            kinds.append(c["interferer"])
    for k in kinds:
        line = f"{k:22}"
        for n in names:
            line += f"{mean_of(table[n], lambda c, k=k: c['interferer'] == k, 0):>9.1f} {mean_of(table[n], lambda c, k=k: c['interferer'] == k, 1):>7.1f} {mean_of(table[n], lambda c, k=k: c['interferer'] == k, 2):>8.1f}  "
        print(line)
    if csv_path:
        with open(csv_path, "w") as f:
            f.write("system,case,category,interferer,snr,sisdr_in,sisdr_out,gain,gap_cut,voice_error\n")
            for n in names:
                for c, (g, p, h, a, b) in table[n]:
                    f.write(f"{n},{c['case']},{c['category']},{c['interferer']},{c['snr']},{a:.2f},{b:.2f},{g:.2f},{p:.2f},{h:.2f}\n")


if __name__ == "__main__":
    main()
