"""Diagnostic: on a given speech file plus noise, compare the low-band voice error of the plain
masks and the phase-aware filter, exactly as in training.
usage: python check_df.py <model.bin> <speech.wav>
"""
import sys
import os
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import spectra, features, DF_BINS  # noqa: E402
from export_testvec import read_model  # noqa: E402
from train import deep_filter  # noqa: E402


def main():
    net, mean, std = read_model(sys.argv[1])
    net.eval()
    x, sr = sf.read(sys.argv[2])
    x = 0.5 * x / np.abs(x).max()
    rng = np.random.default_rng(1)
    cases = {
        "white hiss": 0.01 * rng.uniform(-1, 1, len(x)),
        "fan": 0.02 * np.sin(2 * np.pi * 120 * np.arange(len(x)) / sr) + 0.015 * rng.uniform(-1, 1, len(x)),
        "LibriSpeech-like pink": None,
    }
    for name, noise in cases.items():
        if noise is None:
            w = rng.standard_normal(len(x))
            W = np.fft.rfft(w); f = np.fft.rfftfreq(len(x), 1 / sr); f[0] = f[1]
            noise = np.fft.irfft(W * (f / 1000) ** (-3 / 6.02), len(x))
            noise *= 0.05 / noise.std()
        mix = x + noise
        Sm, Sv = spectra(mix, sr), spectra(x, sr)
        f = features(Sm, sr)
        with torch.no_grad():
            m, c, _ = net(torch.tensor(((f - mean) / std)[None].astype(np.float32)))
            XL = torch.tensor(np.stack([Sm[:, :DF_BINS].real, Sm[:, :DF_BINS].imag], -1)[None], dtype=torch.float32)
            VL = np.stack([Sv[:, :DF_BINS].real, Sv[:, :DF_BINS].imag], -1)[None]
            s = 1 / np.sqrt((XL.numpy() ** 2).mean())
            XL = XL * s
            VL = torch.tensor(VL * s, dtype=torch.float32)
            from common import interp_matrix
            vm = torch.tensor(interp_matrix(sr), dtype=torch.float32) @ m[0, :, :, 0].T
            for gate in [None, 0.0] + [float(g) for g in os.environ.get('CW_GATES', '').split(',') if g]:
                plain = gate is None
                cc = c
                if gate:
                    a = ((1 - vm.T) / gate).clamp(0, 1)[None, :, None, :, None]
                    cc = c * a
                vh = deep_filter(m, cc, XL, [sr], plain=plain)
                err = ((vh - VL) ** 2).sum().item()
                ref = (VL ** 2).sum().item()
                print(f"{name:>22}: {'masks only ' if plain else 'phase-aware gate ' + str(gate)} voice error {10 * np.log10(err / ref):6.1f} dB")


if __name__ == "__main__":
    main()
