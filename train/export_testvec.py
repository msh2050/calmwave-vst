"""Write parity test vectors for the Rust engine: audio, the features Python computes from it,
the masks and the phase-aware filter coefficients the exported model gives. Reads the model back
from the exported .bin, so the file format is checked too.

usage: python export_testvec.py <model.bin> <out_dir>
"""
import sys
import os
import struct
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import spectra, features  # noqa: E402
from train import Net  # noqa: E402


def read_model(path):
    with open(path, "rb") as fh:
        b = fh.read()
    assert b[:4] == b"CWN1"
    ver, nb, nfeat, embed, hidden, parts, dfb, dfo = struct.unpack_from("<8I", b, 4)
    assert ver == 2
    off = 4 + 32 + 12
    nout = nb * parts + 2 * dfb * dfo

    def take(count):
        nonlocal off
        a = np.frombuffer(b, dtype="<f4", count=count, offset=off)
        off += 4 * count
        return a

    take(nb + 1)
    mean = take(nfeat)
    std = take(nfeat)
    net = Net(embed, hidden)
    sd = net.state_dict()
    for k, shape in [("inp.weight", (embed, nfeat)), ("inp.bias", (embed,)),
                     ("gru.weight_ih_l0", (3 * hidden, embed)), ("gru.weight_hh_l0", (3 * hidden, hidden)),
                     ("gru.bias_ih_l0", (3 * hidden,)), ("gru.bias_hh_l0", (3 * hidden,)),
                     ("out.weight", (nout, hidden)), ("out.bias", (nout,))]:
        sd[k] = torch.tensor(take(int(np.prod(shape))).reshape(shape).copy())
    assert off == len(b), (off, len(b))
    net.load_state_dict(sd)
    return net, mean, std


def main():
    model, out_dir = sys.argv[1], sys.argv[2]
    net, mean, std = read_model(model)
    net.eval()
    rng = np.random.default_rng(5)
    for sr in (48000, 44100):
        n = int(2.5 * sr)
        t = np.arange(n) / sr
        f0 = 140 + 20 * np.sin(2 * np.pi * 0.5 * t)
        ph = 2 * np.pi * np.cumsum(f0) / sr
        voice = sum(0.08 / h * np.sin(h * ph) for h in range(1, 12)) * (np.sin(2 * np.pi * 2 * t) > 0)
        x = (voice + 0.01 * rng.standard_normal(n)).astype(np.float32)
        f = features(spectra(x.astype(np.float64), sr), sr)
        with torch.no_grad():
            m, c, _ = net(torch.tensor(((f - mean) / std)[None].astype(np.float32)))
        m = m[0].numpy().astype("<f4")
        c = c[0].numpy().astype("<f4")  # (T, order, bins, 2) = the file's coefficient order
        with open(os.path.join(out_dir, f"testvec_{sr}.bin"), "wb") as fh:
            fh.write(struct.pack("<3I", sr, n, f.shape[0]))
            fh.write(x.astype("<f4").tobytes())
            fh.write(f.astype("<f4").tobytes())
            fh.write(m.tobytes())
            fh.write(c.tobytes())
        print("wrote", sr, f.shape, m.shape, c.shape)


if __name__ == "__main__":
    main()
