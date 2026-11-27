"""Quick checks of the training pipeline (run from this folder: python -m unittest test_pipeline).

They do not train anything; they catch the mistakes that would waste an hour of training: a band
with no frequency bin in it at some sample rate, a generator that returns NaN, a mismatch
between the sizes in common.py and what the exporter writes.
"""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import synth_train  # noqa: E402


class Bands(unittest.TestCase):
    def test_every_band_has_a_bin_at_every_sample_rate(self):
        for sr in (16000, 22050, 32000, 44100, 48000, 88200, 96000, 192000):
            n, _ = common.stft_size(sr)
            bi = common.band_index(sr, n)
            for b in range(common.NB):
                if common.EDGES[b] < sr / 2:
                    self.assertGreater(int((bi == b).sum()), 0, f"band {b} empty at {sr} Hz")

    def test_edges_rise_and_end_at_8k(self):
        self.assertTrue(all(b > a for a, b in zip(common.EDGES, common.EDGES[1:])))
        self.assertEqual(common.EDGES[0], 0)
        self.assertEqual(common.EDGES[-1], 8000)
        self.assertGreaterEqual(min(b - a for a, b in zip(common.EDGES, common.EDGES[1:])), 100)

    def test_sizes_agree(self):
        self.assertEqual(common.NFEAT, 2 * common.NB + 2 * common.DF_BINS)
        self.assertLessEqual(common.DF_BINS, 64, "the engine reserves room for 64 bins")
        self.assertLessEqual(common.DF_ORDER, 7, "the engine reserves room for 7 frames")


class Generators(unittest.TestCase):
    def test_every_background_is_finite_with_unit_level_at_both_rates(self):
        rng = np.random.default_rng(3)
        for sr in (44100, 48000):
            n = sr * 2
            for name, _, fn in synth_train.KINDS:
                for _ in range(6):
                    x = fn(rng, n, sr)
                    self.assertEqual(len(x), n, name)
                    self.assertTrue(np.isfinite(x).all(), f"{name} at {sr}")
                    self.assertAlmostEqual(float(np.sqrt(np.mean(x ** 2))), 1.0, delta=1e-3, msg=name)


class ExportAndRead(unittest.TestCase):
    def test_exported_model_reads_back_with_the_same_sizes(self):
        import torch
        from export_testvec import read_model
        from train import Net, export
        net = Net(24, 32)
        mean = np.zeros(common.NFEAT, dtype=np.float32)
        std = np.ones(common.NFEAT, dtype=np.float32)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.bin")
            export(net, mean, std, path)
            back, m, s = read_model(path)
        self.assertEqual((back.embed, back.hidden), (24, 32))
        x = torch.randn(1, 5, common.NFEAT)
        a, b = net(x)[:2], back(x)[:2]
        self.assertTrue(torch.allclose(a[0], b[0], atol=1e-6))
        self.assertTrue(torch.allclose(a[1], b[1], atol=1e-6))


if __name__ == "__main__":
    unittest.main()
