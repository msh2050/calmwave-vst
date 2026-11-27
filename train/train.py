"""Train the Calmwave 3-way network (with the phase-aware deep-filter part) and export it.

usage: python train.py <train1.npz,train2.npz,...> <val.npz> <out_model.bin> [max_epochs] [start_model.bin]
CW_LOG_LOSS=1 measures the deep-filter error in dB per clip; CW_DF_WEIGHT sets its weight.
Model: features -> Linear(EMBED) + tanh -> GRU(HIDDEN) -> Linear(3 * bands + deep-filter coefficients)
Masks: softmax over the 3 parts per band. Deep filter (lowest DF_BINS bins):
    V = v_mask * X(t) + sum_l c_l * X(t - l)   (complex)
The deep-filter outputs start at zero, so training begins from the plain-mask behaviour.
"""
import sys
import os
import struct
import time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (EDGES, NB, NFEAT, PARTS, DF_BINS, DF_ORDER, NOUT_MASK, NOUT_DF,  # noqa: E402
                    FLOOR_RISE_SLOW_DB_S, FLOOR_RISE_FAST_DB_S, FLOOR_GAP_DB, interp_matrix)

EMBED = int(os.environ.get("CW_EMBED", "128"))
HIDDEN = int(os.environ.get("CW_HIDDEN", "256"))
DF_WEIGHT = float(os.environ.get("CW_DF_WEIGHT", "1.0"))
LOG_LOSS = os.environ.get("CW_LOG_LOSS") == "1"
# the graphics card when PyTorch can use one (CW_DEVICE=cpu forces the processor)
DEV = torch.device(os.environ.get("CW_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))


class Net(nn.Module):
    def __init__(self, embed=None, hidden=None):
        super().__init__()
        self.embed = embed or EMBED
        self.hidden = hidden or HIDDEN
        self.inp = nn.Linear(NFEAT, self.embed)
        self.gru = nn.GRU(self.embed, self.hidden, batch_first=True)
        self.out = nn.Linear(self.hidden, NOUT_MASK + NOUT_DF)
        with torch.no_grad():
            self.out.weight[NOUT_MASK:].zero_()
            self.out.bias[NOUT_MASK:].zero_()

    def forward(self, x, h=None):
        e = torch.tanh(self.inp(x))
        y, h = self.gru(e, h)
        o = self.out(y)
        B, T = x.shape[0], x.shape[1]
        masks = torch.softmax(o[..., :NOUT_MASK].reshape(B, T, NB, PARTS), dim=-1)
        coef = o[..., NOUT_MASK:].reshape(B, T, DF_ORDER, DF_BINS, 2)
        return masks, coef, h


SRS = (44100, 48000)
INTERP = torch.stack([torch.tensor(interp_matrix(sr), dtype=torch.float32) for sr in SRS])  # (2, K, NB)
_INTERP_ON = {}


def deep_filter(masks, coef, XL, SR, plain=False):
    """Voice estimate for the low bins. XL: (B, T, K, 2); returns (B, T, K, 2)."""
    dev = masks.device
    if dev not in _INTERP_ON:
        _INTERP_ON[dev] = INTERP.to(dev)
    which = torch.tensor([SRS.index(int(s)) for s in SR], device=dev)
    # each clip's bin masks from its band masks (the interpolation depends on the sample rate)
    vm = torch.einsum("bkn,btn->btk", _INTERP_ON[dev][which], masks[..., 0])  # (B, T, K)
    xr, xi = XL[..., 0], XL[..., 1]
    yr, yi = vm * xr, vm * xi
    if not plain:
        for l in range(DF_ORDER):
            if l == 0:
                pr, pi = xr, xi
            else:
                pr = torch.nn.functional.pad(xr, (0, 0, l, 0))[:, :-l]
                pi = torch.nn.functional.pad(xi, (0, 0, l, 0))[:, :-l]
            cr, ci = coef[:, :, l, :, 0], coef[:, :, l, :, 1]
            yr = yr + cr * pr - ci * pi
            yi = yi + cr * pi + ci * pr
    return torch.stack([yr, yi], -1)


def df_loss(vhat, VL, XL):
    err = ((vhat - VL) ** 2).sum(dim=(1, 2, 3))
    ref = (XL ** 2).sum(dim=(1, 2, 3)) + 1e-12
    if LOG_LOSS:
        # per-clip error in dB (floored at -30 dB): clean clips and quiet parts count as much
        # as noisy ones, so the filter must not leak where the plain mask is already right
        return torch.log10(err / ref + 1e-3).mean()
    return (err / ref).mean()


def mask_loss(pred, Y, W):
    return ((pred - Y) ** 2).sum(-1).mul(W).mean()


def load(paths, mean=None, std=None):
    """Read the training parts into one set of arrays, one part at a time (so peak memory is
    about the size of the result), normalising as it goes."""
    files = paths.split(",")
    counts = [len(np.load(f)["SR"]) for f in files]
    N = sum(counts)
    first = np.load(files[0])
    T = first["X"].shape[1]
    X = np.empty((N, T, NFEAT), np.float32)
    Y = np.empty((N, T, NB, PARTS), np.float32)
    W = np.empty((N, T, NB), np.float32)
    XL = np.empty((N, T, DF_BINS, 2), np.float32)
    VL = np.empty((N, T, DF_BINS, 2), np.float32)
    SR = np.empty(N, np.int32)
    s1 = np.zeros(NFEAT)
    s2 = np.zeros(NFEAT)
    at = 0
    for f, c in zip(files, counts):
        d = np.load(f)
        X[at:at + c], Y[at:at + c], W[at:at + c] = d["X"], d["Y"], d["W"]
        XL[at:at + c], VL[at:at + c], SR[at:at + c] = d["XL"], d["VL"], d["SR"]
        flat = X[at:at + c].reshape(-1, NFEAT).astype(np.float64)
        s1 += flat.sum(0)
        s2 += (flat ** 2).sum(0)
        at += c
    if mean is None:
        cnt = N * T
        mean = s1 / cnt
        std = np.sqrt(np.maximum(s2 / cnt - mean ** 2, 0)) + 1e-3
    mean32, std32 = mean.astype(np.float32), std.astype(np.float32)
    for i in range(0, N, 256):
        X[i:i + 256] -= mean32
        X[i:i + 256] /= std32
        # the deep-filter loss is scale-free, so bring the tiny spectra to a comfortable range
        sc = 1.0 / (np.sqrt((XL[i:i + 256] ** 2).mean(axis=(1, 2, 3), keepdims=True)) + 1e-9)
        XL[i:i + 256] *= sc
        VL[i:i + 256] *= sc
    t = torch.from_numpy
    return t(X), t(Y), t(W), t(XL), t(VL), SR, mean, std


def export(net, mean, std, path):
    sd = {k: v.detach().cpu().numpy().astype("<f4") for k, v in net.state_dict().items()}
    with open(path, "wb") as f:
        f.write(b"CWN1")
        f.write(struct.pack("<8I", 2, NB, NFEAT, net.embed, net.hidden, PARTS, DF_BINS, DF_ORDER))
        f.write(struct.pack("<3f", FLOOR_RISE_SLOW_DB_S, FLOOR_RISE_FAST_DB_S, FLOOR_GAP_DB))
        for arr in (np.array(EDGES, dtype="<f4"), mean.astype("<f4"), std.astype("<f4"),
                    sd["inp.weight"], sd["inp.bias"], sd["gru.weight_ih_l0"], sd["gru.weight_hh_l0"],
                    sd["gru.bias_ih_l0"], sd["gru.bias_hh_l0"], sd["out.weight"], sd["out.bias"]):
            f.write(np.ascontiguousarray(arr).tobytes())


def evaluate(net, V):
    Xv, Yv, Wv, XLv, VLv, SRv = V
    net.eval()
    tot = {"mask": 0.0, "df": 0.0, "plain": 0.0}
    with torch.no_grad():
        for i in range(0, len(Xv), 64):
            sl = slice(i, i + 64)
            x, y, w, xl, vl = (t[sl].to(DEV) for t in (Xv, Yv, Wv, XLv, VLv))
            m, c, _ = net(x)
            n = len(x)
            tot["mask"] += mask_loss(m, y, w).item() * n
            tot["df"] += df_loss(deep_filter(m, c, xl, SRv[sl]), vl, xl).item() * n
            tot["plain"] += df_loss(deep_filter(m, c, xl, SRv[sl], plain=True), vl, xl).item() * n
    return {k: v / len(Xv) for k, v in tot.items()}


def main():
    torch.manual_seed(1)
    torch.set_num_threads(int(os.environ.get("CW_THREADS", "14")))
    tr, va, out = sys.argv[1], sys.argv[2], sys.argv[3]
    max_epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 40
    if len(sys.argv) > 5:  # continue from an exported model, with the normalisation it was trained with
        from export_testvec import read_model
        net, mean, std = read_model(sys.argv[5])
        Xt, Yt, Wt, XLt, VLt, SRt, mean, std = load(tr, mean, std)
        print("continuing from", sys.argv[5], flush=True)
    else:
        Xt, Yt, Wt, XLt, VLt, SRt, mean, std = load(tr)
        net = Net()
    V = load(va, mean, std)[:6]
    net.to(DEV)
    print("parameters:", sum(p.numel() for p in net.parameters()), "clips:", len(Xt), "device:", DEV, flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=float(os.environ.get("CW_LR", "2e-3")))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    best, bad = 1e9, 0
    bs = int(os.environ.get("CW_BS", "32"))
    for ep in range(max_epochs):
        t0 = time.time()
        net.train()
        perm = torch.randperm(len(Xt))
        tot = 0.0
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            x, y, w, xl, vl = (t[idx].to(DEV, non_blocking=True) for t in (Xt, Yt, Wt, XLt, VLt))
            m, c, _ = net(x)
            vh = deep_filter(m, c, xl, SRt[idx.numpy()])
            loss = mask_loss(m, y, w) + DF_WEIGHT * df_loss(vh, vl, xl)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        ev = evaluate(net, V)
        vl = ev["mask"] + DF_WEIGHT * ev["df"]
        sched.step(vl)
        print(f"epoch {ep}: train {tot / len(Xt):.4f}  val {vl:.4f}  masks {ev['mask']:.4f}  "
              f"low-band voice error: phase-aware {ev['df']:.4f} vs masks only {ev['plain']:.4f}  "
              f"{time.time() - t0:.0f}s", flush=True)
        if vl < best - 1e-4:
            best, bad = vl, 0
            export(net, mean, std, out)
        else:
            bad += 1
            if bad >= 5:
                print("early stop", flush=True)
                break
    print("best val", best, "saved", out, flush=True)


if __name__ == "__main__":
    main()
