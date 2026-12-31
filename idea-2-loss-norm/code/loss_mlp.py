"""Norm or transform?  Same small RevIN-MLP, same budget; only the training loss changes.  Early stopping on validation MSE for every loss.

    python loss_mlp.py ETTm1 96 rand 1 [--out file.jsonl]        (needs ../../idea-1-window-level/code/common.py and TS_DATA)

    mse   squared error                         mae   absolute error in the time domain
    fft   absolute error of the FFT (FreDF)     rand  absolute error after a RANDOM rotation that carries no information about the data
    wn    root mean square of each window (window norm, no transform at all)
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../idea-1-window-level/code'))
import numpy as np, torch, torch.nn as nn
from common import scaled

p = argparse.ArgumentParser(); p.add_argument('data'); p.add_argument('H', type=int); p.add_argument('loss', choices=['mse', 'mae', 'fft', 'rand', 'wn']); p.add_argument('seed', type=int); p.add_argument('--out'); a = p.parse_args()
torch.set_num_threads(1); L, H = 96, a.H; z, (t1, t2, t3) = scaled(a.data); Z = torch.from_numpy(np.ascontiguousarray(z)); torch.manual_seed(a.seed); off = torch.arange(L + H)
span = lambda lo, hi, k: (lambda s: s[::max(1, int(np.ceil(len(s) / k)))])(torch.arange(max(lo - L, 0), hi - L - H + 1)); tr, va, te = span(0, t1, 10 ** 9), span(t1, t2, 1200), span(t2, t3, 2000)
Q = torch.linalg.qr(torch.randn(H, H, generator=torch.Generator().manual_seed(1000 + a.seed), dtype=torch.float64))[0].float()


def batch(i): v = Z[i[:, None] + off].transpose(1, 2); return v[..., :L], v[..., L:]


class MLP(nn.Module):
    def __init__(s, d=256): super().__init__(); s.a = nn.Linear(L, d); s.f = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, d)); s.n = nn.LayerNorm(d); s.o = nn.Linear(d, H)

    def forward(s, x): m = x.mean(-1, keepdim=True); q = torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + 1e-5); u = s.a((x - m) / q); return s.o(s.n(u + s.f(u))) * q + m


loss = dict(mse=lambda r: (r ** 2).mean(), mae=lambda r: r.abs().mean(), fft=lambda r: torch.fft.rfft(r, dim=-1).abs().mean(), rand=lambda r: (r @ Q).abs().mean(), wn=lambda r: ((r ** 2).mean(-1) + 1e-8).sqrt().mean())[a.loss]


def evaluate(ix):
    net.eval(); s = b = n = 0
    with torch.no_grad():
        for i in ix.split(256): x, y = batch(i); r = y - net(x); s += float((r ** 2).sum()); b += float(r.abs().sum()); n += r.numel()
    return s / n, b / n


net = MLP(); opt = torch.optim.Adam(net.parameters(), lr=5e-4); best = (1e9,); bad = 0
for ep in range(10):
    net.train()
    for i in tr[torch.randperm(len(tr))][:200 * 32].split(32): x, y = batch(i); l = loss(y - net(x)); opt.zero_grad(); l.backward(); opt.step()
    v = evaluate(va)[0]
    if v < best[0]: best = (v, *evaluate(te)); bad = 0
    else:
        bad += 1
        if bad >= 3: break
    for g in opt.param_groups: g['lr'] = 5e-4 * 0.5 ** (ep + 1)
rec = dict(data=a.data, H=H, loss=a.loss, seed=a.seed, mse=round(best[1], 5), mae=round(best[2], 5)); print(rec, flush=True)
if a.out: open(a.out, 'a').write(json.dumps(rec) + '\n')
