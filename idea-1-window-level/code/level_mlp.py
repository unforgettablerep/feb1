"""The level rule as a plug-in for a neural network: same backbone, same training, only the treatment of the window level changes.

    python level_mlp.py ETTh2 336 rule 1 [--cycle] [--l1] [--backbone mlp|itr] [--out file.jsonl]

    revin   f((x-m)/s) * s + m
    none    f(x)
    arevin  f((x-0.99m)/s^0.99) * s^0.99 + 0.99m                       (alpha-RevIN, arXiv 2605.13678)
    rule    f(x - m + g) + (m - g) + 5.38 h/T * g,  g = clip(m, -tau, tau)      the last term is added at inference only
Reported for c in {0, 3, 5.38}: test error when c * h/T * g is added at inference (g = m for 'none'); the epoch is chosen on validation for each c.
Large panels: 16 fixed random channels; at most 200 steps per epoch.  This is a pilot budget, not a benchmark run.
"""
import argparse, json
import numpy as np, torch, torch.nn as nn
from common import scaled, level_scale

p = argparse.ArgumentParser(); p.add_argument('data'); p.add_argument('H', type=int); p.add_argument('mode', choices=['revin', 'none', 'arevin', 'rule']); p.add_argument('seed', type=int)
p.add_argument('--cycle', action='store_true'); p.add_argument('--l1', action='store_true'); p.add_argument('--backbone', default='mlp', choices=['mlp', 'itr']); p.add_argument('--out'); a = p.parse_args()
torch.set_num_threads(1); L, H = 96, a.H
z, (t1, t2, t3) = scaled(a.data, a.cycle)
if z.shape[1] > 16: z = z[:, np.random.default_rng(7).permutation(z.shape[1])[:16]]
torch.manual_seed(a.seed); Z = torch.from_numpy(np.ascontiguousarray(z)); tau = torch.from_numpy(level_scale(z, t1, L))[:, None]
span = lambda lo, hi, k: (lambda s: s[::max(1, int(np.ceil(len(s) / k)))])(torch.arange(max(lo - L, 0), hi - L - H + 1))
tr, va, te = span(0, t1, 10 ** 9), span(t1, t2, 1200), span(t2, t3, 2000); off = torch.arange(L + H); h_T = torch.arange(1, H + 1).float() / t1; CS = (0., 3., 5.38)


def batch(i):
    v = Z[i[:, None] + off].transpose(1, 2)
    return v[..., :L], v[..., L:]


class MLP(nn.Module):
    def __init__(s, d=256):
        super().__init__(); s.a = nn.Linear(L, d); s.f = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, d)); s.n = nn.LayerNorm(d); s.o = nn.Linear(d, H)

    def forward(s, x): u = s.a(x); return s.o(s.n(u + s.f(u)))


class ITr(nn.Module):  # small iTransformer: every variate is a token
    def __init__(s, d=128):
        super().__init__(); s.a = nn.Linear(L, d); s.e = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 8, 2 * d, 0.1, activation='gelu', batch_first=True), 2); s.o = nn.Linear(d, H)

    def forward(s, x): return s.o(s.e(s.a(x)))


net = MLP() if a.backbone == 'mlp' else ITr()


def forecast(x):
    """forecast without the inference-time term, and the level g it applies to"""
    m = x.mean(-1, keepdim=True)
    if a.mode == 'none': return net(x), m
    if a.mode == 'rule': g = torch.minimum(torch.maximum(m, -tau), tau); return net(x - m + g) + m - g, g
    s = torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + 1e-5); k = 1. if a.mode == 'revin' else 0.99
    return net((x - k * m) / s ** k) * s ** k + k * m, torch.zeros_like(m)


def evaluate(ix):
    net.eval(); n = 0; se = torch.zeros(3); ae = torch.zeros(3)
    with torch.no_grad():
        for i in ix.split(128):
            x, y = batch(i); q, g = forecast(x); r = [y - q - c * h_T * g for c in CS]; n += y.numel()
            se += torch.stack([(e ** 2).sum() for e in r]); ae += torch.stack([e.abs().sum() for e in r])
    return (se / n).tolist(), (ae / n).tolist()


opt = torch.optim.Adam(net.parameters(), lr=5e-4); best = [(1e9,)] * 3; bad = 0
for ep in range(10):
    net.train()
    for i in tr[torch.randperm(len(tr))][:200 * 32].split(32):
        x, y = batch(i); r = y - forecast(x)[0]; loss = r.abs().mean() if a.l1 else (r ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    v, t, better = evaluate(va)[0], evaluate(te), False
    for j in range(3):
        if v[j] < best[j][0]: best[j] = (v[j], t[0][j], t[1][j]); better = True
    bad = 0 if better else bad + 1
    if bad >= 3: break
    for g_ in opt.param_groups: g_['lr'] = 5e-4 * 0.5 ** (ep + 1)
rec = dict(data=a.data, H=H, mode=a.mode, seed=a.seed, cycle=a.cycle, l1=a.l1, backbone=a.backbone, **{f'c={c:g}': [round(q, 5) for q in b] for c, b in zip(CS, best)})
print(rec, flush=True)
if a.out: open(a.out, 'a').write(json.dumps(rec) + '\n')
