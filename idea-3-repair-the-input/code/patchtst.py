"""The protocol of PatchMend (arXiv 2612.21592, section 5.1) with its frozen backbone; only the fill changes.

    python patchtst.py ETTh2 --seed 1 --rate 0.5 --mask_seed 1 --weights ptst_ETTh2_1.pt --out ../results/patchtst.jsonl

PatchTST with d = 16, three layers, patches of 16 with stride 8, 336 -> 96 steps, trained on complete windows (weights are written to --weights and used
again).  Every test window loses exactly the share `rate` of its entries in blocks of 0.1 L to 0.3 L in random variates; 80 % of the blocks start in the
later half of the window.  The conditional mean uses one covariance matrix of all variates (their number is small on ETTh2 and Exchange).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../idea-1-window-level/code'))
from common import PERIOD, scaled                                        # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('data')
p.add_argument('--seed', type=int, default=1)
p.add_argument('--rate', type=float, default=0.5)
p.add_argument('--mask_seed', type=int, default=1)
p.add_argument('--windows', type=int, default=10 ** 9, help='evenly spaced test windows, default: all')
p.add_argument('--weights', required=True)
p.add_argument('--out')
a = p.parse_args()
torch.set_num_threads(1)
L, H, begin = 336, 96, time.time()
z, (t1, t2, t3) = scaled(a.data)
C, Z = z.shape[1], torch.from_numpy(np.ascontiguousarray(z))


def batch(s):
    v = Z[s[:, None] + torch.arange(L + H)].transpose(1, 2)
    return v[..., :L], v[..., L:]


class PatchTST(nn.Module):
    def __init__(self, d=16, heads=4, d_ff=128, drop=0.3):
        super().__init__()
        self.a, self.pos, self.dr = nn.Linear(16, d), nn.Parameter(torch.randn(42, d) * 0.02), nn.Dropout(drop)
        self.e = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, d_ff, drop, activation='gelu', batch_first=True), 3)
        self.o, self.dp = nn.Linear(42 * d, H), nn.Dropout(drop)

    def forward(self, x):
        b, c, _ = x.shape
        m = x.mean(-1, keepdim=True)
        s = torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + 1e-5)
        u = (x - m) / s
        u = torch.cat([u, u[..., -1:].expand(b, c, 8)], -1).unfold(-1, 16, 8).reshape(b * c, 42, 16)
        return self.o(self.dp(self.e(self.dr(self.a(u) + self.pos)).flatten(1))).reshape(b, c, H) * s + m


def error(net, starts):
    net.eval()
    with torch.no_grad():
        return sum((net(x) - y).square().sum().item() for x, y in map(batch, starts.split(256))) / (len(starts) * C * H)


train_part, val_part, test_part = torch.arange(t1 - L - H + 1), torch.arange(t1 - L, t2 - L - H + 1), torch.arange(t2 - L, t3 - L - H + 1)
torch.manual_seed(a.seed)
net = PatchTST()
if os.path.exists(a.weights):
    net.load_state_dict(torch.load(a.weights, weights_only=True))
else:
    optimizer, best, bad = torch.optim.Adam(net.parameters(), lr=5e-4), (1e9, None), 0
    for epoch in range(40):
        net.train()
        for s in train_part[torch.randperm(len(train_part))][:3200].split(64):
            x, y = batch(s)
            loss = (y - net(x)).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        v = error(net, val_part[::4])
        best, bad = ((v, {k: q.clone() for k, q in net.state_dict().items()}), 0) if v < best[0] else (best, bad + 1)
        if bad == 6:
            break
        for group in optimizer.param_groups:
            group['lr'] = 5e-4 * 0.9 ** (epoch + 1)
    net.load_state_dict(best[1])
    torch.save(net.state_dict(), a.weights)
net.eval()

# second moments of all variates together, without the daily profile; between different variates times 0.7
period = PERIOD.get(a.data, 1)
phase = np.arange(len(z)) % period
profile = np.stack([z[:t1][phase[:t1] == k].mean(0) for k in range(period)])
R, P = torch.from_numpy((z - profile[phase]).astype(np.float64)), torch.from_numpy(profile[phase].astype(np.float32))
s = torch.from_numpy(np.linspace(0, t1 - L, min(t1 - L + 1, 8000)).astype(int))
q = R[s[:, None] + torch.arange(L)].transpose(1, 2).reshape(len(s), -1)
variate = np.repeat(np.arange(C), L)
S = q.T @ q / len(q) * torch.from_numpy(np.where(variate[:, None] == variate[None], 1., 0.7)) + 1e-3 * torch.eye(C * L).double()
own = [S[c * L: (c + 1) * L, c * L: (c + 1) * L] for c in range(C)]


def gaps(rng):
    gone, goal, total = np.zeros((C, L), bool), int(round(a.rate * L * C)), 0
    while total < goal:
        c, width = rng.integers(C), rng.integers(int(.1 * L), int(.3 * L) + 1)
        start = rng.integers(L // 2 if rng.random() < .8 else 0, L - width + 1) if width <= L // 2 else rng.integers(0, L - width + 1)
        new = np.where(~gone[c, start: start + width])[0] + start
        if total + len(new) > goal:
            new = rng.permutation(new)[: goal - total]
        gone[c, new] = True
        total += len(new)
    return gone


fills = ['complete', 'training mean', 'forward fill', 'interpolation', 'cond. mean, own channel', 'cond. mean, all channels']
errors, n, rng = {k: np.zeros(2) for k in fills}, 0, np.random.default_rng(a.mask_seed)
test_part = test_part[torch.linspace(0, len(test_part) - 1, min(len(test_part), a.windows)).long()]
with torch.no_grad():
    for some in test_part.split(64):
        x, y = batch(some)
        f = {k: x.clone() for k in fills}
        for b, i in enumerate(some.tolist()):
            gone, r, mu = gaps(rng), R[i: i + L].T, P[i: i + L].T
            for c in range(C):
                o, u = np.where(~gone[c])[0], np.where(gone[c])[0]
                if not len(u):
                    continue
                f['training mean'][b, c, u] = 0
                if not len(o):
                    f['forward fill'][b, c] = f['interpolation'][b, c] = 0
                    f['cond. mean, own channel'][b, c] = mu[c]
                    continue
                known = x[b, c, o].numpy()
                f['interpolation'][b, c, u] = torch.from_numpy(np.interp(u, o, known)).float()
                f['forward fill'][b, c, u] = torch.from_numpy(known[np.clip(np.searchsorted(o, u) - 1, 0, None)]).float()
                w = torch.linalg.solve(own[c][np.ix_(o, o)], r[c, o])
                f['cond. mean, own channel'][b, c, u] = (w @ own[c][np.ix_(o, u)]).float() + mu[c, u]
            o, u = np.where(~gone.reshape(-1))[0], np.where(gone.reshape(-1))[0]
            w = torch.cholesky_solve(r.reshape(-1)[o][:, None], torch.linalg.cholesky(S[np.ix_(o, o)]))[:, 0]
            whole = f['cond. mean, all channels'][b].reshape(-1)
            whole[u] = (w @ S[np.ix_(o, u)]).float() + mu.reshape(-1)[u]
            f['cond. mean, all channels'][b] = whole.reshape(C, L)
        for k in fills:
            d = y - net(f[k])
            errors[k] += [d.square().sum().item(), d.abs().sum().item()]
        n += y.numel()
errors = {k: (v / n).round(5).tolist() for k, v in errors.items()}
print(f'{a.data} net {a.seed} rate {a.rate} masks {a.mask_seed}, {len(test_part)} windows ({time.time() - begin:.0f} s): ' + ' | '.join(f'{k} {v[0]:.4f}/{v[1]:.4f}' for k, v in errors.items()), flush=True)
if a.out:
    with open(a.out, 'a') as f:
        f.write(json.dumps(dict(data=a.data, seed=a.seed, rate=a.rate, mask_seed=a.mask_seed, windows=len(test_part), mse_mae=errors)) + '\n')
