"""Is a repaired window as good as a forecaster that was retrained for this very outage?  Linear forecasters on raw windows, up to 40 variates.

    python linear_equivalence.py ETTh1 96 [--out ../results/linear_equivalence.jsonl]

One linear map from the window minus its mean to the future minus this mean is fitted to complete training windows and stays as it is.  For every
outage the window is filled by zeros (the training mean), by the mean of the observed values, by interpolation, by a copy of the neighbouring cycle, or
by the conditional mean with unknown level (ordinary kriging, the counterpart of a map that subtracts the mean).  `retrained` is fitted anew for each
single outage, on the observed entries only: the best that this class of forecasters can do.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../idea-1-window-level/code'))
from common import PERIOD, scaled                                        # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('data')
p.add_argument('H', type=int)
p.add_argument('--out')
a = p.parse_args()
torch.set_num_threads(1)
L, H, begin, rng, ridge = 96, a.H, time.time(), np.random.default_rng(0), 1e-3
z, (t1, t2, t3) = scaled(a.data)
if z.shape[1] > 40:
    z = z[:, rng.permutation(z.shape[1])[:40]]
N, period, Z = z.shape[1], PERIOD.get(a.data, 1), torch.from_numpy(np.ascontiguousarray(z)).double()
period = 24 if period == 168 else period                                 # a window of 96 steps contains neighbouring days, not neighbouring weeks


def windows(lo, hi, most):
    s = np.arange(lo, hi - L - H + 1)
    s = torch.from_numpy(s[np.linspace(0, len(s) - 1, min(len(s), most // N)).astype(int)])
    v = Z[s[:, None] + torch.arange(L + H)].transpose(1, 2)
    return v[..., :L].reshape(-1, L), v[..., L:].reshape(-1, H)


def fit(x, y):
    m = x.mean(-1, keepdim=True)
    u = x - m
    w = torch.linalg.solve(u.T @ u / len(u) + ridge * torch.eye(x.shape[1]).double(), u.T @ (y - m) / len(u))
    return lambda q: (q - q.mean(-1, keepdim=True)) @ w + q.mean(-1, keepdim=True)


x, y = windows(0, t1, 60000)
u = x - x.mean(-1, keepdim=True)
moments = u.T @ u / len(u) + 1e3 * torch.ones(L, L).double() + ridge * torch.eye(L).double()                # a level that may be anywhere
frozen = fit(x, y)
xt, yt = windows(t2 - L, t3, 24000)


def fills(q, gone):
    o, m = np.where(~gone)[0], np.where(gone)[0]
    out = {k: q.clone() for k in ('zero', 'observed mean', 'interpolation', 'seasonal copy', 'conditional mean')}
    out['zero'][:, m] = 0
    out['observed mean'][:, m] = q[:, o].mean(-1, keepdim=True)
    j = np.clip(np.searchsorted(o, m), 0, len(o) - 1)
    i = np.clip(np.searchsorted(o, m) - 1, 0, len(o) - 1)
    left, right = np.where(o[i] < m, o[i], o[j]), np.where(o[j] > m, o[j], o[i])
    share = torch.from_numpy(np.where(right > left, (m - left) / np.maximum(right - left, 1), 0.))
    out['interpolation'][:, m] = q[:, left] * (1 - share) + q[:, right] * share
    out['seasonal copy'] = out['interpolation'].clone()
    for k in m:
        source = [k + d * period for d in (-1, 1, -2, 2, -3, 3) if 0 <= k + d * period < L and not gone[k + d * period]]
        if source and period < L:
            out['seasonal copy'][:, k] = q[:, source[0]]
    out['conditional mean'][:, m] = q[:, o] @ torch.linalg.solve(moments[o][:, o], moments[o][:, m])
    return out


def outages(kind, level):
    if kind == 'late':
        return [np.arange(L) >= L - level]
    out = []
    for _ in range(24):
        gone = np.zeros(L, bool)
        if kind == 'block':
            width = int(level * L)
            start = rng.integers(0, L - width + 1)
            gone[start: start + width] = True
        else:
            gone[rng.permutation(L)[: int(level * L)]] = True
        out.append(gone)
    return out


base, result = (frozen(xt) - yt).square().mean().item(), {}
for kind, level in (('block', .125), ('block', .25), ('block', .5), ('point', .5), ('late', 6), ('late', 24), ('late', 48)):
    draws, total = outages(kind, level), {}
    which = rng.integers(0, len(draws), len(xt))
    for k, gone in enumerate(draws):
        s = np.where(which == k)[0]
        if len(s):
            for name, q in fills(xt[s], gone).items():
                total[name] = total.get(name, 0) + (frozen(q) - yt[s]).square().sum().item()
            o = np.where(~gone)[0]
            total['retrained'] = total.get('retrained', 0) + (fit(x[:, o], y)(xt[s][:, o]) - yt[s]).square().sum().item()
    result[f'{kind} {level}'] = {k: v / yt.numel() for k, v in total.items()}
print(f'{a.data} H={H} complete windows: MSE {base:.4f} ({time.time() - begin:.0f} s)')
for k, v in result.items():
    print(f'  {k:12s}' + ' | '.join(f'{n} {100 * (e / base - 1):+.1f}%' for n, e in v.items()), flush=True)
if a.out:
    with open(a.out, 'a') as f:
        f.write(json.dumps(dict(data=a.data, H=H, complete=base, mse=result)) + '\n')
