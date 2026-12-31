"""The training part is incomplete as well.  Scaling, daily profile, second moments and the linear forecaster are estimated from the observed entries only.

    python incomplete_training.py ETTh2 96 --rounds 8 [--out ../results/incomplete_training.jsonl]

Up to 16 variates.  The second moments of (window, future) are those of a stationary process: half the mean squared increment over all pairs of steps that
were both observed, averaged over pairs with the same distance.  With --rounds they are the start of the EM algorithm: every gap of the training windows is
replaced by its conditional mean, the conditional covariance is added to the second moments, and so on.  It is the repair of the windows once more.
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
p.add_argument('--rounds', type=int, default=0, help='of the EM algorithm')
p.add_argument('--out')
a = p.parse_args()
torch.set_num_threads(1)
L, H, begin = 96, a.H, time.time()
T = L + H
z, (t1, t2, t3) = scaled(a.data)
if z.shape[1] > 16:
    z = z[:, np.random.default_rng(7).permutation(z.shape[1])[:16]]
z, C, period = z.astype(np.float64), z.shape[1], PERIOD.get(a.data, 1)
phase, steps, eye = np.arange(len(z)) % period, np.arange(T), torch.eye(L).double()


def training_gaps(kind, share):
    """blocks of 6 to 72 steps or single values, every variate for itself"""
    rng, gone = np.random.default_rng(1), np.zeros(z.shape, bool)
    for c in range(C if share else 0):
        if kind == 'point':
            gone[:t1, c] = rng.random(t1) < share
            continue
        while gone[:t1, c].sum() < share * t1:
            width = int(rng.integers(6, 73))
            start = int(rng.integers(0, t1 - width))
            gone[start: start + width, c] = True
    return gone


def stationary(m, weight=None):
    """means along the diagonals of m (sums divided by the sums of `weight`), eigenvalues at least 1e-3"""
    lag = (torch.arange(T)[:, None] - torch.arange(T)).abs()
    total, count = (torch.zeros(T).double().index_add_(0, lag.reshape(-1), q.reshape(-1)) for q in (m, torch.ones(T, T).double() if weight is None else weight))
    return (total / count.clamp(min=1))[lag]


def positive(m):
    w, U = torch.linalg.eigh(m)
    return (U * w.clamp(min=1e-3)) @ U.T


def refine(S, v, o, most=4000):
    """EM for a stationary Gaussian process.  v [windows, T] with zeros in the gaps, o [windows, T]: 1 where a value was observed"""
    some = torch.from_numpy(np.linspace(0, len(v) - 1, min(len(v), most)).astype(int))
    for _ in range(a.rounds):
        total = torch.zeros(T, T).double()
        for x, m in zip(v[some].split(500), o[some].split(500)):
            within = S * m[:, :, None] * m[:, None, :] + torch.diag_embed(1 - m + 1e-3 * m)           # observed entries, the identity elsewhere
            cross = m[:, :, None] * S
            weight = torch.cholesky_solve(cross, torch.linalg.cholesky(within))
            whole = torch.einsum('bt,btu->bu', x, weight)
            total += whole.T @ whole + len(x) * S - torch.einsum('bot,bou->tu', weight, cross)
        S = positive(stationary(total / len(some)))
    return S


def fit(gone):
    seen = ~gone
    mean = np.array([z[:t1, c][seen[:t1, c]].mean() for c in range(C)])
    std = np.array([z[:t1, c][seen[:t1, c]].std() for c in range(C)])
    std = np.where(std > 0, std, 1)
    x, profile = (z - mean) / std, np.zeros((period, C))
    for c in range(C):
        o = seen[:t1, c]
        profile[:, c] = np.bincount(phase[:t1][o], x[:t1, c][o], minlength=period) / np.maximum(np.bincount(phase[:t1][o], minlength=period), 1)
    r = torch.from_numpy((x - profile[phase]) * seen)
    s = torch.from_numpy(np.linspace(0, t1 - T, min(t1 - T + 1, 9000)).astype(int))[:, None] + torch.from_numpy(steps)
    v, o = r[s].permute(0, 2, 1).reshape(-1, T), torch.from_numpy(seen.astype(np.float64))[s].permute(0, 2, 1).reshape(-1, T)
    pairs, square = o.T @ o, (v ** 2).T @ o
    S = positive((v ** 2).sum() / o.sum() - stationary((square + square.T - 2 * v.T @ v) / 2, pairs))
    S = refine(S, v, o) if gone.any() else S
    Sx, Sxy, D = S[:L, :L], S[:L, L:], eye - 1 / L
    W = torch.linalg.solve(D @ Sx @ D + 1e-3 * eye, D @ (Sxy - (Sx.sum(1, keepdim=True) / L)))
    return dict(mean=mean, std=std, profile=profile, S=Sx + 1e-3 * eye, A=D @ W + 1 / L)


test = np.arange(t2 - L, t3 - T + 1)
test = torch.from_numpy(test[np.linspace(0, len(test) - 1, min(len(test), 24000 // C)).astype(int)])[:, None] + torch.from_numpy(steps)


def error(f, kind, level):
    """24 draws of the outage in the test windows, repaired in closed form"""
    rng, total = np.random.default_rng(5), 0
    v = torch.from_numpy((z - f['mean']) / f['std'] - f['profile'][phase])[test].permute(0, 2, 1).reshape(-1, T)
    scale = torch.from_numpy(np.tile(f['std'], len(test)))[:, None]
    for k in range(24):
        some, gone = v[k::24], np.zeros(L, bool)
        if kind == 'block':
            width = int(level * L)
            start = rng.integers(0, L - width + 1)
            gone[start: start + width] = True
        elif kind == 'point':
            gone[rng.permutation(L)[: int(level * L)]] = True
        elif kind == 'late':
            gone[L - level:] = True
        x, o, u = some[:, :L].clone(), np.where(~gone)[0], np.where(gone)[0]
        if len(u):
            x[:, u] = x[:, o] @ torch.linalg.solve(f['S'][np.ix_(o, o)], f['S'][np.ix_(o, u)])
        total += (((some[:, L:] - x @ f['A']) * scale[k::24]) ** 2).sum().item()
    return total / len(v) / H


tests, result = (('complete', 0), ('block', .25), ('block', .5), ('point', .5), ('late', 24)), {}
for kind, share in (('block', 0), ('block', .3), ('block', .6), ('point', .6)):
    f = fit(training_gaps(kind, share))
    result[f'{kind} {share}' if share else 'complete'] = {f'{k} {q}' if q else k: error(f, k, q) for k, q in tests}
base = result['complete']['complete']
print(f'{a.data} H={H}, {C} variates, {a.rounds} rounds, everything complete: MSE {base:.4f} ({time.time() - begin:.0f} s); test windows: ' + ', '.join(result['complete']))
for k, v in result.items():
    print(f'  training part {k:10s}' + ' '.join(f'{100 * (e / base - 1):+7.1f}%' for e in v.values()), flush=True)
if a.out:
    with open(a.out, 'a') as f:
        f.write(json.dumps(dict(data=a.data, H=H, variates=C, rounds=a.rounds, mse=result)) + '\n')
