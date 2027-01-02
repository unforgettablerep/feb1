"""How well is an old forecast kept fresh?  Rows of calls.py: the foundation model was called once, and called again after 1, 8, 24, 48, 72 and 95 readings.

    python compare.py ../calls chronos-3-mini_2048 ../updater.npz --out ../results/again.jsonl [--others] [--own]

--others   also the simple and the classical ways; everything that they have to choose or estimate comes from past calls in the training part of the same data set
--own      also the updater after more training on these past calls (only on what really happened, so no further calls are needed)
One line per data set and method: MSE and MAE for the next 12 and the next 96 readings, over all ages and for every age.
"ask above 4" is the updater with one addition: when the newest reading is more than four fan widths off, the foundation model is asked again.  The share of readings for which
that happens is an upper limit for the extra calls, because the surprises of the new forecast would start from zero.
"""
import argparse
import json
import os

import numpy as np
import torch

from train import H, load, pack, train
from updater import W, rule

DATA = ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Weather', 'Exchange', 'Solar', 'PEMS04', 'PEMS08', 'ECL', 'Traffic')
SPEEDS = (1, 2, 4, 8, 12, 16, 24, 48, 96, 200, 500, 0)            # constant fading, in readings; 0: none
ASK = (2, 4, 7)


def rows(folder, model, data, part='test'):
    o = {k: torch.from_numpy(v) for k, v in np.load(f'{folder}/{model}_{data}_{part}.npz').items()}
    x = pack(o)
    u = (o['y'] - o['q'][:, 1])[:, :W]                            # plain differences, and their exponential means, for the simple ways
    x['plain'] = torch.stack([averages(u, t) for t in (0, 2, 4, 8, 16, 32, 96)], -1)[torch.arange(len(u))[:, None], x['last']]
    x['errors'] = o['y'] - o['q'][:, 1]
    x['age'] = o['ages']
    return x


def averages(u, t):
    a, s, w, out = np.exp(-1 / t) if t else 0., 0., 0., []
    for k in range(u.shape[1]):
        s, w = a * s + u[:, k], a * w + 1
        out.append(s / w)
    return torch.stack(out, 1)


def simple(x, mean, t):
    """an exponential mean of the last differences, fading with one constant speed"""
    return x['plain'][..., mean, None] * (torch.exp(-torch.arange(1, H + 1) / t) if t else torch.ones(H))


def best(x, choices, h):
    return min(choices, key=lambda c: float((x['old'] + simple(x, *c) - x['truth'])[..., :h].abs().mean()))


def calm(u):
    return (u / (1 + (.15 * u) ** 2).sqrt()).double()


def gauss(past, x, noise=.1):
    """the classical update: covariance of the errors over all leads from past calls, then Gaussian conditioning"""
    U = calm(past['errors'] / past['sd'])
    C, u, out = U.T @ U / len(U), calm(x['errors'] / x['sd']), torch.zeros_like(x['old'])
    for j, k in enumerate(x['age'][0].tolist()):
        G = torch.linalg.solve(C[:k, :k] + noise * torch.eye(k).double(), C[:k, k:k + H])
        out[:, j] = ((u[:, :k] @ G) * x['sd'][:, k:k + H]).float()
    return out


def textbook(x, noise=.1):
    """the textbook way (Box and Jenkins) with nothing but the fan.  If the errors are  e(j) = a(j) + psi(1) a(j-1) + psi(2) a(j-2) + ...,  a new a(j) moves the forecast for
    i steps later by psi(i) a(j), and the variances grow by  V(i+1) - V(i) = psi(i)^2 V(1),  so the fan tells the weights.

    Taken literally this explodes, because the fans of foundation models widen faster than linearly at first (psi > 1).  So the variances are replaced by their least concave
    majorant: the weights then fall from 1 and the recursion is stable.  All surprises so far are used, by Gaussian conditioning as in gauss()"""
    V = torch.from_numpy(majorant(x['sd'][:, :W + H].double().square().cummax(1)[0].numpy()))
    psi = V.diff(dim=1, prepend=torch.zeros(len(V), 1).double())
    psi, lag = (psi / psi[:, :1]).clamp(0, 1).sqrt(), torch.arange(W + H)[:, None] - torch.arange(W + H)
    M = torch.where(lag >= 0, psi[:, lag.clamp(min=0)], 0.)
    M = M / M.square().sum(-1, keepdim=True).sqrt()
    C, u, out = M @ M.mT, calm(x['errors'] / x['sd']), torch.zeros_like(x['old'])
    for j, k in enumerate(x['age'][0].tolist()):
        G = torch.linalg.solve(C[:, :k, :k] + noise * torch.eye(k).double(), C[:, :k, k:k + H])
        out[:, j] = ((u[:, None, :k] @ G)[:, 0] * x['sd'][:, k:k + H]).float()
    return out


def majorant(V):
    """least concave function above (0, 0), (1, V1), (2, V2), ... for every row of V"""
    out, lead = np.empty_like(V), np.arange(V.shape[1] + 1)
    for row, v in zip(out, np.pad(V, ((0, 0), (1, 0)))):
        top = [0]
        for j in lead[1:]:
            while len(top) > 1 and (v[top[-1]] - v[top[-2]]) * (j - top[-1]) <= (v[j] - v[top[-1]]) * (top[-1] - top[-2]):
                top.pop()
            top.append(j)
        row[:] = np.interp(lead[1:], top, v[top])
    return out


def raft(past, x):
    """rapid adjustment of forecast trajectories (Schuhen et al. 2020, made for weather forecasts): for every pair of leads a regression of the later error on the
    newest error that has been seen, from past calls; used up to the first lead at which the slope is not significant (90 %)"""
    U, out = past['errors'].double(), torch.zeros_like(x['old'])
    for j, k in enumerate(x['age'][0].tolist()):
        a, Y = U[:, k - 1], U[:, k:k + H]
        da, dY = a - a.mean(), Y - Y.mean(0)
        slope = da @ dY / (da @ da)
        noise = (dY - da[:, None] * slope).square().sum(0) / (len(U) - 2)
        used = ((slope / (noise / (da @ da)).sqrt()).abs() > 1.645).cumprod(0)
        out[:, j] = ((Y.mean(0) + (x['errors'][:, k - 1:k].double() - a.mean()) * slope) * used).float()
    return out


def chain(x, phi):
    """the newest error handed on from lead to lead;  phi [n, T]: the share that is still there one lead later"""
    n, L = torch.arange(len(phi))[:, None], phi.clamp(1e-3, 1).log().cumsum(1)
    return x['surprise'][:, :, None] * (L[n[:, :, None], x['lead']] - L[n, x['last']][:, :, None]).exp()


def conditioned(x, second, width):
    """conditioning the forecast on the newest reading needs the correlation of neighbouring leads, which quantiles do not tell.  Two published sources for it, both made for
    sample paths: one number from the history (Baron et al. 2025), and a second question to the model, about the first differences (Ask Twice, 2026)"""
    sd, d = (width[:, 2] - width[:, 0]) / 2.56 + 1e-4, (second['differences'][:, 2] - second['differences'][:, 0]) / 2.56
    one = torch.ones(len(sd), 1)
    return {'history': chain(x, torch.cat([one, second['lag1'][:, None] * sd[:, 1:] / sd[:, :-1]], 1)),
            'twice': chain(x, torch.cat([one, (sd[:, :-1] ** 2 + sd[:, 1:] ** 2 - d[:, 1:] ** 2) / (2 * sd[:, :-1] ** 2)], 1))}


def score(x, f):
    """{12 | 96: [MSE, MAE]} over all ages, by age, and quantiles .5 .75 .9 .95 of the absolute error of single forecasts as a multiple of that after calling again
    -- rows without a repeated call do not count"""
    ok = torch.isfinite(x['teacher']).all(-1).all(-1)
    e, again = (f - x['truth'])[ok], (x['teacher'] - x['truth'])[ok]
    return {str(h): [float(e[..., :h].square().mean()), float(e[..., :h].abs().mean())] for h in (12, H)} | \
           {f'{h} by age': [[float(e[:, j, :h].square().mean()), float(e[:, j, :h].abs().mean())] for j in range(e.shape[1])] for h in (12, H)} | \
           {f'{h} single': ((e[..., :h].abs().mean(-1) + 1e-4) / (again[..., :h].abs().mean(-1) + 1e-4)).quantile(torch.tensor([.5, .75, .9, .95])).tolist() for h in (12, H)}


@torch.no_grad()
def methods(a, data, nets):
    x = rows(a.calls, a.model, data)
    F = {'old': x['old'], 'rule': x['old'] + rule(x), 'exact rule': x['old'] + rule(x, exact=True), 'textbook': x['old'] + textbook(x)} | {k: x['old'] + n(x) for k, n in nets.items()}
    past = f'{a.calls}/{a.model}_{data}_train.npz'
    if (a.others or a.own) and os.path.exists(past):
        p = rows(a.calls, a.model, data, 'train')
        if a.others:
            F['kept'] = x['old'] + simple(x, 0, 0)
            for name, means in (('fading', (0,)), ('smooth', range(7))):
                c = [best(p, [(m, t) for m in means for t in SPEEDS], h) for h in (12, H)]
                F[name] = torch.cat([x['old'][..., :12] + simple(x, *c[0])[..., :12], x['old'][..., 12:] + simple(x, *c[1])[..., 12:]], -1)
            second = f'{a.calls}/{a.model}_{data}_twice.npz'
            if os.path.exists(second):
                width = torch.from_numpy(np.load(f'{a.calls}/{a.model}_{data}_test.npz')['q'])
                F |= {k: x['old'] + c for k, c in conditioned(x, {k: torch.from_numpy(v) for k, v in np.load(second).items()}, width).items()}
            F['gauss'] = x['old'] + gauss(p, x)
            F['raft'] = x['old'] + raft(p, x)
        if a.own:
            inputs = {k: v for k, v in p.items() if k not in ('plain', 'errors', 'age')}
            with torch.enable_grad():
                net = train(load(a.updater), {data: dict(inputs, teacher=inputs['truth'])}, steps=300, lr=1e-3, truth=1.)
            F['own'] = x['old'] + net(x)
    size = (x['surprise'] / x['sd'][torch.arange(len(x['sd']))[:, None], x['last']]).abs()
    F |= {f'ask above {t}': torch.where((size > t)[:, :, None], x['teacher'], F['ours']) for t in ASK}
    asked = {f'ask above {t}': float((size > t)[torch.isfinite(x['teacher']).all(-1).all(-1)].float().mean()) for t in ASK}
    return x, F | {'again': x['teacher']}, asked


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('calls')
    a.add_argument('model')
    a.add_argument('updater')
    a.add_argument('--more', nargs='*', default=[], help='name=path of further networks')
    a.add_argument('--others', action='store_true')
    a.add_argument('--own', action='store_true')
    a.add_argument('--out')
    a.add_argument('--data', nargs='*', default=DATA)
    a = a.parse_args()
    torch.set_num_threads(1)
    nets, table = {'ours': load(a.updater)} | {k: load(p) for k, p in (m.split('=') for m in a.more)}, {}
    for data in a.data:
        if not os.path.exists(f'{a.calls}/{a.model}_{data}_test.npz'):
            continue
        x, F, asked = methods(a, data, nets)
        for k, f in F.items():
            s = score(x, f)
            table.setdefault(k, {})[data] = s
            if a.out:
                with open(a.out, 'a') as out:
                    out.write(json.dumps(dict(model=a.model, data=data, method=k, rows=int(torch.isfinite(x['teacher']).all(-1).all(-1).sum())) | s | ({'asked': asked[k]} if k in asked else {})) + '\n')
    names = list(table['old'])
    print(f"{a.model}: error in % against calling the foundation model again at every reading\n{'':20s}" + ' '.join(f'{n:>9s}' for n in names) + '     average')
    for h in ('12', '96'):
        for k in table:
            if k != 'again' and len(table[k]) == len(names):
                r = np.array([[100 * (p / q - 1) for p, q in zip(table[k][n][h], table['again'][n][h])] for n in names])
                print(f'next {h} {k:12s}', ' '.join(f'{p[0]:+5.0f}/{p[1]:+3.0f}' for p in r), '  {:+6.1f}/{:+5.1f}'.format(*r.mean(0)))
