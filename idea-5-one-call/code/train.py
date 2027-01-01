"""Trains the updater on forecasts of public series that are in no benchmark (rows made by `calls.py corpus`).

    python train.py fit   ROWS ../updater.npz [--seed 0]           all collections
    python train.py check ROWS ../results/unseen.jsonl [--fold 0]  five-fold over the collections: each one is tested by an updater that has not seen it

Options for the comparisons:  --kind box        the same inputs into a plain network without fading laws
                              --flat            as if the foundation model gave only its median (no fan)
                              --truth 1 | 0     targets: only what really happened | only the answers of the foundation model when it is called again
                              --part .5         half of the rows for training; tests always use all rows
                              --excess 0        surprises far outside the fan are damped, and the rest is forgotten
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch

import updater
from updater import W, Box, Updater, prepare, rule

H, FOLDS = 96, 5


def late(o, rng):
    """the same rows as if the forecast had been issued some readings before its first use (day-ahead forecasts, slow links): the surprises count from there"""
    T = o['y'].shape[1]
    gap = np.array([rng.integers(1, max(2, a.min())) for a in o['ages'].numpy()])
    gap = np.where(gap < o['ages'].numpy().min(1), gap, 0)
    i = torch.from_numpy(np.minimum(np.arange(T) + gap[:, None], T - 1))
    j = torch.from_numpy(np.arange(96) + gap[:, None])
    both = torch.cat([o['past'], o['y']], 1)
    return dict(o, q=o['q'].gather(2, i[:, None].expand(-1, o['q'].shape[1], -1)), y=o['y'].gather(1, i), past=both.gather(1, j), ages=o['ages'] - torch.from_numpy(gap)[:, None])


def pack(o):
    """-> inputs of the updater and targets at the ages that have a repeated call"""
    x = prepare(o['q'][:, 0], o['q'][:, 1], o['q'][:, 2], o['past'], o['y'], o['gamma'], o['ages'], H)
    x['truth'], x['teacher'] = o['y'][torch.arange(len(o['y']))[:, None, None], x['lead']], o['teach']
    return x


def collections(folder, flat=False, part=1.):
    """{(collection, 'on time' | 'late'): packed rows}"""
    D = {}
    for p in sorted(glob.glob(os.path.join(folder, '*.npz'))):
        name = os.path.basename(p)[:-4]
        o = {k: torch.from_numpy(v) for k, v in np.load(p).items()}
        o = {k: v[:max(8, int(part * len(v)))] for k, v in o.items()}
        if flat:
            s = .5 * o['past'].std(1, keepdim=True) + 1e-4
            o['q'][:, 0], o['q'][:, 2] = o['q'][:, 1] - 1.2816 * s, o['q'][:, 1] + 1.2816 * s
        D[name, 'on time'] = pack(o)
        rng = np.random.default_rng(len(name))
        pick = torch.from_numpy(np.where(rng.random(len(o['ages'])) < .35, 0, 1))                 # one age per row, so that the gap can be long
        i = torch.arange(len(pick))
        D[name, 'late'] = pack(late(dict(o, ages=o['ages'][i, pick][:, None], teach=o['teach'][i, pick][:, None]), rng))
    return D


def train(net, D, steps=2500, seed=0, lr=5e-3, batch=192, truth=.5):
    rng, names = np.random.default_rng(seed), list(D)
    per_row = ('f', 'sd', 'rough')
    X = {k: torch.cat([D[c][k] if k in per_row or D[c][k].shape[1] == 2 else D[c][k].repeat_interleave(2, 1) for c in names]) for k in D[names[0]]}
    n = np.array([len(D[c]['f']) for c in names])
    p = np.repeat(1 / n / len(names), n)                                                          # every collection counts the same
    old = [(D[c]['old'] - D[c]['truth']).abs().mean((1, 2)) for c in names]
    scale = torch.cat([2 / (e.median() + e) for e in old])                                        # no single row can dominate
    weight = torch.arange(1, H + 1).float().rsqrt()
    weight = weight / weight.mean()
    opt, order = torch.optim.Adam(net.parameters(), lr=lr), rng.choice(len(p), (steps, batch), p=p / p.sum())
    for i in range(steps):
        for g in opt.param_groups:
            g['lr'] = lr * .5 * (1 + math.cos(math.pi * i / steps)) * min(1, (i + 1) / 50)
        r = torch.from_numpy(order[i])
        x = {k: v[r] for k, v in X.items()}
        e = x['old'] + net(x)
        loss = ((truth * (e - x['truth']).abs() + (1 - truth) * (e - x['teacher']).abs()) * weight * scale[r][:, None, None]).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
    return net.eval()


@torch.no_grad()
def errors(x, correction):
    """MSE and MAE for the next 12 and the next 96 readings, as multiples of the errors after calling the foundation model again"""
    e, r = x['old'] + correction - x['truth'], x['teacher'] - x['truth']
    return [float(g(e[..., :h]).mean() / g(r[..., :h]).mean()) for h in (12, 96) for g in (torch.square, torch.abs)]


def save(net, path):
    np.savez(path, **{k: v.numpy() for k, v in net.state_dict().items()})


def load(path):
    w = {k: torch.from_numpy(v) for k, v in np.load(path).items()}
    net = Updater() if 'kappa' in w else Box()
    net.load_state_dict(w)
    return net.eval()


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('what', choices=('fit', 'check'))
    a.add_argument('rows')
    a.add_argument('out')
    a.add_argument('--kind', default='updater')
    a.add_argument('--flat', action='store_true')
    a.add_argument('--truth', type=float, default=.5)
    a.add_argument('--part', type=float, default=1.)
    a.add_argument('--excess', type=float, default=1.)
    a.add_argument('--damping', type=float, default=updater.DAMPING)
    a.add_argument('--steps', type=int, default=2500)
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--fold', type=int, default=0)
    a = a.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    updater.DAMPING = a.damping
    t, D, net = time.time(), collections(a.rows, a.flat, a.part), Box() if a.kind == 'box' else Updater()
    tests = D if a.part == 1 or a.what == 'fit' else collections(a.rows, a.flat)
    for x in [*D.values(), *(tests.values() if tests is not D else ())]:
        x['excess'] = a.excess * x['excess']
    if a.what == 'fit':
        save(train(net, D, a.steps, a.seed, truth=a.truth), a.out)
    else:
        names = sorted({c for c, _ in D})
        held = set(names[a.fold::FOLDS])
        train(net, {k: x for k, x in D.items() if k[0] not in held}, a.steps, a.seed, truth=a.truth)
        with open(a.out, 'a') as f:
            for (c, when), x in tests.items():
                if c in held:
                    f.write(json.dumps(dict(kind=a.kind, flat=a.flat, truth=a.truth, part=a.part, excess=a.excess, damping=a.damping, steps=a.steps, parameters=sum(p.numel() for p in net.parameters()), collection=c, when=when,
                                            rows=len(x['f']), old=errors(x, 0), rule=errors(x, rule(x)), new=errors(x, net(x)))) + '\n')
    print(a.what, a.kind, a.fold if a.what == 'check' else a.seed, len(D), 'groups', round(time.time() - t), 's', flush=True)
