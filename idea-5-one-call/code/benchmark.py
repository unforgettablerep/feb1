"""The complete standard test parts, every window, with ONE call of the foundation model per 96 readings and series.

    python benchmark.py call  chronos-3-mini 8192 ETTh1 ../full [--shard 0/4]       saves median and quantiles .1, .9 for the next 96 + 720 readings (PEMS: 96 + 96)
    python benchmark.py score ../full/chronos-3-mini_8192 ETTh1 ../updater.npz --out ../results/benchmark.jsonl [--jobs 4]

A window that starts k readings after a call (k = 0 .. 95) gets the forecast of that call, corrected with these k readings and with nothing else.
Splits and scaling are the usual ones; the data interface is that of https://github.com/unforgettablerep/t-mamba (environment variables TMAMBA and TS_DATA).
"""
import argparse
import glob
import json
import multiprocessing
import os
import sys
import time

import numpy as np
import torch

from train import load
from updater import W, prepare, rule

LONG, SHORT = (96, 192, 336, 720), (12, 24, 48, 96)


def horizons(name):
    return SHORT if name.startswith('PEMS') else LONG


def data(name):
    """-> standardized readings [time, series], first and last + 1 index of the test part"""
    sys.path.insert(0, os.environ.get('TMAMBA', '../../../t-mamba'))
    from tmamba.data import load as read
    d = read(name, os.environ.get('TS_DATA', './dataset'), 96, 96)
    return d.x.numpy(), d.starts['test'][0] + 96, len(d.x)


def training_end(name, n):
    """end of the training part in the usual splits"""
    sys.path.insert(0, os.environ.get('TMAMBA', '../../../t-mamba'))
    from tmamba.data import splits
    return splits(name, n)[0]


def call(a):
    from models import Model
    x, first, end = data(a.data)
    shard, shards = map(int, a.shard.split('/'))
    origins = np.arange(first, end - horizons(a.data)[0] + 1, W)[shard::shards]
    fm, T, t = Model(a.model), W + horizons(a.data)[-1], time.time()
    q = np.stack([fm.quantiles([x[max(0, o - a.context):o, c] for c in range(x.shape[1])], T) for o in origins])
    os.makedirs(a.folder, exist_ok=True)
    np.savez(f'{a.folder}/{a.model}_{a.context}_{a.data}_{shard}.npz', q=q, origin=origins)
    print(a.data, a.shard, len(origins), 'calls for', x.shape[1], 'series', round(time.time() - t), 's', flush=True)


def changes(h):
    return np.stack([np.stack([((g[k:] - g[:-k]) ** 2).mean(0) / 2 for k in (1, 2, 4, 8, 16)], -1) for g in (h[-96:], h[-1024:])], 1)


@torch.no_grad()
def errors(a, job, chunk=48):
    """sums of the errors over every `jobs`-th call"""
    torch.set_num_threads(1)
    x, first, end = data(a.data)
    Z = [np.load(f) for f in glob.glob(f'{a.calls}_{a.data}_[0-9]*.npz')]
    assert Z, f'no calls found: {a.calls}_{a.data}_*.npz'
    origin = np.concatenate([z['origin'] for z in Z])
    order = origin.argsort()
    origin, q = origin[order], np.concatenate([z['q'] for z in Z])[order]
    assert (np.diff(origin) == W).all() and origin[0] == first and origin[-1] + 2 * W > end - horizons(a.data)[0], 'calls are missing'
    hs, H = horizons(a.data), horizons(a.data)[-1]
    nets = {'ours': load(a.updater)} | {k: load(p) for k, p in (m.split('=') for m in a.more)}
    names = ['old', 'rule', *nets]
    E = {m: {h: np.zeros(3) for h in hs} for m in names}
    by_age = {m: np.zeros((W, 3)) for m in names}                                              # longest short horizon (96), by the age of the forecast
    later = np.concatenate([x, np.full((W + H, x.shape[1]), np.nan, 'float32')])
    for o, f in zip(origin[job::a.jobs], q[job::a.jobs]):
        start = o + np.arange(W)                                                               # first reading of the window
        for c in range(0, x.shape[1], chunk):
            y, past = torch.from_numpy(later[o:o + W + H, c:c + chunk].T.copy()), x[max(0, o - 1024):o, c:c + chunk]
            n = len(y)
            p = prepare(*torch.from_numpy(f[c:c + chunk]).unbind(1), torch.from_numpy(past[-96:].T.copy()), y, torch.from_numpy(changes(past)),
                        torch.arange(1, W).expand(n, -1), H)
            truth, old = y.unfold(1, H, 1)[:, :W], torch.from_numpy(f[c:c + chunk, 1]).unfold(1, H, 1)[:, :W]
            for m in names:
                add = {'old': lambda: torch.zeros_like(p['old']), 'rule': lambda: rule(p)}.get(m, lambda: nets[m](p))()
                e = old - truth
                e[:, 1:] += add
                e1, e2 = e.abs().cumsum(-1), e.square().cumsum(-1)
                for h in hs:
                    ok = torch.from_numpy(start + h <= end)
                    E[m][h] += (e2[:, ok, h - 1].double().sum().item(), e1[:, ok, h - 1].double().sum().item(), int(ok.sum()) * n * h)
                    if h == 96:
                        by_age[m][ok] += np.stack([e2[:, ok, h - 1].double().sum(0), e1[:, ok, h - 1].double().sum(0), np.full(int(ok.sum()), n * h)], 1)
    return E, by_age, x.shape[1]


def score(a):
    with multiprocessing.Pool(a.jobs) as pool:
        parts = pool.starmap(errors, [(a, j) for j in range(a.jobs)])
    hs, names, series = horizons(a.data), list(parts[0][0]), parts[0][2]
    E = {m: {h: sum(p[0][m][h] for p in parts) for h in hs} for m in names}
    by_age = {m: sum(p[1][m] for p in parts) for m in names}
    for h in hs:
        for m in names:
            r = dict(calls=os.path.basename(a.calls), data=a.data, H=h, method=m, mse=E[m][h][0] / E[m][h][2], mae=E[m][h][1] / E[m][h][2], windows=int(E[m][h][2] / h / series))
            if h == 96:
                r['by_age'] = (by_age[m][:, :2] / by_age[m][:, 2:]).round(5).tolist()
            if a.out:
                with open(a.out, 'a') as out:
                    out.write(json.dumps(r) + '\n')
        print(a.data, h, ' | '.join(f'{m} {E[m][h][0] / E[m][h][2]:.3f}/{E[m][h][1] / E[m][h][2]:.3f}' for m in names), r['windows'], 'windows', flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest='what', required=True)
    p = sub.add_parser('call')
    p.add_argument('model')
    p.add_argument('context', type=int)
    p.add_argument('data')
    p.add_argument('folder')
    p.add_argument('--shard', default='0/1')
    p = sub.add_parser('score')
    p.add_argument('calls')
    p.add_argument('data')
    p.add_argument('updater')
    p.add_argument('--more', nargs='*', default=[])
    p.add_argument('--jobs', type=int, default=1, help='processes')
    p.add_argument('--out')
    a = a.parse_args()
    torch.set_num_threads(1)
    call(a) if a.what == 'call' else score(a)
