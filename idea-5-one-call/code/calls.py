"""Calls of a frozen foundation model for the training of the updater and for the comparison with calling the model again.

    python calls.py corpus    chronos-3-mini ../rows  --series FOLDER                            public series that are in no benchmark (corpora.py)
    python calls.py benchmark chronos-3-mini ../calls --context 2048 [--data ETTh1 ..]           test part: 200 calls per data set, and the model called again after
                                                                                                 1, 8, 24, 48, 72 and 95 readings
    python calls.py benchmark chronos-3-mini ../calls --context 2048 --part train --count 1500   training part, called again at two random ages
    python calls.py twice     chronos-3-mini ../calls --context 2048                             test part: a second question to the model, for two of the other ways in compare.py

Every file holds   q [n, 3, 192]  quantiles .1 .5 .9 of the 192 readings after the call      y [n, 192]  what was measured      past [n, 96]  the last readings before the call
                   ages [n, A], teach [n, A, 96]  medians when the model is called again     gamma [n, 2, 5]  mean squared changes before the call
"""
import argparse
import os
import time

import numpy as np

import corpora
from benchmark import data, training_end
from compare import DATA
from models import Model
from updater import W

H, AGES = 96, (1, 8, 24, 48, 72, 95)


def rows_of(fm, contexts, future, ages, L):
    """contexts: everything known at the call, a list;  future [n, 192];  ages [n, A]"""
    q = fm.quantiles([c[-L:] for c in contexts], W + H)
    teach = np.stack([fm.quantiles([np.concatenate([c, f[:k]])[-L:] for c, f, k in zip(contexts, future, ages[:, j])], H)[:, 1] for j in range(ages.shape[1])], 1)
    gamma = np.stack([np.stack([[np.nanmean((c[-m:][k:] - c[-m:][:-k]) ** 2) / 2 for k in (1, 2, 4, 8, 16)] for m in (96, 1024)]) for c in contexts])
    return {k: v.astype('float32') for k, v in dict(q=q, y=future, past=np.stack([c[-96:] for c in contexts]), teach=teach, gamma=gamma).items()} | dict(ages=ages)


def two_ages(n, rng):
    return np.stack([rng.integers(1, W // 4 + 1, n), rng.integers(W // 4 + 1, W + 1, n)], 1)


def from_corpus(series, count, L=2048, seed=0):
    """random places of random series, standardized with their own past; gaps, constant and nearly discrete stretches are left out"""
    rng, out = np.random.default_rng(seed), []
    series = [s for s in series if len(s) >= 400 + W + H]
    for _ in range(60 * count * bool(series)):
        s = series[rng.integers(len(series))]
        o = int(rng.integers(400, len(s) - W - H + 1))
        c, f = s[max(0, o - L):o], s[o:o + W + H]
        known = c[np.isfinite(c)]
        if (len(known) >= .8 * len(c) and np.isfinite(f).all() and np.isfinite(c[-96:]).all() and known.std() > 1e-6
                and min(len(np.unique(c[-96:])), len(np.unique(f))) >= 8):
            out.append(((c - known.mean()) / known.std(), (f - known.mean()) / known.std()))
        if len(out) == count:
            break
    return out


def from_benchmark(name, part, count, L, series=32, most=1200):
    """test: `count` out of at most `most` evenly spaced calls;  train: random calls in the training part  -> contexts, future, (first reading, series)"""
    x, first, end = data(name)
    rng, n = np.random.default_rng(0), x.shape[1]
    chosen = np.arange(n) if n <= series else np.sort(rng.choice(n, series, replace=False))
    if part == 'train':
        stop = training_end(name, len(x))
        start = 2048 if stop > 2048 + 1500 else stop // 2
        P = [(int(rng.integers(start, stop - W - H)), int(rng.choice(chosen))) for _ in range(count)]
    else:
        o = np.arange(first, end - W - H + 1, W)
        if len(o) * len(chosen) > most:
            o = o[np.linspace(0, len(o) - 1, max(4, most // len(chosen))).round().astype(int)]
        P = [(int(a), int(c)) for a in o for c in chosen]
        P = [P[i] for i in np.sort(np.random.default_rng(0).choice(len(P), min(count, len(P)), replace=False))]
    return [x[max(0, o - L):o, c] for o, c in P], np.stack([x[o:o + W + H, c] for o, c in P]), np.array(P)


def second(fm, name, count, L):
    """quantiles of the forecast of the first differences [n, 3, 192], and the correlation of neighbouring readings in the history [n], for the same calls as from_benchmark"""
    contexts = from_benchmark(name, 'test', count, L + 1)[0]
    c = [v[-L:] - v[-L:].mean() for v in contexts]
    return dict(differences=fm.quantiles([np.diff(v) for v in contexts], W + H), lag1=np.array([(v[1:] * v[:-1]).mean() / (v * v).mean() for v in c], 'float32'))


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('what', choices=('corpus', 'benchmark', 'twice'))
    a.add_argument('model')
    a.add_argument('out')
    a.add_argument('--series', help='folder of corpora.py')
    a.add_argument('--context', type=int, default=2048)
    a.add_argument('--part', default='test')
    a.add_argument('--count', type=int)
    a.add_argument('--data', nargs='*')
    a = a.parse_args()
    fm = Model(a.model)
    os.makedirs(a.out, exist_ok=True)
    for name in a.data or (corpora.NAMES if a.what == 'corpus' else DATA):
        t, rng = time.time(), np.random.default_rng(1)
        if a.what == 'twice':
            np.savez_compressed(f'{a.out}/{a.model}_{a.context}_{name}_twice.npz', **second(fm, name, a.count or 200, a.context))
            print(name, 'second question', round(time.time() - t), 's', flush=True)
            continue
        if a.what == 'corpus':
            R = from_corpus(corpora.series(a.series, name), a.count or corpora.ROWS.get(name, 400))
            path, (contexts, future) = f'{a.out}/{name}.npz', (list(v) for v in zip(*R))
            ages, more = two_ages(len(R), rng), {}
        else:
            contexts, future, pairs = from_benchmark(name, a.part, a.count or 200, a.context)
            path, more = f'{a.out}/{a.model}_{a.context}_{name}_{a.part}.npz', dict(pairs=pairs)
            ages = two_ages(len(contexts), rng) if a.part == 'train' else np.tile(AGES, (len(contexts), 1))
        np.savez_compressed(path, **rows_of(fm, contexts, np.stack(future), ages, a.context), **more)
        print(name, len(contexts), 'rows', round(time.time() - t), 's', flush=True)
