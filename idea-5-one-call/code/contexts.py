"""Absolute errors on the same windows: one call with a long history and updates, against calling again at every reading with a short history or with a smaller model.

    python contexts.py ../calls ../updater.npz --models chronos-3-tiny_2048 chronos-3-mini_2048 chronos-3-mini_8192 --out ../results/absolute.jsonl
    python contexts.py ../calls ../updater.npz --models chronos-3-tiny_2048 chronos-3-mini_2048 [all other models] --out ../results/same_windows.jsonl

Only windows count for which the calls of all these models were repeated (rows of calls.py).
"""
import argparse
import json

import numpy as np
import torch

from compare import DATA, rows, score
from train import load


def matched(folder, models, data):
    """{model: rows}, the same windows in the same order"""
    places = {m: {tuple(p): i for i, p in enumerate(np.load(f'{folder}/{m}_{data}_test.npz')['pairs'].tolist())} for m in models}
    common = [p for p in places[models[0]] if all(p in places[m] for m in models)]
    X = {}
    for m in models:
        x, i = rows(folder, m, data), torch.tensor([places[m][p] for p in common])
        X[m] = {k: v[i] if len(v) == len(places[m]) else v for k, v in x.items()}
        assert torch.allclose(X[m]['truth'], X[models[0]]['truth'])
    return X


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('calls')
    a.add_argument('updater')
    a.add_argument('--models', nargs='+', default=['chronos-3-tiny_2048', 'chronos-3-mini_2048', 'chronos-3-mini_8192'])
    a.add_argument('--out', required=True)
    a = a.parse_args()
    torch.set_num_threads(1)
    net = load(a.updater)
    with open(a.out, 'w') as out:
        for data in DATA:
            X = matched(a.calls, a.models, data)
            ok = torch.isfinite(sum(x['teacher'] for x in X.values())).all(-1, keepdim=True).all(-2, keepdim=True)
            for model, x in X.items():
                x['teacher'] = torch.where(ok, x['teacher'], torch.nan)
                with torch.no_grad():
                    F = {'old': x['old'], 'ours': x['old'] + net(x), 'again': x['teacher']}
                for m, f in F.items():
                    s = score(x, f)
                    out.write(json.dumps(dict(model=model, method=m, data=data, rows=int(ok.sum()), **{h: s[h] for h in ('12', '96', '12 by age', '96 by age')})) + '\n')
