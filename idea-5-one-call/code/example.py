"""Saves one call for the first figure.      python example.py ../calls/chronos-3-mini_2048_Weather_test.npz ../updater.npz --age 48 --out ../results/example.jsonl

The row: the forecast after `age` readings is off more than in 90 % of the rows (error of the old forecast against calling again), and the updater does as well as it usually does.
"""
import argparse
import json
import os

import numpy as np
import torch

from calls import AGES
from compare import H, rows
from train import load
from updater import narrowed

if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('calls')
    a.add_argument('updater')
    a.add_argument('--age', type=int, default=48)
    a.add_argument('--out', required=True)
    a = a.parse_args()
    folder, name = os.path.split(a.calls)
    model, data = name.rsplit('_', 2)[0], name.rsplit('_', 2)[1]
    x, c, j, net = rows(folder, model, data), np.load(a.calls), AGES.index(a.age), load(a.updater)
    with torch.no_grad():
        new = x['old'] + net(x)

    def error(f):
        return (f - x['truth'])[:, j].abs().mean(-1).numpy()
    o, u, r = error(x['old']), error(new), error(x['teacher'])
    off, left = np.log(o / r), np.log(u / r)
    i = int(np.argmin(((off - np.quantile(off, .9)) / off.std()) ** 2 + ((left - np.median(left)) / left.std()) ** 2))
    q, lead = c['q'][i], x['lead'][i, j].numpy()
    fan = (q - q[1])[:, lead] * narrowed(x)[i, j].numpy()
    line = dict(model=model, data=data, row=i, call=c['pairs'][i].tolist(), age=a.age, past=c['past'][i].tolist(), old=q.tolist(), y=c['y'][i].tolist(), ours=(new[i, j].numpy() + fan).tolist(),
                again=c['teach'][i, j].tolist(), sd=x['sd'][i].tolist(), errors=dict(old=float(o[i]), ours=float(u[i]), again=float(r[i])), rows=len(o))
    with open(a.out, 'w') as f:
        f.write(json.dumps(line) + '\n')
    print(data, 'row', i, line['errors'])
