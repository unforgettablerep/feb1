"""The interval: is it still right after the update?  A third of the rows of calls.py; the foundation model is called again with all three quantiles.

    python band.py chronos-3-mini 2048 ../calls ../updater.npz --out ../results/band.jsonl

One line per data set and method: share of the readings inside the quantiles .1 and .9 (should be .80) and mean quantile loss at .1, .5 and .9, next 12 and next 96 readings.
"""
import argparse
import json

import numpy as np
import torch

from benchmark import data
from compare import DATA, H, rows
from train import load
from updater import narrowed


def quantile_loss(q, y):
    return sum(torch.maximum(t * (y - q[i]), (t - 1) * (y - q[i])) for i, t in enumerate((.1, .5, .9))) / 3


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('model')
    a.add_argument('context', type=int)
    a.add_argument('calls')
    a.add_argument('updater')
    a.add_argument('--every', type=int, default=3)
    a.add_argument('--out')
    a = a.parse_args()
    from models import Model
    torch.set_num_threads(1)
    fm, net, table = Model(a.model), load(a.updater), {}
    for name in DATA:
        x, c, full = rows(a.calls, f'{a.model}_{a.context}', name), np.load(f'{a.calls}/{a.model}_{a.context}_{name}_test.npz'), data(name)[0]
        pick = np.arange(0, len(c['q']), a.every)
        x, pairs, ages, q = {k: v[pick] for k, v in x.items()}, c['pairs'][pick], c['ages'][pick], torch.from_numpy(c['q'][pick])
        contexts = [full[max(0, o + k - a.context):o + k, s] for (o, s), A in zip(pairs, ages) for k in A]
        again = torch.from_numpy(fm.quantiles(contexts, H)).view(len(pick), -1, 3, H).permute(2, 0, 1, 3)
        n, lead = torch.arange(len(pick))[:, None, None], x['lead']
        old = torch.stack([q[:, i][n, lead] for i in range(3)])
        with torch.no_grad():
            new = x['old'] + net(x)
        F = dict(old=old, shifted=new + old - old[1], ours=new + (old - old[1]) * narrowed(x), again=again)
        for m, f in F.items():
            inside, loss = (x['truth'] >= f[0]) & (x['truth'] <= f[2]), quantile_loss(f, x['truth'])
            r = {str(h): [float(inside[..., :h].float().mean()), float(loss[..., :h].mean())] for h in (12, H)}
            table.setdefault(m, []).append([*r['12'], *r['96']])
            if a.out:
                with open(a.out, 'a') as out:
                    out.write(json.dumps(dict(model=f'{a.model}_{a.context}', data=name, method=m, rows=len(pick)) | r) + '\n')
        print(name, '; '.join(f'{m} {100 * v[-1][0]:.0f} % {v[-1][1]:.4f} | {100 * v[-1][2]:.0f} % {v[-1][3]:.4f}' for m, v in table.items()), flush=True)
    base = np.array(table['again'])
    for m, v in table.items():
        v = np.array(v)
        print(f'{m:8s} next 12: {100 * v[:, 0].mean():.0f} % inside, loss {100 * (v[:, 1] / base[:, 1] - 1).mean():+.1f} % against calling again; next 96: {100 * v[:, 2].mean():.0f} %, {100 * (v[:, 3] / base[:, 3] - 1).mean():+.1f} %')
