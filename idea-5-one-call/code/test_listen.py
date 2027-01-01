"""The numpy version for deployment (listen.py) against the training version (updater.py), on saved calls.

    python test_listen.py ../updater.npz ../calls/chronos-3-mini_2048_ETTm1_test.npz ..
"""
import sys
import time

import numpy as np
import torch

import updater
from listen import Listener
from train import load

if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)                  # both versions in double precision: what is left of a fan can be a small difference of large numbers
    weights, files = sys.argv[1], sys.argv[2:]
    net, one, worst = load(weights).double(), Listener(weights), 0.
    rng = np.random.default_rng(0)
    for path in files:
        c = np.load(path)
        rows = np.linspace(0, len(c['q']) - 1, 12).astype(int)
        # the saved calls keep 96 readings before the call; a random walk stands in for the 1024 that the roughness needs, the same one for both versions
        history = np.concatenate([c['past'][rows][:, :1] + np.cumsum(rng.normal(0, .1, (len(rows), 928)), 1)[:, ::-1], c['past'][rows]], 1).astype('float64')
        q, y = torch.from_numpy(c['q'][rows]).double(), c['y'][rows].astype('float64')
        rough = np.stack([np.stack([((h[:, k:] - h[:, :-k]) ** 2).mean(1) / 2 for k in (1, 2, 4, 8, 16)], -1) for h in (history[:, -96:], history)], 1)
        with torch.no_grad():
            x = updater.prepare(q[:, 0], q[:, 1], q[:, 2], torch.from_numpy(history[:, -96:]), torch.from_numpy(y), torch.from_numpy(rough), torch.arange(1, 97).expand(len(rows), -1), 96)
            median, lead = x['old'] + net(x), x['lead'].flatten(1)
            there = torch.stack([median + (q[:, j] - q[:, 1]).gather(1, lead).view_as(median) * updater.narrowed(x) for j in range(3)], 2).numpy()
        spent = 0.
        for i in range(len(rows)):
            one.start(*c['q'][rows[i]], history[i])
            t = time.perf_counter()
            here = [one.hear(v) for v in y[i, :96]]
            spent += time.perf_counter() - t
            worst = max(worst, *(float(abs(a - b[:, :a.shape[1]]).max()) for a, b in zip(here, there[i])))
        print(path.split('/')[-1], f'{1e6 * spent / len(rows) / 96:.0f} microseconds per reading, largest difference so far {worst:.1e}')
    assert worst < 1e-5                                    # the series have standard deviation 1
