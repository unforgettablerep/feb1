"""One data set and one horizon: trains the code of the packets for a frozen forecaster and tests it with several budgets.

    TMAMBA=.../t-mamba TS_DATA=.../dataset python benchmark.py ETTm1 96 --weights .../weights --out ../results/benchmark.jsonl

The same settings for every data set and horizon.  Decided on the validation part: how far the trained code goes back to its start (step_back).
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from forecasters import data, forecaster
from packet import Cloud, Packet, Sensors, begin, step_back, train


class Task:
    """a data set, a horizon, a frozen forecaster, and what the sensors know"""

    def __init__(self, name, H, kind='T-Mamba', weights='weights', window_only=False, whole_test=False, seed=0):
        self.name, self.H, self.series = name, H, data(name, H)
        d = self.series
        self.C, self.day, self.L = d.n_vars, d.day_len, d.seq_len
        self.sensors = Sensors(d.x.numpy(), d.clock.numpy(), d.day_len, d.n_train)
        if window_only:                                                   # the sensors know nothing but the window that the forecaster would get
            self.sensors.state.zero_()
        self.cloud = Cloud(forecaster(kind, d, name, weights, seed), self.sensors, d.clock, H)
        train = d.starts['train']
        self.starts = train[train >= (min(14 * self.day, d.n_train // 8) if self.day > 1 else 64)]     # the running states need some time
        self.batch = int(min(32, max(4, 2048 // self.C)))
        val, test = d.starts['val'], d.starts['test']
        self.parts = dict(val=val[:: max(1, len(val) // max(150, 20000 // self.C // 7))],
                          test=test if whole_test else test[:: max(1, len(test) // max(300, 40000 // self.C // 7))])
        self.complete = {p: self.score(lambda s: self.cloud.forecaster(self.windows(s), self.cloud.clock[torch.as_tensor(s)]), p) for p in self.parts}

    def windows(self, first):
        return self.series.batch(first)[0]

    def targets(self, first):
        return self.series.batch(first)[1]

    @torch.no_grad()
    def score(self, forecast, part):
        """-> MSE, MAE of a function of the first steps of the windows"""
        total, n, starts = np.zeros(2), 0, self.parts[part] if isinstance(part, str) else part
        for first in np.array_split(starts, max(1, len(starts) * self.C * self.H // 3000000 + 1)):
            r = forecast(first) - self.targets(first)
            total, n = total + [r.square().sum().item(), r.abs().sum().item()], n + r.numel()
        return total / n

    def code(self, seed=0, k=40, k_slow=8, steps=1000, budgets=(16, 192), back=(32, 88), metric=None, loss=None, correction=True, frozen=True, **options):
        """-> trained packet, share of the training that the validation part wants to keep.  frozen=False: the forecaster is trained as well"""
        torch.manual_seed(seed)
        packet = begin(self.cloud, self.windows, self.starts, np.random.default_rng(seed), k, k_slow, metric, self.batch)
        packet.G.requires_grad_(correction)
        if not frozen:
            packet.forecaster = self.cloud.forecaster.requires_grad_(True)
        if not steps:
            return packet, 0.
        first = {n: p.detach().clone() for n, p in packet.named_parameters()}
        train(packet, self.cloud, self.targets, self.starts, steps, budgets, batch=self.batch, seed=seed, loss=loss, **options)
        last = {n: p.detach().clone() for n, p in packet.named_parameters()}
        if not back:
            return packet, 1.
        return packet, step_back(packet, first, last, lambda: np.mean([self.score(lambda s: self.cloud.forecast(packet, s, B), 'val') / self.complete['val'] - 1 for B in back]))[0]

    def saved(self, path):
        """a code that `benchmark.py --save` has written"""
        d = torch.load(path, map_location='cpu', weights_only=True)
        packet = Packet(d['E'], d['D'], d['scale'], d['gain'], d['G'].shape[1])
        packet.load_state_dict(d)
        return packet

    def test(self, packet, budget):
        return {p: self.score(lambda s: self.cloud.forecast(packet, s, budget), p).round(5).tolist() for p in self.parts}


def options(parser):
    parser.add_argument('data')
    parser.add_argument('H', type=int)
    parser.add_argument('--weights', default='weights')
    parser.add_argument('--forecaster', default='T-Mamba')
    parser.add_argument('--seed', type=int, default=0, help='of the code; the forecaster stays the same')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--whole_test', action='store_true', help='every window of the test part, not some hundred evenly spaced ones')
    parser.add_argument('--out', default='')
    return parser


def write(out, **row):
    text = json.dumps(row)
    print(text, flush=True)
    if out:
        with open(out, 'a') as f:
            f.write(text + '\n')


def main():
    parser = options(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument('--budgets', type=int, nargs='+', default=[16, 32, 64, 88, 128, 176])
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--window_only', action='store_true', help='the sensors know nothing but the 96 readings of the window')
    parser.add_argument('--label', default='packet')
    parser.add_argument('--save', default='', help='folder for the trained code: LABEL_FORECASTER_DATA_HORIZON_SEED.pt')
    a = parser.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_flush_denormal(True)
    start = time.time()
    task = Task(a.data, a.H, a.forecaster, a.weights, a.window_only, a.whole_test)
    packet, share = task.code(a.seed, steps=a.steps, k_slow=0 if a.window_only else 8)
    seconds = round(time.time() - start)
    if a.save:
        os.makedirs(a.save, exist_ok=True)
        torch.save(packet.state_dict(), os.path.join(a.save, f'{a.label}_{a.forecaster}_{a.data}_{a.H}_{a.seed}.pt'))
    for budget in a.budgets:
        write(a.out, data=a.data, H=a.H, forecaster=a.forecaster, code=a.label, seed=a.seed, budget=budget, share=share, complete={p: e.round(5).tolist() for p, e in task.complete.items()},
              packet=task.test(packet, budget), bits=packet.bits(budget).int().tolist(), windows=len(task.parts['test']), seconds=seconds)


if __name__ == '__main__':
    main()
