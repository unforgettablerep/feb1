"""What happens to a trained code in use.  Needs the codes that `benchmark.py --save` has written; nothing is trained again.

    python deployment.py Weather 96 --weights .../weights --packets .../packets --out ../results/deployment.jsonl

lost        every sensor reports every 24 steps and every report is lost with probability p, independently.
              readings   the last 24 readings are sent (48 bytes with 16 bits each).  A lost report leaves a hole in the window until it has moved out of it.
                         The hole is filled with straight lines, with the usual values of these hours, or with the conditional mean of ../../idea-3-repair-the-input
              packet     the 11 bytes of this folder.  A missing packet is replaced by the last one that arrived, aged, and corrected by what the packets of the
                         other sensors say (class Missing).  The next packet that arrives makes up for everything
mixed       a share of the sensors sends packets, the others send all their readings
cut         packets of 176 bits of which only the first bits are used, against packets that were made for this length
eight_bits  the weights of the readouts are rounded to 8 bits
exchange    the forecaster in the cloud is exchanged for another one, the code stays as it was trained for the first one
example     one window of one sensor for the figure: the typical case, in the middle of all windows and sensors by error and by change of the error
"""
import argparse
import os
import sys

import numpy as np
import torch

from benchmark import Task, options, write
from packet import WIDTHS, Cloud

MOST = 4                                                                  # a packet older than four reports is not used


def straight(z):
    """z [B, L, C] with nan -> straight lines between what is known, flat at the ends, 0 if nothing is known"""
    B, L, C = z.shape
    known, t = ~torch.isnan(z), torch.arange(L)[None, :, None].expand(B, L, C)
    left, right = torch.where(known, t, -1).cummax(1).values, torch.where(known, t, L).flip(1).cummin(1).values.flip(1)
    v, share = torch.nan_to_num(z), ((t - left) / (right - left).clamp(min=1)).clamp(0, 1)
    a, b = v.gather(1, left.clamp(min=0)), v.gather(1, right.clamp(max=L - 1))
    a, b = torch.where(left < 0, b, a), torch.where(right >= L, a, b)
    return torch.where(known, v, torch.where((left < 0) & (right >= L), torch.zeros_like(v), a + share * (b - a)))


class Missing:
    """What the cloud does for a packet that has not arrived.  It ages the last packet of this sensor that did arrive, with a matrix per age that all sensors
    share, and adds what the packets that did arrive say: by how much were THEY different from their aged predecessors?  How much of this carries over to the
    missing sensor is one number per pair of sensors, from the training part"""

    def __init__(self, task, packet, budget, every, rng, ridge=1e-3, shrink=.3):
        self.packet, self.sensors, self.budget, self.every = packet, task.sensors, budget, every
        starts = task.starts[task.starts > MOST * every + 64]
        some = np.sort(rng.choice(starts, min(len(starts) // 2, max(200, 60000 // task.C)), replace=False))
        new, self.matrices = self.latents(some).double(), []
        for a in range(1, MOST + 1):
            old = self.latents(some - a * every).double()
            g = torch.einsum('bck,bcl->kl', old, old)
            self.matrices.append(torch.linalg.solve(g + ridge * torch.diag(g.diagonal()), torch.einsum('bck,bcl->kl', old, new)).float())
            if a == 1:
                e = (new - old @ self.matrices[0].double()) * 2. ** (packet.gain - packet.gain.max()).double()       # weighted as it matters for the forecast
                size = e.square().mean((0, 2)).sqrt()
                R = torch.einsum('bck,bdk->cd', e / size[:, None], e / size[:, None]) / (len(e) * e.shape[2])
                R = R / (R.diagonal()[:, None] * R.diagonal()).sqrt()
                self.R, self.size = ((1 - shrink) * R + shrink * torch.eye(len(R))).float(), size.float()[:, None]

    def latents(self, first):
        return self.packet.latents(*self.sensors.read(first)).detach()

    def fill(self, first, gone):
        """gone [B, C, MOST + 1]: is the report of 0, 1, ... periods ago lost?  -> what the cloud uses instead of the packets [B, C, k]"""
        gone = torch.from_numpy(gone)
        before = gone[..., 1:].clone()
        before[..., -1] = False
        age, now = before.int().argmin(-1), self.packet.send(self.latents(first), self.budget)
        aged = torch.zeros_like(now)
        for a in range(MOST):
            if (age == a).any():
                aged = torch.where((age == a)[..., None], self.packet.send(self.latents(np.asarray(first) - (a + 1) * self.every), self.budget) @ self.matrices[a], aged)
        q, new = torch.where(gone[..., :1], aged, now), (now - aged) / self.size
        for b in range(len(q)):
            lost, here = gone[b, :, 0], ~gone[b, :, 0]
            if lost.any() and here.any():
                q[b, lost] += self.size[lost] * (self.R[lost][:, here] @ torch.linalg.solve(self.R[here][:, here], new[b, here]))
        return q


def lost(task, packet, budget, every=24, losses=(0., .1, .3, .5)):
    sys.path.insert(0, os.environ.get('TMAMBA', '../../../t-mamba'))
    from tmamba.repair import Repair
    s, L, C = task.sensors, task.L, task.C
    missing, repair = Missing(task, packet, budget, every, np.random.default_rng(0)), Repair(L, C)
    d = task.series
    week = 7 * task.day if task.day > 1 else 1
    table = torch.stack([s.usual[int(np.flatnonzero(d.clock.numpy() % week == w)[0])] for w in range(week)])
    usual = lambda clock: table[clock % week]
    end = d.n_train + (d.starts['val'][-1] - d.starts['val'][0])
    repair.identify(d.x[: d.n_train], d.clock[: d.n_train], usual, later=(d.x[d.n_train:end], d.clock[d.n_train:end]))
    parts = {p: v[v > max(MOST * every, L)] for p, v in task.parts.items()}
    rows = []
    for p in losses:
        draw, memory = np.random.default_rng(1), {}

        def gone(first):                                                  # [B, C, MOST + 1]: is the report of 0, 1, ... periods ago lost?
            return np.stack([memory.setdefault(int(i), draw.random((C, MOST + 1)) < p) for i in first])

        def holes(first):                                                 # [B, L, C]
            return torch.from_numpy(gone(first)[:, :, : L // every]).flip(-1).repeat_interleave(every, -1).transpose(1, 2)

        def lines(first):
            return task.cloud.forecaster(straight(torch.where(holes(first), torch.nan, task.windows(first))), d.clock[torch.as_tensor(first)])

        def hours(first):
            past = s.window(first)
            return task.cloud.forecaster(straight(torch.where(holes(first), torch.nan, s.z[past])) + s.usual[past], d.clock[torch.as_tensor(first)])

        def mean(first):                                                  # the steps before the window arrive as well or are lost as well
            t = torch.as_tensor(first)[:, None] - L + torch.arange(2 * L)
            seen = ~torch.cat([holes(first).flip(1), holes(first)], 1)
            return task.cloud.forecaster(repair(d.x[t], d.clock[t[:, 0]], seen, usual), d.clock[torch.as_tensor(first)])

        def packets(first):
            return task.cloud.forecast(packet, first, budget, missing.fill(first, gone(first)))
        ways = dict(lines=lines, hours=hours, mean=mean, packet=packets)
        rows.append(dict(what='lost', budget=budget, every=every, loss=p, **{k: {n: task.score(f, v).round(5).tolist() for n, v in parts.items()} for k, f in ways.items()}))
    return rows


def mixed(task, packet, budget, shares=(0., .25, .5, .75, 1.)):
    s, rows = task.sensors, []
    order = np.random.default_rng(0).permutation(task.C)
    for share in shares:
        small = torch.zeros(task.C, dtype=torch.bool)
        small[order[: round(share * task.C)]] = True

        def forecast(first):
            past, future = s.window(first), torch.as_tensor(first)[:, None] + s.L + torch.arange(task.H)
            window, correction = packet.decode(packet.send(packet.latents(*s.read(first)), budget), s.ease[past], s.time[future])
            window = torch.where(small, s.usual[past] + window, task.windows(first))
            return task.cloud.forecaster(window, task.cloud.clock[torch.as_tensor(first)]) + correction * s.aim[future] * small
        rows.append(dict(what='mixed', budget=budget, share=share, packet={p: task.score(forecast, p).round(5).tolist() for p in task.parts}))
    return rows


def cut(task, packet, long=176, budgets=(16, 24, 32, 48, 64, 88, 128, 176)):
    b, rows = packet.bits(long), []
    for budget in budgets:
        few = packet.bits(budget)

        def forecast(first):
            width, cells = packet.rounded(packet.latents(*task.sensors.read(first)), b)
            return task.cloud.forecast(packet, first, budget, packet.received(width, torch.floor(cells / 2 ** (b - few)), few))
        rows.append(dict(what='cut', budget=budget, long=long, cut={p: task.score(forecast, p).round(5).tolist() for p in task.parts}, packet=task.test(packet, budget)))
    return rows


def eight_bits(task, packet, budgets=(32, 88)):
    exact, rows = packet.E.detach().clone(), []
    for budget in budgets:
        plain = task.test(packet, budget)
        with torch.no_grad():
            unit = exact.abs().max(0).values / 127
            packet.E.copy_((exact / unit).round() * unit)
        rows.append(dict(what='eight_bits', budget=budget, packet=plain, rounded=task.test(packet, budget)))
        with torch.no_grad():
            packet.E.copy_(exact)
    return rows


def exchange(task, packet, a, kinds=('iTransformer', 'PatchTST', 'DLinear'), budgets=(32, 88)):
    from forecasters import forecaster
    rows = []
    for kind in kinds:
        net = forecaster(kind, task.series, a.data, a.small)
        cloud, clock = Cloud(net, task.sensors, task.series.clock, a.H), task.cloud.clock
        whole = {p: task.score(lambda s: net(task.windows(s), clock[torch.as_tensor(s)]), p).round(5).tolist() for p in task.parts}
        for budget in budgets:
            rows.append(dict(what='exchange', budget=budget, to=kind, whole=whole, packet={p: task.score(lambda s: cloud.forecast(packet, s, budget), p).round(5).tolist() for p in task.parts}))
    return rows


def example(task, packet, budget):
    starts, pair = task.parts['test'][::4], []
    for first in np.array_split(starts, max(1, len(starts) * task.C * task.H // 3000000 + 1)):
        y = task.targets(first)
        whole = task.cloud.forecaster(task.windows(first), task.cloud.clock[torch.as_tensor(first)])
        pair.append(torch.stack([((f - y) ** 2).mean(1) for f in (whole, task.cloud.forecast(packet, first, budget))]))
    a, b = torch.cat(pair, 1).log()
    place = lambda v: v.flatten().argsort().argsort().view_as(v) / v.numel() - .5           # rank among all windows and sensors, 0 in the middle
    i, c = divmod(int((place(a).abs() + place(b - a).abs()).argmin()), task.C)
    first, s = starts[i: i + 1], task.sensors
    past, future = s.window(first), torch.as_tensor(first)[:, None] + s.L + torch.arange(task.H)
    b = packet.bits(budget)
    width, cells = packet.rounded(packet.latents(*s.read(first)), b)
    window, correction = packet.decode(packet.received(width, cells, b), s.ease[past], s.time[future])
    row = lambda v: [round(float(x), 4) for x in v[0, :, c]]
    return [dict(what='example', budget=budget, sensor=c, first=int(first[0]), readings=row(task.windows(first)), surrogate=row(s.usual[past] + window), truth=row(task.targets(first)),
                 whole=row(task.cloud.forecaster(task.windows(first), task.cloud.clock[torch.as_tensor(first)])), packet=row(task.cloud.forecast(packet, first, budget)),
                 correction=row(correction * s.aim[future]), bits=b.int().tolist(), width=int(width[0, c]), cells=cells[0, c].int().tolist(), order=packet.order(budget))]


def main():
    parser = options(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument('--packets', default='packets')
    parser.add_argument('--small', default='small', help='folder for the weights of the small forecasters')
    parser.add_argument('--budget', type=int, default=88)
    parser.add_argument('--what', nargs='+', default=['lost', 'mixed', 'cut', 'eight_bits'])
    a = parser.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_flush_denormal(True)
    task = Task(a.data, a.H, a.forecaster, a.weights, whole_test=a.whole_test)
    packet = task.saved(os.path.join(a.packets, f'packet_{a.forecaster}_{a.data}_{a.H}_{a.seed}.pt'))
    for p in packet.parameters():
        p.requires_grad_(False)
    complete = {p: e.round(5).tolist() for p, e in task.complete.items()}
    jobs = dict(lost=lambda: lost(task, packet, a.budget), mixed=lambda: mixed(task, packet, a.budget), cut=lambda: cut(task, packet),
                eight_bits=lambda: eight_bits(task, packet), exchange=lambda: exchange(task, packet, a), example=lambda: example(task, packet, a.budget))
    for what in a.what:
        for row in jobs[what]():
            write(a.out, data=a.data, H=a.H, forecaster=a.forecaster, seed=a.seed, complete=complete, **row)


if __name__ == '__main__':
    main()
