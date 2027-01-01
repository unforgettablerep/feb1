"""What happens to a trained code in use.  Needs the codes that `benchmark.py --save` has written; nothing is trained again.

    python deployment.py Weather 96 --weights .../weights --packets .../packets --out ../results/deployment.jsonl

lost        every sensor reports every 24 steps and every report is lost with probability p, independently.
              readings   the last 24 readings are sent (48 bytes with 16 bits each).  A lost report leaves a hole in the window until it has moved out of it.
                         The hole is filled with straight lines, with the usual values of these hours, or with the conditional mean of ../../idea-3-repair-the-input
              packet     the 11 bytes of this folder.  A missing packet is replaced by what the last packets that did arrive and the new packets of the other
                         sensors suggest (class Belief).  The next packet that arrives makes up for everything
bursts      the same, but losses come in series, four reports long on average
memory      no losses; every packet is read together with the last four ones of the same sensor (class Belief again).  Nothing changes at the sensor
mixed       a share of the sensors sends packets, the others send all their readings
cut         packets of 176 bits of which only the first bits are used, against packets that were made for this length
eight_bits  the weights of the readouts are rounded to 8 bits
exchange    the forecaster in the cloud is exchanged for another one.  The sensors stay as they are; the cloud does as well, or it trains its own part (surrogate
            window and correction) again for the new forecaster
example     one window of one sensor for the figure: the typical case, in the middle of all windows and sensors by error and by change of the error
"""
import argparse
import os
import sys

import numpy as np
import torch

from benchmark import Task, options, write
from packet import WIDTHS, Cloud, step_back, train

MOST, LAST = 4, 12                                                        # the cloud uses the packets of the last 4 reports, or if all were lost, the last one up to 12 reports old


def straight(z):
    """z [B, L, C] with nan -> straight lines between what is known, flat at the ends, 0 if nothing is known"""
    B, L, C = z.shape
    known, t = ~torch.isnan(z), torch.arange(L)[None, :, None].expand(B, L, C)
    left, right = torch.where(known, t, -1).cummax(1).values, torch.where(known, t, L).flip(1).cummin(1).values.flip(1)
    v, share = torch.nan_to_num(z), ((t - left) / (right - left).clamp(min=1)).clamp(0, 1)
    a, b = v.gather(1, left.clamp(min=0)), v.gather(1, right.clamp(max=L - 1))
    a, b = torch.where(left < 0, b, a), torch.where(right >= L, a, b)
    return torch.where(known, v, torch.where((left < 0) & (right >= L), torch.zeros_like(v), a + share * (b - a)))


class Belief:
    """What the cloud believes about the latents of a sensor before its packet arrives: the best linear estimate from those of its last packets that did arrive
    (one matrix per pattern of losses, shared by all sensors; one per age if nothing has arrived for longer).  Then
    a new packet      moves the estimate the further, the more bits a latent has: a Kalman update, with the covariance of what the older packets leave open
    a lost packet     is no update, but the cloud takes over what the packets of the other sensors brought as news.  How much of it carries over is one number per
                      pair of sensors, from the training part"""

    def __init__(self, task, packet, budget, every, rng, ridge=1e-3, shrink=.3):
        self.packet, self.sensors, self.budget, self.every = packet, task.sensors, budget, every
        b = packet.bits(budget).double()
        self.keep = (1 - 4. ** -b).clamp(min=1e-6)                       # received = keep x latent + noise, and nothing of a latent without bits
        noise, self.sent_at_all = torch.diag(4. ** -b / self.keep), (b > 0).float()
        starts = task.starts[task.starts > LAST * every + 64]
        some = np.sort(rng.choice(starts, min(len(starts) // 2, max(200, 60000 // task.C)), replace=False))
        new, old = self.latents(some).double(), self.older(some).double()
        products = lambda u, v: torch.einsum('bcp,bcq->pq', u, v) / (len(some) * task.C)
        xx, xy, yy, k = products(old, old), products(old, new), products(new, new), len(b)
        self.part, self.before, self.update = [], [], []

        def add(part, xx, xy):
            A = torch.linalg.solve(xx + ridge * torch.diag(xx.diagonal()) + 1e-6 * xx.diagonal().mean() * torch.eye(len(xx)).double(), xy) if len(xx) else xy
            P = yy - A.T @ xy                                             # what these packets leave open
            self.part.append(part)
            self.before.append(A.float())
            self.update.append(torch.linalg.solve(P + noise, P).float())  # transposed gain, for rows of latents
        for pattern in range(2 ** MOST):                                  # bit a - 1: the packet of a reports ago has arrived
            part = torch.tensor([pattern >> a & 1 for a in range(MOST)], dtype=torch.bool).repeat_interleave(k)
            add(part, xx[part][:, part], xy[part])
        self.all = len(self.before) - 1
        for a in range(MOST + 1, LAST + 1):                               # the last packet is a reports old
            one = self.received(some - a * every).double()
            add(None, products(one, one), products(one, new))
        e = self.news(self.received(some), old.float() @ self.before[self.all], self.all).double() * 2. ** (packet.gain - packet.gain.max()).double()       # weighted as it matters
        size = e.square().mean((0, 2)).sqrt()
        R = torch.einsum('bck,bdk->cd', e / size[:, None], e / size[:, None]) / (len(e) * k)
        R = R / (R.diagonal()[:, None] * R.diagonal()).sqrt()
        self.R, self.size = ((1 - shrink) * R + shrink * torch.eye(len(R))).float(), size.float()[:, None]

    def latents(self, first):
        return self.packet.latents(*self.sensors.read(first)).detach()

    def received(self, first):
        return self.packet.send(self.latents(first), self.budget)

    def older(self, first):
        return torch.cat([self.received(np.asarray(first) - a * self.every) for a in range(1, MOST + 1)], -1)

    def news(self, now, before, pattern):
        return (now / self.keep.float() - before) * self.sent_at_all @ self.update[pattern]

    @torch.no_grad()
    def latest(self, first, gone=None, fuse=False):
        """gone [B, C, LAST + 1]: is the report of 0, 1, ... periods ago lost?  -> what the cloud uses [B, C, k].  fuse: new packets are read together with the
        older ones, otherwise they are used as they are"""
        now, old = self.received(first), self.older(first)
        gone = torch.zeros(*now.shape[:2], LAST + 1, dtype=torch.bool) if gone is None else torch.from_numpy(gone)
        pattern, before, news = (~gone[..., 1: MOST + 1] * 2 ** torch.arange(MOST)).sum(-1), torch.zeros_like(now), torch.zeros_like(now)
        later = ~gone[..., MOST + 1:]
        pattern = torch.where((pattern == 0) & later.any(-1), self.all + 1 + later.int().argmax(-1), pattern)
        for i in pattern.unique().tolist():
            here = pattern == i
            if i > self.all:
                before[here] = self.received(np.asarray(first) - (MOST + i - self.all) * self.every)[here] @ self.before[i]
            else:
                before[here] = old[here][:, self.part[i]] @ self.before[i]
            news[here] = self.news(now[here], before[here], i)
        q, news = torch.where(gone[..., :1], before, before + news if fuse else now), news / self.size
        for b in range(len(q)):
            lost, here = gone[b, :, 0], ~gone[b, :, 0]
            if lost.any() and here.any():
                q[b, lost] += self.size[lost] * (self.R[lost][:, here] @ torch.linalg.solve(self.R[here][:, here], news[b, here]))
        return q


def lost(task, packet, budget, every=24, losses=(0., .1, .3, .5), run=None):
    """run: mean length of a series of lost reports, None: every report is lost or not on its own"""
    sys.path.insert(0, os.environ.get('TMAMBA', '../../../t-mamba'))
    from tmamba.repair import Repair
    s, L, C = task.sensors, task.L, task.C
    belief, repair = Belief(task, packet, budget, every, np.random.default_rng(0)), Repair(L, C)
    d = task.series
    week = 7 * task.day if task.day > 1 else 1
    table = torch.stack([s.usual[int(np.flatnonzero(d.clock.numpy() % week == w)[0])] for w in range(week)])
    usual = lambda clock: table[clock % week]
    end = d.n_train + (d.starts['val'][-1] - d.starts['val'][0])
    repair.identify(d.x[: d.n_train], d.clock[: d.n_train], usual, later=(d.x[d.n_train:end], d.clock[d.n_train:end]))
    parts = {p: v[v > max(LAST * every, L)] for p, v in task.parts.items()}
    rows = []
    for p in losses:
        draw, memory = np.random.default_rng(1), {}

        def pattern():
            out = draw.random((C, LAST + 1))
            if run is None:
                return out < p
            lost = out[:, -1] < p
            for a in range(LAST, -1, -1):                                 # from the oldest report to the newest
                lost = lost if a == LAST else out[:, a] < np.where(lost, 1 - 1 / run, p / (1 - p) / run)
                out[:, a] = lost
            return out > 0

        def gone(first):                                                  # [B, C, LAST + 1]: is the report of 0, 1, ... periods ago lost?
            return np.stack([memory.setdefault(int(i), pattern()) if int(i) not in memory else memory[int(i)] for i in first])

        def holes(first, back=0):                                         # [B, L, C], back: windows before this one
            n = L // every
            return torch.from_numpy(gone(first)[:, :, back * n: (back + 1) * n].copy()).flip(-1).repeat_interleave(every, -1).transpose(1, 2)

        def lines(first):
            return task.cloud.forecaster(straight(torch.where(holes(first), torch.nan, task.windows(first))), d.clock[torch.as_tensor(first)])

        def hours(first):
            past = s.window(first)
            return task.cloud.forecaster(straight(torch.where(holes(first), torch.nan, s.z[past])) + s.usual[past], d.clock[torch.as_tensor(first)])

        def mean(first):                                                  # the steps before the window arrive as well or are lost as well
            t = torch.as_tensor(first)[:, None] - L + torch.arange(2 * L)
            seen = ~torch.cat([holes(first, 1), holes(first)], 1)
            return task.cloud.forecaster(repair(d.x[t], d.clock[t[:, 0]], seen, usual), d.clock[torch.as_tensor(first)])

        def packets(first):
            return task.cloud.forecast(packet, first, budget, belief.latest(first, gone(first)))
        ways = dict(lines=lines, hours=hours, mean=mean, packet=packets)
        rows.append(dict(what='bursts' if run else 'lost', budget=budget, every=every, loss=p, run=run, **{k: {n: task.score(f, v).round(5).tolist() for n, v in parts.items()} for k, f in ways.items()}))
    return rows


def memory(task, packet, budgets=(32, 88), every=24):
    parts, rows = {p: v[v > MOST * every] for p, v in task.parts.items()}, []
    for budget in budgets:
        belief = Belief(task, packet, budget, every, np.random.default_rng(0))
        alone, fused = (lambda s: task.cloud.forecast(packet, s, budget)), (lambda s: task.cloud.forecast(packet, s, budget, belief.latest(s, fuse=True)))
        rows.append(dict(what='memory', budget=budget, every=every, packet={p: task.score(alone, v).round(5).tolist() for p, v in parts.items()},
                         memory={p: task.score(fused, v).round(5).tolist() for p, v in parts.items()}))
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
    rows, before = [], {n: p.detach().clone() for n, p in packet.named_parameters()}
    for kind in kinds:
        net = forecaster(kind, task.series, a.data, a.small)
        cloud, clock = Cloud(net, task.sensors, task.series.clock, a.H), task.cloud.clock
        whole = {p: task.score(lambda s: net(task.windows(s), clock[torch.as_tensor(s)]), p).round(5).tolist() for p in task.parts}
        score = lambda B: {p: task.score(lambda s: cloud.forecast(packet, s, B), p).round(5).tolist() for p in task.parts}
        found = {B: dict(packet=score(B)) for B in budgets}
        for p in (packet.D, packet.G):                                    # the part of the cloud; readouts, sizes and bits belong to the sensors
            p.requires_grad_(True)
        train(packet, cloud, task.targets, task.starts, batch=task.batch, seed=a.seed)
        after = {n: p.detach().clone() for n, p in packet.named_parameters()}
        step_back(packet, before, after, lambda: np.mean([np.array(score(B)['val']) / whole['val'] for B in budgets]))
        for B in budgets:
            rows.append(dict(what='exchange', budget=B, to=kind, whole=whole, packet=found[B]['packet'], cloud=score(B)))
        with torch.no_grad():
            for n, p in packet.named_parameters():
                p.requires_grad_(False)
                p.copy_(before[n])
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
    parser.add_argument('--what', nargs='+', default=['lost', 'bursts', 'memory', 'mixed', 'cut', 'eight_bits'])
    a = parser.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_flush_denormal(True)
    task = Task(a.data, a.H, a.forecaster, a.weights, whole_test=a.whole_test)
    packet = task.saved(os.path.join(a.packets, f'packet_{a.forecaster}_{a.data}_{a.H}_{a.seed}.pt'))
    for p in packet.parameters():
        p.requires_grad_(False)
    complete = {p: e.round(5).tolist() for p, e in task.complete.items()}
    jobs = dict(lost=lambda: lost(task, packet, a.budget), bursts=lambda: lost(task, packet, a.budget, losses=(.1, .3), run=4), memory=lambda: memory(task, packet), mixed=lambda: mixed(task, packet, a.budget), cut=lambda: cut(task, packet),
                eight_bits=lambda: eight_bits(task, packet), exchange=lambda: exchange(task, packet, a), example=lambda: example(task, packet, a.budget))
    for what in a.what:
        for row in jobs[what]():
            write(a.out, data=a.data, H=a.H, forecaster=a.forecaster, seed=a.seed, complete=complete, **row)


if __name__ == '__main__':
    main()
