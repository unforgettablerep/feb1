"""A forecaster that was trained on complete windows and gets repaired windows, against networks that are trained with missing values.

    python networks.py ETTh2 96 --backbone mlp --seed 1 --out ../results/networks.jsonl          (needs TS_DATA, see ../../idea-1-window-level/code/common.py)

frozen      trained on complete windows; at test time the gaps are filled by one of the usual fills or by the repair (own variate only / with neighbours)
masked      trained with random gaps: zeros in the gaps, mean and scale of the observed values, the mask as a second input
cyclic      as masked, but the gaps hold the daily or weekly profile, shifted to the level of the observed values
repaired    trained with random gaps that were repaired, the mask as a second input
augmented   as frozen, but half of the training windows had gaps that were repaired
older       for late values: a network for H + 48 steps, trained on complete windows, forecasts from the last window that is complete for all variates
imputer     no forecaster but a small iTransformer that is trained to fill the gaps; it knows what the repair knows (the steps before the window, the other
            variates, the daily or weekly profile).  Its fills are given to the frozen network ("frozen + learned")

Everything may use the window of 96 steps and the 96 steps before it: the fills take values from there, mean and scale of a variate without any value in the
window are those of the steps before it.  Same small backbone, RevIN, squared error, Adam, at most 200 batches per epoch, epoch chosen on the validation part.  Networks that see gaps in training
get twice the number of epochs.  Large panels: 16 fixed random variates.  This is a pilot budget, not a benchmark run.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../idea-1-window-level/code'))
from common import PERIOD, scaled                                        # noqa: E402
from outages import PATTERNS, draw, usual_fills                          # noqa: E402
from repair import Repair                                                # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('data')
p.add_argument('H', type=int)
p.add_argument('--backbone', default='mlp', choices=['mlp', 'itr'])
p.add_argument('--seed', type=int, default=1)
p.add_argument('--trained', default='masked,cyclic,repaired,augmented,older', help='the networks besides the frozen one')
p.add_argument('--high', type=int, default=0, help='also test on so many windows in which the highest 20 %% of the values of every variate are missing')
p.add_argument('--out')
a = p.parse_args()
torch.set_num_threads(1)
L, H, LATE, begin = 96, a.H, 48, time.time()

z, (t1, t2, t3) = scaled(a.data)
if z.shape[1] > 16:
    z = z[:, np.random.default_rng(7).permutation(z.shape[1])[:16]]
N, period = z.shape[1], PERIOD.get(a.data, 1)
Z, clock = torch.from_numpy(np.ascontiguousarray(z)), torch.arange(len(z))
profile = torch.stack([Z[:t1][clock[:t1] % period == k].mean(0) for k in range(period)])


def calendar(t):
    return profile[t % period]


def span(lo, hi, most, extra=0):
    s = torch.arange(max(lo - L, L), hi - L - H - extra + 1)
    return s[::max(1, int(np.ceil(len(s) / most)))]


def batch(s, extra=0):
    """first steps of the windows -> [B, 2 L, N]: the window and the L steps before it, [B, H + extra, N]"""
    v = Z[s[:, None] + torch.arange(-L, L + H + extra)]
    return v[:, :2 * L], v[:, 2 * L:]


test_part = span(t2, t3, 1000)


# backbones and what surrounds them -------------------------------------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, n_in, n_out, d=256):
        super().__init__()
        self.a, self.o, self.n = nn.Linear(n_in, d), nn.Linear(d, n_out), nn.LayerNorm(d)
        self.f = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, d))

    def forward(self, x):
        u = self.a(x)
        return self.o(self.n(u + self.f(u)))


class ITransformer(nn.Module):                                           # small: every variate is a token
    def __init__(self, n_in, n_out, d=128):
        super().__init__()
        self.a, self.o = nn.Linear(n_in, d), nn.Linear(d, n_out)
        self.e = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 8, 2 * d, 0.1, activation='gelu', batch_first=True), 2)

    def forward(self, x):
        return self.o(self.e(self.a(x)))


def run(net, x, mask=None, stats=None):
    """x [B, L, N], mask [B, L, N] or None, stats: mean and scale, otherwise those of x -> forecast [B, H, N]"""
    m, s = stats or (x.mean(1, keepdim=True), (x.var(1, unbiased=False, keepdim=True) + 1e-5).sqrt())
    u = (x - m) / s
    if mask is not None:
        u = torch.cat([u * mask if stats else u, mask], 1)
    return net(u.transpose(1, 2)).transpose(1, 2) * s + m


def observed_stats(x, mask):
    """x [B, 2 L, N], mask [B, L, N] -> mean and scale of the observed values; of the steps before the window if there are not even two"""
    before, x = x[:, :L], x[:, L:]
    n = mask.sum(1, keepdim=True)
    m = (x * mask).sum(1, keepdim=True) / n.clamp(min=1)
    s = ((((x - m) * mask) ** 2).sum(1, keepdim=True) / n.clamp(min=1) + 1e-5).sqrt()
    few = n < 2
    return torch.where(few, before.mean(1, keepdim=True), m), torch.where(few, (before.var(1, unbiased=False, keepdim=True) + 1e-5).sqrt(), s)


def forecast(kind, net, x, t, seen, fixed=None):
    """x [B, 2 L, N], seen [B, L, N]; fixed [B, L, N]: the repaired windows"""
    mask, window = seen.float(), x[:, L:]
    if kind == 'masked':
        return run(net, window, mask, observed_stats(x, mask))
    if kind == 'cyclic':
        c = calendar(t[:, None] + torch.arange(-L, L))
        return run(net, torch.where(seen, window, c[:, L:] + observed_stats(x - c, mask)[0]), mask)
    if kind == 'imputer':                                                # -> the window without gaps
        c = calendar(t[:, None] + torch.arange(-L, L))
        m, scale = observed_stats(x - c, mask)
        u = (x - c - m) / scale
        u = torch.cat([u[:, L:] * mask, mask, u[:, :L]], 1)
        return torch.where(seen, window, net(u.transpose(1, 2)).transpose(1, 2) * scale + m + c[:, L:])
    return run(net, fixed, mask if kind == 'repaired' else None)


# random gaps for the training ------------------------------------------------------------------------------------------------------------
def random_gaps(rng):
    gone, kind = np.zeros(L, bool), rng.choice(['none', 'block', 'point', 'late', 'lost'], p=[.1, .3, .25, .3, .05])
    if kind == 'block':
        width = int(rng.integers(6, 73))
        start = int(rng.integers(0, L - width + 1))
        gone[start: start + width] = True
    elif kind == 'point':
        gone = rng.random(L) < rng.uniform(.1, .9)
    elif kind == 'late':
        gone[L - int(rng.integers(1, 61)):] = True
    elif kind == 'lost':
        gone[:] = True
    return ~gone


BANK = 1500
bank = torch.from_numpy(np.stack([random_gaps(np.random.default_rng([a.seed, k])) for k in range(BANK)]))
later = Z[t1:t2], clock[t1:t2]
repair, repair_own = (Repair(L, N, n_neighbours=k).identify(Z[:t1], clock[:t1], calendar, later) for k in (7, 0))
own = repair_own.cov[:, 0, 0]
pooled = (own / own[:, 2 * L - 1:][:, :1].clamp(min=1e-6)).mean(0)[repair_own.lag].double() + 1e-3 * torch.eye(2 * L).double()
fill = torch.zeros(BANK, 2 * L, L)                                       # [B, 2 L] @ fill = repaired window, moments shared by all variates
for k, o in enumerate(bank):
    i, j = torch.cat([torch.arange(L), L + o.nonzero()[:, 0]]), (~o).nonzero()[:, 0]
    fill[k, L + o.nonzero()[:, 0], o.nonzero()[:, 0]] = 1
    if len(j):
        fill[k][i[:, None], j] = repair_own.weights(pooled, i, L + j).float()


def with_gaps(x, t, generator=None):
    """x [B, 2 L, N] -> seen, repaired windows [B, L, N]; a quarter of the windows has the same gaps in all variates"""
    k = torch.randint(BANK, (len(x), N), generator=generator)
    same = torch.rand(len(x), generator=generator) < 0.25
    k[same] = k[same][:, :1]
    c = calendar(t[:, None] + torch.arange(-L, L))
    return bank[k].transpose(1, 2), torch.einsum('bln,bnlm->bmn', x - c, fill[k]) + c[:, L:]


def train(kind):
    torch.manual_seed(a.seed)
    gaps, extra = kind not in ('frozen', 'older'), LATE if kind == 'older' else 0
    if kind == 'imputer':
        net = ITransformer(3 * L, L)
    else:
        net = (MLP if a.backbone == 'mlp' else ITransformer)(L if not gaps or kind == 'augmented' else 2 * L, H + extra)
    optimizer, best, bad = torch.optim.Adam(net.parameters(), lr=5e-4), (1e9, None), 0
    slow, train_part, val_part = 1 + gaps, span(0, t1, 10 ** 9, extra), span(t1, t2, 400, extra)
    for epoch in range(10 * slow):
        net.train()
        for s in train_part[torch.randperm(len(train_part))][: 200 * 32].split(32):
            x, y = batch(s, extra)
            seen, fixed = with_gaps(x, s) if gaps else (torch.ones(len(x), L, N, dtype=torch.bool), x[:, L:])
            if kind == 'augmented':
                fixed = torch.where(torch.rand(len(x), 1, 1) < 0.5, fixed, x[:, L:])
            loss = (forecast(kind, net, x, s, seen, fixed) - (x[:, L:] if kind == 'imputer' else y)).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        net.eval()
        error, same_gaps = 0, torch.Generator().manual_seed(1)
        with torch.no_grad():
            for s in val_part.split(128):
                x, y = batch(s, extra)
                seen, fixed = with_gaps(x, s, same_gaps) if gaps else (torch.ones(len(x), L, N, dtype=torch.bool), x[:, L:])
                error += (forecast(kind, net, x, s, seen, fixed) - (x[:, L:] if kind == 'imputer' else y)).square().sum().item()
        best, bad = ((error, {k: v.clone() for k, v in net.state_dict().items()}), 0) if error < best[0] else (best, bad + 1)
        if bad == 3:
            break
        for group in optimizer.param_groups:
            group['lr'] = 5e-4 * 0.5 ** ((epoch + 1) / slow)
    net.load_state_dict(best[1])
    return net.eval()


# test ------------------------------------------------------------------------------------------------------------------------------------
names = ['frozen', *[k for k in a.trained.split(',') if k]]
nets = {k: train(k) for k in names}
seconds = round(time.time() - begin)
imputer = nets.pop('imputer', None)
errors, fill_errors = {}, {}


def add(pattern, name, q, y):
    e = errors.setdefault(pattern, {}).setdefault(name, np.zeros(2))
    e += [(q - y).square().sum().item(), (q - y).abs().sum().item()]


with torch.no_grad():
    for s in test_part.split(250):
        x, y = batch(s)
        for kind, net in nets.items():
            add('complete', kind, forecast(kind, net, x, s, torch.ones(len(x), L, N, dtype=torch.bool), x[:, L:])[:, :H], y)
    for kind, level in PATTERNS:
        rng = np.random.default_rng([123, int(100 * level), ord(kind[0]), ord(kind[1])])
        for g in range(6):                                               # window i gets the draw i % 6
            seen, s = draw(kind, level, L, N, rng), test_part[g::6]
            x, y = batch(s)
            every, known = seen.expand(len(x), L, N), torch.cat([torch.ones_like(seen), seen])
            fills = {**{k: w[:, L:] for k, w in usual_fills(x, known, period).items()},
                     **{k: f(x, s - L, known.expand_as(x), calendar) for k, f in (('repair, own', repair_own), ('repair', repair))}}
            if imputer:
                fills['learned'] = forecast('imputer', imputer, x, s, every)
            for name, w in fills.items():
                add(f'{kind} {level}', 'frozen + ' + name, run(nets['frozen'], w), y)
                e = fill_errors.setdefault(f'{kind} {level}', {}).setdefault(name, np.zeros(2))
                e += [(w - x[:, L:]).square().sum().item(), (~every).sum().item()]
            stats = observed_stats(x, every.float())
            add(f'{kind} {level}', 'frozen, observed statistics', run(nets['frozen'], torch.where(every, x[:, L:], stats[0]), None, stats), y)
            for name in [n for n in names[1:] if n != 'imputer']:
                if name != 'older':
                    add(f'{kind} {level}', name, forecast(name, nets[name], x, s, every, fills['repair']), y)
                elif kind in ('late', 'async'):
                    late = int((~seen).sum(0).max())
                    add(f'{kind} {level}', name, run(nets[name], batch(s - late)[0][:, L:])[:, late: late + H], y)
    if a.high:                                                           # not missing at random: a sensor that saturates
        s = test_part[torch.linspace(0, len(test_part) - 1, a.high).long()]
        x, y = batch(s)
        seen = x[:, L:] <= Z[t2:t3].quantile(0.8, 0)
        known, whole = torch.cat([torch.ones_like(seen), seen], 1), run(nets['frozen'], x[:, L:])
        each = [usual_fills(x[i: i + 1], known[i], period) for i in range(len(x))]
        fills = {**{k: torch.cat([v[k] for v in each])[:, L:] for k in each[0]},
                 **{k: f(x, s - L, known, calendar) for k, f in (('repair, own', repair_own), ('repair', repair))}}
        if imputer:
            fills['learned'] = forecast('imputer', imputer, x, s, seen)
        out = {'frozen + ' + k: run(nets['frozen'], w) for k, w in fills.items()}
        out.update({k: forecast(k, nets[k], x, s, seen, fills['repair']) for k in names[1:] if k not in ('older', 'imputer')})
        high = dict(missing=round(1 - seen.float().mean().item(), 4), complete=round((whole - y).square().mean().item(), 5),
                    mse={k: round((q - y).square().mean().item(), 5) for k, q in out.items()},
                    bias={k: round((w - x[:, L:])[~seen].mean().item(), 4) for k, w in fills.items()})
size = len(test_part) * H * N
errors = {k: {n: (e / size).round(5).tolist() for n, e in v.items()} for k, v in errors.items()}
fill_errors = {k: {n: round(e[0] / e[1], 5) for n, e in v.items()} for k, v in fill_errors.items()}     # MSE of the filled values
base = errors['complete']['frozen'][0]
print(f"{a.data} H={H} {a.backbone} seed {a.seed} ({time.time() - begin:.0f} s) complete: " + ', '.join(f'{n} {e[0]:.4f}' for n, e in errors['complete'].items()))
for k, v in errors.items():
    if k != 'complete':
        print(f'  {k:12s}' + ' | '.join(f'{n} {100 * (e[0] / base - 1):+.1f}%' for n, e in v.items()), flush=True)
        print(f'  {"":12s}MSE of the fills: ' + ' | '.join(f'{n} {e:.3f}' for n, e in fill_errors[k].items()), flush=True)
if a.high:
    print(f"  high values missing ({100 * high['missing']:.0f} %): " + ' | '.join(f"{k} {100 * (v / high['complete'] - 1):+.1f}%" for k, v in high['mse'].items()))
    print('              mean error of the fills: ' + ' | '.join(f'{k} {v:+.3f}' for k, v in high['bias'].items()), flush=True)
if a.out:
    with open(a.out, 'a') as f:
        f.write(json.dumps(dict(data=a.data, H=H, backbone=a.backbone, seed=a.seed, train_seconds=seconds, mse_mae=errors, fill_mse=fill_errors, **(dict(high=high) if a.high else {}))) + '\n')
