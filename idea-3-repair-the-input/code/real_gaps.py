"""Real gaps: hourly air quality at twelve stations in Beijing, March 2013 to February 2017, 2.8 % of the values are missing.

    python real_gaps.py --seeds 1 2 --out ../results/real_gaps.jsonl          (needs TS_DATA)

Data: UCI Machine Learning Repository, data set 501 (CC BY 4.0), https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data
Unpack it to TS_DATA/air/, so that TS_DATA/air/PRSA_Data_20130301-20170228/*.csv exist.  72 series: PM2.5, PM10, SO2, NO2, CO and O3 of every station.

Nothing is hidden on purpose.  The gaps in the training part are interpolated, as is common practice, and the networks are trained on the result; targets that
were not observed do not count, neither in the training nor in the test.  At test time the gaps of the windows are filled in different ways.
`masked` and `cyclic` are networks that are trained with gaps, the real ones and random ones, and get the mask as a second input (see networks.py).
What the missing values were is not known, therefore there is no error "on complete windows"; the fills are compared with each other on the
series whose windows have gaps.

Two linear forecasters in closed form (ridge regression, one per series) show what the normalization of the window does.  Both map the window without its
daily profile to the future without its daily profile: `affine` takes it as it is, `centred` subtracts the mean of the window first, as RevIN does.

`tmamba` is T-Mamba from the repository t-mamba (set TMAMBA to its folder), trained with the configuration that it has on every other data set.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from outages import usual_fills
from repair import Repair

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--seeds', type=int, nargs='+', default=[1])
p.add_argument('--horizons', type=int, nargs='+', default=[24, 96])
p.add_argument('--backbones', nargs='+', default=['mlp', 'itr'], help='mlp itr affine centred tmamba')
p.add_argument('--windows', type=int, default=700, help='evenly spaced test windows')
p.add_argument('--out', help='runs that are in this file already are skipped')
p.add_argument('--nets', default='', help='folder that keeps the trained networks; a network that is there is not trained again')
p.add_argument('--fills', help='file that keeps the filled windows for the next call')
a = p.parse_args()
torch.set_num_threads(1)
L, DAY, begin = 96, 24, time.time()

# data ------------------------------------------------------------------------------------------------------------------------------------
columns = []
for path in sorted(glob.glob(os.path.join(os.environ.get('TS_DATA', './dataset/'), 'air/PRSA_Data_2*/*.csv'))):
    station = pd.read_csv(path)
    columns += [station[k].to_numpy(np.float64) for k in ('PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3')]
raw = np.stack(columns, 1)
n, N = raw.shape
t1, t2 = int(n * 0.7), n - int(n * 0.2)
raw = (raw - np.nanmean(raw[:t1], 0)) / np.nanstd(raw[:t1], 0)
SEEN, X, clock = torch.from_numpy(~np.isnan(raw)), torch.from_numpy(np.nan_to_num(raw)).float(), torch.arange(n)
smooth = pd.DataFrame(raw)
smooth = torch.from_numpy(np.concatenate([smooth.iloc[:t1].interpolate(limit_direction='both').to_numpy(),                  # training part
                                          smooth.iloc[t1:t2].interpolate(limit_direction='both').to_numpy(), np.zeros_like(raw[t2:])])).float()
profile = torch.stack([smooth[:t1][clock[:t1] % DAY == k].mean(0) for k in range(DAY)])


def calendar(t):
    return profile[t % DAY]


# networks, as in networks.py -------------------------------------------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, n_in, n_out, d=256):
        super().__init__()
        self.a, self.o, self.n = nn.Linear(n_in, d), nn.Linear(d, n_out), nn.LayerNorm(d)
        self.f = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, d))

    def forward(self, x):
        u = self.a(x)
        return self.o(self.n(u + self.f(u)))


class ITransformer(nn.Module):
    def __init__(self, n_in, n_out, d=128):
        super().__init__()
        self.a, self.o = nn.Linear(n_in, d), nn.Linear(d, n_out)
        self.e = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 8, 2 * d, 0.1, activation='gelu', batch_first=True), 2)

    def forward(self, x):
        return self.o(self.e(self.a(x)))


def observed_mean(x, m):
    """x, m [B, 2 L, N]: values and mask, the window and the steps before it -> mean and scale of the observed values of the window; of all steps if
    the window has not even two of them"""
    def stats(x, m):
        k = m.sum(1, keepdim=True).clamp(min=1)
        mean = (x * m).sum(1, keepdim=True) / k
        return mean, ((((x - mean) * m) ** 2).sum(1, keepdim=True) / k + 1e-5).sqrt()
    few = m[:, L:].sum(1, keepdim=True) < 2
    return [torch.where(few, u, v) for u, v in zip(stats(x, m), stats(x[:, L:], m[:, L:]))]


def forecast(kind, net, x, m, t):
    """frozen: x [B, L, N] is a filled window.  masked, cyclic: x, m [B, 2 L, N] values and mask, t [B] first step of the window"""
    if kind == 'frozen':
        mean, scale = x.mean(1, keepdim=True), (x.var(1, unbiased=False, keepdim=True) + 1e-5).sqrt()
        return net(((x - mean) / scale).transpose(1, 2)).transpose(1, 2) * scale + mean
    if kind == 'cyclic':
        c = calendar(t[:, None] + torch.arange(-L, L))
        w = torch.where(m > 0, x, c + observed_mean(x - c, m)[0])[:, L:]
        mean, scale = w.mean(1, keepdim=True), (w.var(1, unbiased=False, keepdim=True) + 1e-5).sqrt()
    else:
        mean, scale = observed_mean(x, m)
        w = torch.where(m > 0, x, mean)[:, L:]
    return net(torch.cat([(w - mean) / scale, m[:, L:]], 1).transpose(1, 2)).transpose(1, 2) * scale + mean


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


bank = torch.from_numpy(np.stack([random_gaps(np.random.default_rng([5, k])) for k in range(1500)]))


def take(series, s, lo, hi):
    return series[s[:, None] + torch.arange(lo, hi)]


def network(kind, backbone, H):
    return (MLP if backbone == 'mlp' else ITransformer)(L if kind == 'frozen' else 2 * L, H)


def train(kind, backbone, H, seed):
    torch.manual_seed(seed)
    net = network(kind, backbone, H)
    optimizer, best, bad, slow = torch.optim.Adam(net.parameters(), lr=5e-4), (1e9, None), 0, 1 if kind == 'frozen' else 2

    def error(s, generator=None):
        y, known = take(X, s, L, L + H), take(SEEN, s, L, L + H).float()
        if kind == 'frozen':
            q = forecast(kind, net, take(smooth, s, 0, L), None, s)
        else:
            m = take(SEEN, s, -L, L).float()
            k = torch.randint(len(bank), (len(s), N), generator=generator)
            same = torch.rand(len(s), generator=generator) < 0.25
            k[same] = k[same][:, :1]
            m[:, L:] *= bank[k].transpose(1, 2)
            q = forecast(kind, net, take(X, s, -L, L) * m, m, s)
        return ((q - y) ** 2 * known).sum() / known.sum()

    train_part, val_part = torch.arange(L, t1 - L - H + 1), torch.arange(t1, t2 - L - H + 1, 6)
    for epoch in range(10 * slow):
        net.train()
        for s in train_part[torch.randperm(len(train_part))][: 200 * 32].split(32):
            loss = error(s)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            generator = torch.Generator().manual_seed(1)
            v = sum(error(s, generator).item() for s in val_part.split(64))
        best, bad = ((v, {k: q.clone() for k, q in net.state_dict().items()}), 0) if v < best[0] else (best, bad + 1)
        if bad == 3:
            break
        for group in optimizer.param_groups:
            group['lr'] = 5e-4 * 0.5 ** ((epoch + 1) / slow)
    net.load_state_dict(best[1])
    return net.eval()


def stored(name, make):
    """what `make` returns, from the folder --nets if it is there"""
    path = a.nets and os.path.join(a.nets, name + '.pt')
    if path and os.path.exists(path):
        return torch.load(path, weights_only=True)
    out = make()
    if path:
        os.makedirs(a.nets, exist_ok=True)
        torch.save(out, path)
    return out


class Mamba:
    def __init__(self, H, seed):
        sys.path.insert(0, os.environ['TMAMBA'])
        from tmamba import TMamba
        from tmamba.data import Series
        from tmamba.train import fit
        data = Series(smooth.double().numpy(), clock.numpy(), DAY, L, H, (t1, t2, n))                  # the test part is empty: what `fit` says about it means nothing
        self.mean, self.scale = smooth[:t1].double().mean(0).float(), smooth[:t1].double().std(0, unbiased=False).float()
        torch.manual_seed(seed)
        self.model = TMamba(L, H, N, DAY)
        self.found, state = stored(f'tmamba_{H}_{seed}', lambda: ({k: v for k, v in fit(self.model, data, seed=seed).items() if k in ('epoch', 'share', 'belief', 'found', 'seconds')}, self.model.state_dict()))
        self.model.load_state_dict(state)
        self.model.eval()

    def __call__(self, x, t):
        """filled window x [B, L, N], its first step t [B] -> [B, H, N]"""
        return torch.cat([self.model((w - self.mean) / self.scale, s) for w, s in zip(x.split(64), t.split(64))]) * self.scale + self.mean


class Linear:
    def __init__(self, H, centred, ridge=1e-2):
        self.H, self.centred = H, centred
        v = (smooth[:t1] - calendar(clock[:t1])).unfold(0, L + H, 1)[::3]                              # [windows, N, L + H]
        gram, load = 0, 0
        for some in v.split(500):
            u, y = self.split(some.double())
            gram, load = gram + torch.einsum('bnl,bnk->nlk', u, u) / len(v), load + torch.einsum('bnl,bnh->nlh', u, y) / len(v)
        self.weight = torch.linalg.solve(gram + ridge * torch.eye(L + 1).double(), load)               # [N, L + 1, H]

    def split(self, v):
        """[B, N, L + ...] -> window and a constant [B, N, L + 1], what follows [B, N, ...]"""
        m = v[..., :L].mean(-1, keepdim=True) * self.centred
        return torch.cat([v[..., :L] - m, torch.ones_like(m)], -1), v[..., L:] - m

    def __call__(self, x, t):
        """filled window x [B, L, N], its first step t [B] -> [B, H, N]"""
        c = calendar(t[:, None] + torch.arange(L + self.H))
        r = (x - c[:, :L]).transpose(1, 2).double()
        y = torch.einsum('bnl,nlh->bhn', self.split(r)[0], self.weight) + r.mean(-1)[:, None] * self.centred
        return y.float() + c[:, L:]


# the fills of the test windows -----------------------------------------------------------------------------------------------------------
later = smooth[t1:t2], clock[t1:t2]
repairs = {name: Repair(L, N, n_neighbours=k).identify(smooth[:t1], clock[:t1], calendar, later) for name, k in (('repair, own', 0), ('repair', 7))}
starts = torch.linspace(t2 - L, n - L - max(96, *a.horizons), a.windows).long()                       # the same windows for every horizon up to 96
if a.fills and os.path.exists(a.fills):
    fills = torch.load(a.fills, weights_only=True)
    kept = take(SEEN, starts, 0, L)
    assert all(w.shape == kept.shape and torch.equal(w[kept], take(X, starts, 0, L)[kept]) for w in fills.values()), 'the file belongs to other windows'
else:
    fills = {}
    for s in starts:
        for name, w in usual_fills(X[s - L: s + L][None], SEEN[s - L: s + L], DAY).items():
            fills.setdefault(name, []).append(w[:, L:])
    fills = {k: torch.cat(v) for k, v in fills.items()}
    fills.update({k: f(take(X, starts, -L, L), starts - L, take(SEEN, starts, -L, L), calendar) for k, f in repairs.items()})
    if a.fills:
        torch.save(fills, a.fills)
window, before = take(SEEN, starts, 0, L), take(SEEN, starts, -L, L).float()
share = 1 - window.float().mean(1)                                       # of the missing values, [windows, N]
silent = (~window).flip(1).float().cumprod(1).sum(1)                     # so many steps before the forecast origin the last value was observed
groups = {'complete': share == 0, 'some missing': share > 0, '10 % and more': share >= 0.1, '25 % and more': share >= 0.25,
          'last value missing': silent > 0, 'last 6 missing': silent >= 6, 'last 24 missing': silent >= 24}
print(f'{n} hours, {N} series, {100 * (1 - SEEN.float().mean()):.1f} % missing; fills {time.time() - begin:.0f} s; level variance '
      f'{repairs["repair"].level.mean():.2f}; ' + ', '.join(f'{k}: {int(v.sum())}' for k, v in groups.items()), flush=True)

# errors ----------------------------------------------------------------------------------------------------------------------------------
block = torch.arange(len(starts)) * 10 // len(starts)                    # ten parts of the test period, for a rough idea of the noise
done = {(r['backbone'], r['H'], r['seed']) for r in map(json.loads, open(a.out))} if a.out and os.path.exists(a.out) else set()
with torch.no_grad():
    for seed in a.seeds:
        for backbone in a.backbones:
            for H in a.horizons:
                if (backbone, H, seed) in done:
                    continue
                alone = backbone in ('affine', 'centred', 'tmamba')      # no second network that is trained with gaps
                if backbone == 'tmamba':
                    with torch.enable_grad():
                        frozen = Mamba(H, seed)
                elif alone:
                    frozen = Linear(H, backbone == 'centred')
                else:
                    with torch.enable_grad():
                        nets = {kind: network(kind, backbone, H) for kind in ('frozen', 'masked', 'cyclic')}
                        for kind, net in nets.items():
                            net.load_state_dict(stored(f'{backbone}_{H}_{seed}_{kind}', lambda: train(kind, backbone, H, seed).state_dict()))
                            net.eval()
                    frozen = lambda w, t: forecast('frozen', nets['frozen'], w, None, t)
                y, known = take(X, starts, L, L + H), take(SEEN, starts, L, L + H).float()
                x = take(X, starts, -L, L) * before
                out = {name: frozen(w, starts) for name, w in fills.items()}
                out.update({} if alone else {kind: forecast(kind, nets[kind], x, before, starts) for kind in ('masked', 'cyclic')})
                error = {k: torch.stack([((q - y) ** 2 * known).sum(1), ((q - y).abs() * known).sum(1)]) for k, q in out.items()}          # [2, windows, N]
                count = known.sum(1)
                row = dict(backbone=backbone, H=H, seed=seed, windows=len(starts), groups={}, blocks={}, **({'found': frozen.found} if backbone == 'tmamba' else {}))
                for g, some in groups.items():
                    row['groups'][g] = dict(series=int(some.sum()), **{k: [round((e[i] * some).sum().item() / (count * some).sum().item(), 5) for i in (0, 1)]
                                                                        for k, e in error.items()})
                some = groups['last value missing']                      # MSE of the ten parts of the test period
                row['blocks'] = {k: [round((e[0] * some)[block == b].sum().item() / max((count * some)[block == b].sum().item(), 1), 5) for b in range(10)]
                                 for k, e in error.items() if k in ('linear', 'repair')}
                print(f'{backbone} H={H} seed {seed} ({time.time() - begin:.0f} s)')
                for g, v in row['groups'].items():
                    print(f"  {g:20s}{v['series']:6d}  linear {v['linear'][0]:.4f} | " + ' | '.join(
                        f"{k} {100 * (v[k][0] / v['linear'][0] - 1):+.1f}%" for k in error if k != 'linear'), flush=True)
                if a.out:
                    with open(a.out, 'a') as f:
                        f.write(json.dumps(row) + '\n')
