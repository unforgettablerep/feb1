"""One packet per sensor: a multivariate forecast without the windows of the sensors.

    sensor   keeps its last 96 readings and some running states (leaky means over one step to several weeks, rhythms of the day).  When a forecast is due,
             a few dozen linear readouts of them are rounded and sent as ONE packet with a fixed number of bits, e.g. 88 bits = 11 bytes
    cloud    turns the packets of all sensors into surrogate windows, gives these to a forecaster that was trained on complete windows and is not changed,
             and adds a correction that is linear in the packets

The readouts, the bits that each of them gets, the surrogate windows and the correction are trained through the frozen forecaster with random budgets, so one
code serves every budget: the bits of a packet are sorted by their use for the forecast, and a packet may be cut anywhere.

Everything here works on standardized readings x [T, C] and a clock [T] (time steps since some midnight at the start of a week).  The sensors and the cloud
share a table that is made once from recorded data (the training part): the usual value and the typical deviation at every time of the week.
"""
import math

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import lfilter

WIDTHS = (.2, .3, .5, .8, 1.2, 2., 5., 30.)                              # a packet begins with three bits: the size of its latents, relative to the usual size
HEADER = 3
MEANS = tuple(2. ** k for k in range(13))                                 # leaky means over 1 ... 4096 steps
DAYS, HARMONICS = (.5, 2., 8.), 4                                         # rhythms of the day that fade over so many days
FADE = (2., 8., 32., 128., 512.)                                          # the correction of the forecast: constant or fading with the lead time (in steps)


# ------------------------------------------------------------------------------------------------------------------------------- what sensors and cloud share
def calendar(x, clock, day, n_train):
    """-> usual value and typical deviation from it at every time of the week [week, C], from the training part.  The weekly profile counts as far as it
    repeats from the first to the second half of the training part; the typical deviation has a floor of 0.3 times the overall one"""
    week = 7 * day if day > 1 else 1
    x, when = x[:n_train], clock[:n_train] % week

    def profile(a, b):
        total, n = np.zeros((week, x.shape[1])), np.bincount(when[a:b], minlength=week)
        np.add.at(total, when[a:b], x[a:b])
        return total / np.maximum(n, 1)[:, None]
    usual = np.zeros((1, x.shape[1]))
    if day > 1:
        whole, first, second = profile(0, n_train), profile(0, n_train // 2), profile(n_train // 2, n_train)
        whole, first, second = (p - p.mean(0) for p in (whole, first, second))
        usual = whole * np.clip((first * second).sum(0) / np.maximum((first ** 2).sum(0), 1e-9), 0, 1)
    z, n = x - usual[when], np.bincount(when, minlength=week)[:, None]
    overall, square = (z ** 2).mean(0), np.zeros_like(usual)
    np.add.at(square, when, z ** 2)
    square = (square + 4 * overall) / (n + 4)
    if day > 1:                                                           # smoothed over an hour or so
        r = max(1, day // 48)
        total = np.concatenate([np.zeros((1, x.shape[1])), np.concatenate([square[-r:], square, square[:r]]).cumsum(0)])
        square = (total[2 * r + 1:] - total[: -2 * r - 1]) / (2 * r + 1)
    return usual, np.sqrt(square + .09 * overall), np.sqrt(overall)


def poles(day):
    """the running states s <- a s + (1 - |a|) z: their factors a, complex for the rhythms of the day, and their names"""
    a, names = [np.exp(-1 / tau) + 0j for tau in MEANS], [f'mean {tau:g}' for tau in MEANS]
    for d in DAYS if day > 1 else ():
        for j in range(1, HARMONICS + 1):
            a.append(np.exp(-1 / (d * day) + 2j * np.pi * j / day))
            names += [f'cos {j} {d:g}d', f'sin {j} {d:g}d']
    return np.array(a), names


def running(z, a, most):
    """s(t) = a s(t - 1) + (1 - |a|) z(t) for a series z [T, C]; a mean starts with the mean of the first readings (`most` of them at most), a rhythm with 0"""
    if a.imag == 0:
        a = a.real
        begin = z[: max(1, int(min(1 / (1 - a), most)))].mean(0)
        return lfilter([1 - a], [1, -a], z, axis=0, zi=(a * begin)[None])[0]
    return lfilter([1 - abs(a)], [1 + 0j, -a], z.astype(complex), axis=0)


class Sensors:
    """What every sensor knows at every time, for experiments with recorded data.  `sensor.py` has the same for one sensor, reading by reading.

    usual, aim [T, C]   usual value and typical deviation at this time of the week (the cloud knows them too)
    level [T, C]        mean of the last L deviations from the usual value
    state [T, C, S]     running states relative to the level, divided by their size in the training part"""

    def __init__(self, x, clock, day, n_train, L=96):
        x, clock = np.asarray(x, 'float64'), np.asarray(clock)
        usual, typical, overall = calendar(x, clock, day, n_train)
        when, float32 = clock % len(usual), lambda v: torch.from_numpy(np.asarray(v, 'float32'))
        z = x - usual[when]
        total = np.concatenate([np.zeros((1, z.shape[1])), z.cumsum(0)])
        level = np.concatenate([np.repeat(z[:L].mean(0, keepdims=True), L - 1, 0), (total[L:] - total[:-L]) / L])
        factors, self.names = poles(day)
        state, k = np.empty((*z.shape, len(self.names)), 'float32'), 0
        for a in factors:
            s, constant = running(z, a, n_train // 8), (1 - abs(a)) / (1 - a)           # constant: what a constant series leaves in this state
            for part, c in ((s.real, constant.real), (s.imag, constant.imag))[: 1 if a.imag == 0 else 2]:
                state[..., k], k = part - c * level, k + 1
        some = state[:n_train:7]
        self.size = np.sqrt(np.einsum('tcp,tcp->p', some, some, dtype='float64') / (len(some) * z.shape[1])).clip(1e-3)
        state /= self.size.astype('float32')
        self.L, self.C, self.day, self.S, self.n_train = L, z.shape[1], day, len(self.names), n_train
        self.usual, self.aim, self.ease = float32(usual[when]), float32(typical[when]), float32(np.sqrt(typical / overall)[when])
        self.z, self.level, self.state = float32(z), float32(level), torch.from_numpy(state)
        turn = 2 * np.pi * clock / day
        self.time = float32(np.stack([np.ones(len(x))] + ([f(j * turn) for j in (1, 2) for f in (np.cos, np.sin)] if day > 1 else []), 1))

    def window(self, first):
        return torch.as_tensor(first)[:, None] + torch.arange(self.L)

    def read(self, first):
        """first step of the windows [B] -> level [B, C, 1] and what the readouts see [B, C, L + S]: the last L readings relative to the level, in units that
        ease the difference between busy and quiet hours (square root of the typical deviation), and the running states"""
        t, last = self.window(first), torch.as_tensor(first) + self.L - 1
        level = self.level[last][..., None]
        return level, torch.cat([((self.z[t] - level.transpose(1, 2)) / self.ease[t]).transpose(1, 2), self.state[last]], -1)


# ------------------------------------------------------------------------------------------------------------------------------------------------ the packet
class Packet(nn.Module):
    """E [L + S, k] readouts, D [k, L] surrogate window, scale [C, k] usual size of every latent at every sensor, gain [k] how much a latent matters, in bits.
    Latent 0 is the level of the last L readings"""

    def __init__(self, E, D, scale, gain, n_time, kappa=1.7):
        super().__init__()
        k = E.shape[1]
        self.register_buffer('scale', scale)
        self.register_buffer('shape', (torch.arange(k) > 0).float())
        self.E, self.D, self.gain, self.kappa = nn.Parameter(E), nn.Parameter(D), nn.Parameter(gain), kappa
        self.G = nn.Parameter(torch.zeros(k, n_time, 1 + len(FADE)))      # correction: latents x time of day of the target x fading

    # bits
    @torch.no_grad()
    def bits(self, budget):
        """whole bits per latent, spent one after the other where they help most, so the order does not depend on the budget.  int -> [k], [B] -> [B, k]"""
        n = torch.as_tensor(budget).reshape(-1) - HEADER
        offers = (self.gain - torch.arange(30.)[:, None]).flatten().sort(descending=True).values
        b = (torch.floor(self.gain - offers[n - 1][:, None]) + 1).clamp(min=0)
        return b if torch.is_tensor(budget) else b[0]

    @torch.no_grad()
    def order(self, budget):
        """the latent that gets the 1st, 2nd, ... bit after the header"""
        b, out = torch.zeros_like(self.gain), []
        for _ in range(budget - HEADER):
            out.append(int((self.gain - b).argmax()))
            b[out[-1]] += 1
        return out

    def share(self, budget):
        """the same with fractions of bits (water-filling), for the gradient.  [B] -> [B, k]"""
        gain, n = self.gain.detach().sort(descending=True).values, budget[:, None] - HEADER
        m = (gain > (gain.cumsum(0) - n) / torch.arange(1, len(gain) + 1)).sum(1, keepdim=True)
        active = self.gain.detach() >= gain[m - 1]
        return (self.gain - ((self.gain * active).sum(1, keepdim=True) - n) / m) * active

    # latents
    def latents(self, level, state):
        v = state @ self.E
        return torch.cat([v[..., :1] + level, v[..., 1:]], -1) / self.scale

    def cell(self, v, b):
        """number of the cell, 0 ... 2^b - 1: nested cells of the same width on v / sqrt(kappa^2 + v^2), which never ends, so nothing is clipped"""
        n = 2. ** b
        return torch.floor((v / (self.kappa ** 2 + v ** 2).sqrt() + 1) / 2 * n).clamp(min=0).minimum(n - 1)

    def centre(self, i, b):
        """value of a cell, shrunk as the mean of a Gaussian in it would be"""
        n = 2. ** b
        p = (2 * i + 1) / n - 1
        return (1 - 1 / n ** 2) * self.kappa * p / (1 - p ** 2).sqrt()

    def rounded(self, v, b):
        """-> number of the width [B, C, 1] and cells [B, C, k]: the sensor takes the width with the smallest error, weighted as it matters for the forecast"""
        weight = 4. ** (self.gain - self.gain.max())
        error = torch.stack([(weight * (w * self.centre(self.cell(v / w, b), b) - v) ** 2).sum(-1) for w in WIDTHS])
        width = error.argmin(0)[..., None]
        return width, self.cell(v / torch.tensor(WIDTHS)[width], b)

    def received(self, width, cells, b):
        return torch.tensor(WIDTHS)[width] * self.centre(cells, b)

    def send(self, v, budget):
        """latents [B, C, k] -> what the cloud reads.  budget: bits of a packet, or one budget per window [B] (training)"""
        b = self.bits(budget)
        b = b[:, None] if b.dim() == 2 else b
        with torch.no_grad():
            read = self.received(*self.rounded(v, b), b)
        if not torch.is_tensor(budget):
            return read
        share = self.share(budget)                                        # the values are rounded in the training as well; the gradient sees
        more = (share - share.detach())[:, None]                          # read = (1 - 4^-b) v + error with an error that halves with every bit
        keep = 1 - 4. ** -b
        return (1 - 4. ** -(b + more)) * (b > 0) * v + (read - keep * v).detach() * 2. ** -more

    # cloud
    def decode(self, q, ease, time):
        """q [B, C, k], ease [B, L, C], time [B, H, n_time] of the targets -> deviation of the surrogate window from the usual values [B, L, C], and the
        correction of the forecast [B, H, C] in units of the typical deviation.  The level shifts the window and, through it, the forecast, nothing else"""
        level, q = q[..., :1] * self.scale[:, :1], q * self.shape
        window = level.transpose(1, 2) + ((q * self.scale) @ self.D).transpose(1, 2) * ease
        fade = torch.stack([torch.ones(time.shape[1])] + [torch.exp(-torch.arange(time.shape[1]) / f) for f in FADE], 1)
        return window, torch.einsum('bcpm,bhp,hm->bhc', torch.einsum('bck,kpm->bcpm', q, self.G), time, fade)


class Cloud:
    """forecaster: (window [B, L, C], clock of its first step [B]) -> forecast [B, H, C], differentiable, trained on complete windows, not changed here"""

    def __init__(self, forecaster, sensors, clock, H):
        self.forecaster, self.sensors, self.clock, self.H = forecaster, sensors, torch.as_tensor(clock), H

    def forecast(self, packet, first, budget, q=None):
        """first step of the windows [B] -> forecast [B, H, C].  budget None: nothing is rounded.  q: packets that were received instead of these"""
        k, first = self.sensors, torch.as_tensor(first)
        if q is None:
            v = packet.latents(*k.read(first))
            q = v if budget is None else packet.send(v, budget)
        past, future = k.window(first), first[:, None] + k.L + torch.arange(self.H)
        window, correction = packet.decode(q, k.ease[past], k.time[future])
        window = k.usual[past] + window
        if window.requires_grad:
            window.register_hook(torch.nan_to_num)                        # the scale of a constant window has no gradient
        return self.forecaster(window, self.clock[first]) + correction * k.aim[future]


# ------------------------------------------------------------------------------------------------------------------------------------- start and training
def sensitivity(cloud, windows, starts, batch):
    """How an error in the window of one sensor shows in the forecasts of all sensors: E[J'J] [L, L], and the same number for a shift of the whole window"""
    k, M, shift, n = cloud.sensors, 0, 0., 0
    for first in np.array_split(starts, max(1, len(starts) // batch)):
        w = windows(first).requires_grad_(True)
        y = cloud.forecaster(w, cloud.clock[torch.as_tensor(first)])
        g = torch.nan_to_num(torch.autograd.grad((y * torch.randn_like(y)).sum(), w)[0])
        up, g = g.sum(1).flatten(), (g * k.ease[k.window(first)]).transpose(1, 2).reshape(-1, k.L)
        M, shift, n = M + (g.T @ g).double(), shift + float(up @ up), n + len(g)
    return M / n, shift / n


def begin(cloud, windows, starts, rng, k=40, k_slow=8, metric=None, batch=32):
    """The code before the training: principal directions of the windows, weighted with the sensitivity of the forecaster; `k_slow` more latents for what lies
    before the window, which only the correction can use.  metric: another weight, e.g. the identity for the best reconstruction"""
    s, L, S = cloud.sensors, cloud.sensors.L, cloud.sensors.S
    some = rng.choice(starts, min(len(starts), max(40, 60000 // s.C)), replace=False)
    level, state = (v.reshape(-1, v.shape[-1]).double() for v in s.read(some))
    A = state.T @ state / len(state)
    M, shift = metric or sensitivity(cloud, windows, rng.choice(starts, min(len(starts), max(40, 20000 // s.C)), replace=False), batch)
    size, V = torch.linalg.eigh(A[:L, :L])
    half = (V * size.clamp(min=0).sqrt()) @ V.T
    inverse = (V * torch.where(size > 1e-6 * size.max(), size.clamp(min=1e-12).rsqrt(), 0 * size)) @ V.T
    worth, Q = torch.linalg.eigh(half @ M @ half)
    worth, Q = worth.flip(0)[: k - 1], Q.flip(1)[:, : k - 1]
    E = torch.cat([torch.zeros(L + S, 1).double(), torch.cat([inverse @ Q, torch.zeros(S, k - 1).double()])], 1)
    D, worth = torch.cat([torch.zeros(1, L).double(), Q.T @ half]), torch.cat([(shift * level.var())[None], worth])
    if k_slow:
        slow = torch.tensor([False] * L + [(n.startswith('mean') and float(n.split()[1]) > 64) or n.endswith((' 2d', ' 8d')) for n in s.names])
        size, V = torch.linalg.eigh(A * slow * slow[:, None])
        size, V = size.flip(0)[:k_slow], V.flip(1)[:, :k_slow]
        V, size = V[:, size > 1e-3], size[size > 1e-3]
        E, D = torch.cat([E, V / size.sqrt()], 1), torch.cat([D, torch.zeros(len(size), L).double()])
        worth = torch.cat([worth, worth.sort(descending=True).values[3:4].expand(len(size)) * .3])
    v = state.float() @ E.float()
    v[..., :1] += level.float()
    v = v.reshape(len(some), s.C, -1)
    scale = (v.std(0) ** 2 + (.3 * v.std((0, 1))) ** 2).sqrt()
    return Packet(E.float(), D.float(), scale, (.5 * torch.log2(worth.clamp(min=1e-12))).float(), s.time.shape[1])


def train(packet, cloud, targets, starts, steps=1000, budgets=(16, 192), lr=6e-3, batch=32, seed=0, loss=None):
    """Adam through the frozen forecaster; every window of a batch has a budget of its own.  Absolute errors with the weights h^(-1/2).  Returns the running
    average of the weights.  loss: another loss(packet, first, budget), e.g. for the best reconstruction"""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    weight = torch.arange(1, cloud.H + 1).float().rsqrt()
    weight = (weight / weight.mean())[:, None]
    groups = [dict(params=[packet.E, packet.D], lr=.2 * lr), dict(params=[packet.G], lr=2 * lr), dict(params=[packet.gain], lr=3 * lr),
              dict(params=[p for n, p in packet.named_parameters() if n.startswith('forecaster.')], lr=.03 * lr)]        # empty, except for one ablation
    optimizer = torch.optim.Adam(groups)
    rates, mean = [g['lr'] for g in groups], {n: p.detach().clone() for n, p in packet.named_parameters()}
    order, at = rng.permutation(starts), 0
    for step in range(steps):
        if at + batch > len(order):
            order, at = rng.permutation(starts), 0
        first, at = order[at: at + batch], at + batch
        for g, rate in zip(optimizer.param_groups, rates):
            g['lr'] = rate * .5 * (1 + math.cos(math.pi * step / steps)) * min(1, step / (.1 * steps))
        budget = torch.from_numpy(np.exp(rng.uniform(*np.log(budgets), len(first))).round().astype('int64'))
        error = loss(packet, first, budget) if loss else ((cloud.forecast(packet, first, budget) - targets(first)).abs() * weight).mean()
        optimizer.zero_grad()
        error.backward()
        torch.nn.utils.clip_grad_norm_(packet.parameters(), 1.)
        optimizer.step()
        with torch.no_grad():
            for n, p in packet.named_parameters():
                mean[n].lerp_(p, 1 - min(.99, (1 + step) / (10 + step)))
    with torch.no_grad():
        for n, p in packet.named_parameters():
            p.copy_(mean[n])
    return packet


def step_back(packet, first, last, score, shares=(0., .25, .5, .75, 1.)):
    """The training part is the past.  The code goes back towards its start as far as this helps on the validation part.  first, last: parameters before and
    after the training, score() -> error on the validation part"""
    def to(share):
        with torch.no_grad():
            for n, p in packet.named_parameters():
                p.copy_(first[n] + share * (last[n] - first[n]))
    found = {}
    for share in shares:
        to(share)
        found[share] = float(score())
    best = min(found, key=found.get)
    to(best)
    return best, found
