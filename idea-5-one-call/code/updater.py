"""Keeps a forecast fresh without calling the foundation model again.

The foundation model is called once.  For every one of the next T readings it gives a median and the quantiles .1 and .9 -- the fan.
When the readings arrive, each of them is compared with the forecast.  The differences, in units of the fan, are the surprises.
A small state space turns them into a correction of everything that is still ahead:

    memories   the surprises so far, averaged with seven speeds
    sizes      how much of the memories goes into each of six modes
    fading     how fast each mode dies out from one lead to the next: a law <= 1, read from the fan (the parameter-free law is the first mode)
    echoes     surprises heard before at places where the forecast looked alike come back (no calendar needed)
    excess     what lies far outside the fan (a flood, a shutdown) is not learned: it fades by the parameter-free law

Nothing of the foundation model is needed except its three numbers per lead.  The 2952 weights are the same for every data set.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

W = 96                                          # readings between two calls of the foundation model
SHORT = 192                                     # leads that set the scale of the fan and of the places
SPEEDS = (0., 2., 4., 8., 16., 32., 96.)        # time constants of the memories, in readings
LAWS = (2., 6., 16., 50., 300.)                 # time constants at which the modes 2 .. 6 start
WIDTHS = (.25, .7)                              # how alike two places have to look
DAMPING = .15                                   # surprises far above one fan width go to the learned part only in a damped form


def fan(low, high, past):
    """-> width of the fan [n, T] in standard deviations, smoothed over nine leads; what it tells about every lead [n, T, 5]

    low, high: quantiles .1 and .9 [n, T];  past: the last 96 readings before the call"""
    sd = (high - low).clamp(min=0) / 2.56
    size = sd[:, :SHORT].mean(1, keepdim=True) + .02 * past.std(1, keepdim=True) + 1e-4
    sd = (sd + .02 * size).log()
    sd = F.avg_pool1d(F.pad(sd[:, None], (4, 4), mode='replicate'), 9, 1)[:, 0].exp()
    before = torch.cat([sd[:, :1], sd[:, :-1]], 1)
    lead = torch.arange(1, sd.shape[1] + 1).float().clamp(max=SHORT)
    return sd, torch.stack([.5 * (1 - sd[:, :1] ** 2 / sd ** 2).clamp(1e-4, 1.).log(),          # the parameter-free law: log of the fading from the lead before to this one
                            4 * (sd / before).log(),
                            (sd / size).log(),
                            (sd[:, :1] / size).log().expand_as(sd),
                            .5 * (lead / W).log().expand_as(sd)], -1)


def roughness(history, sd):
    """how the series moves at the time of the call: mean squared changes over 1, 2, 4, 8, 16 readings in the last 96 and the last 1024 [n, 10]"""
    g = torch.stack([torch.stack([(h[:, k:] - h[:, :-k]).square().nanmean(1) / 2 for k in (1, 2, 4, 8, 16)], -1) for h in (history[:, -96:], history[:, -1024:])], 1)
    return steps(g, sd)


def steps(g, sd):
    """g: mean squared changes [n, 2, 5]"""
    g = (g + 1e-6 * g[..., -1:] + 1e-9).log2()
    return torch.cat([(g[:, :, 1:] - g[:, :, :-1] - .5).flatten(1), .3 * (g[:, :, 0] - 2 * sd[:, :1].log2())], 1)


def places(median, sd):
    """what the forecast looks like around every lead: value, slopes, width [n, T, 7]"""
    a, s = median[:, :SHORT], sd[:, :SHORT].mean(1, keepdim=True)
    z = F.pad(((median - a.mean(1, keepdim=True)) / (a.std(1, keepdim=True) + .3 * s + 1e-6))[:, None], (4, 4), mode='replicate')[:, 0]
    T = median.shape[1]

    def at(k):
        return z[:, 4 + k:4 + k + T]
    return torch.stack([at(0), at(1) - at(-1), at(3) - at(0), at(0) - at(-3), at(4), at(-4), .5 * (sd / s).log()], -1)


def surprises(y, median, sd):
    """differences between readings and forecast in units of the fan [n, W], in two parts: the ordinary one, which never exceeds 1 / DAMPING, and the excess"""
    u = torch.nan_to_num((y - median) / sd)
    ordinary = u / (1 + (DAMPING * u) ** 2).sqrt()
    return ordinary, u - ordinary


def memories(u):
    """averages of the surprises so far with exponential weights [n, W, 7]"""
    out = []
    for t in SPEEDS:
        a, s, w, S = math.exp(-1 / t) if t else 0., torch.zeros(len(u)), 0., []
        for k in range(u.shape[1]):
            s, w = a * s + u[:, k], a * w + 1
            S.append(s / w)
        out.append(torch.stack(S, 1))
    return torch.stack(out, -1)


def habits(u):
    """what the surprises so far tell about themselves: correlation with those 1, 2, 4, 8 readings before, and their size [n, W, 5]"""
    e, k = u.square().cumsum(1), torch.arange(1, u.shape[1] + 1).float()
    c = [torch.cat([torch.zeros(len(u), j), (u[:, j:] * u[:, :-j]).cumsum(1)], 1) / (e + 2.) for j in (1, 2, 4, 8)]
    return torch.stack([*c, .5 * ((e + .5) / (k + .5)).log()], -1)


def echoes(u, z, width, i, lead):
    """mean surprise heard so far at places that look like the ones ahead [n, A, H];  i: index of the last reading [n, A];  lead [n, A, H]"""
    K = torch.exp(-(z[:, :W, None] - z[:, None]).square().sum(-1) / (2 * width ** 2)) * (1 - torch.eye(W, z.shape[1]))
    N, E, n = (K * u[:, :, None]).cumsum(1), K.cumsum(1), torch.arange(len(u))[:, None, None]
    return N[n, i[:, :, None], lead] / (E[n, i[:, :, None], lead] + 1.)


def prepare(low, median, high, past, readings, rough, ages, H):
    """everything that does not depend on the weights, after `ages` readings [n, A], for the H readings that follow

    low, median, high: the forecast [n, T];  past: the last 96 readings before the call;  readings: what was measured after it [n, >= 96], NaN if not yet;
    rough: mean squared changes before the call [n, 2, 5]"""
    sd, f = fan(low, high, past)
    n, i = torch.arange(len(median))[:, None], ages.long() - 1
    lead = i[:, :, None] + 1 + torch.arange(H)
    u, excess = surprises(readings[:, :W], median[:, :W], sd[:, :W])
    z = places(median, sd)
    return dict(f=f, sd=sd, rough=steps(rough, sd), last=i, lead=lead, old=median[n[:, :, None], lead],
                memory=memories(u)[n, i], habits=habits(u)[n, i], echo=torch.stack([echoes(u, z, w, i, lead) for w in WIDTHS], -1),
                surprise=torch.nan_to_num(readings[:, :W] - median[:, :W])[n, i], excess=(excess * sd[:, :W])[n, i])


def share(x, exact=False):
    """the law that the fan alone tells: how much of the last error is still there at every lead ahead [n, A, H].

    Errors that form a Markov chain with the same noise at every step have a fan with  sd(j+1)^2 = phi^2 sd(j)^2 + sd(1)^2,  and phi is the share of an error that is
    still there one lead later.  phi is not allowed above 1 (exact=True: it is, and the correction can grow with the fan)."""
    n = torch.arange(len(x['f']))[:, None]
    phi = x['f'][..., 0] + x['f'][..., 1] / 4                       # log of phi: correlation of neighbours, times the growth of the fan
    L = (phi if exact else phi.clamp(max=0)).cumsum(1)
    return (L[n[:, :, None], x['lead']] - L[n, x['last']][:, :, None]).exp()


def rule(x, exact=False):
    """the correction without any parameter: the last error fades as the fan says"""
    return x['surprise'][:, :, None] * share(x, exact)


def narrowed(x):
    """how much of the old fan is left at every lead ahead [n, A, H].

    The same law once more: when the error of the last reading is known, the variance that remains is  sd(j)^2 - share^2 sd(last)^2,
    and never less than that of the first lead after a call.  Nothing is learned here."""
    n = torch.arange(len(x['f']))[:, None]
    sd = x['sd'][n[:, :, None], x['lead']]
    return torch.maximum(1 - (share(x) * x['sd'][n, x['last']][:, :, None] / sd) ** 2, (x['sd'][:, :1, None] / sd).clamp(max=1) ** 2).sqrt()


class Updater(nn.Module):
    """corrections [n, A, H] of the old forecast"""

    def __init__(self, hidden=32, laws=LAWS):
        super().__init__()
        self.modes = len(laws) + 1
        self.fade = nn.Sequential(nn.Linear(15, hidden), nn.Tanh(), nn.Linear(hidden, self.modes))
        self.read = nn.Sequential(nn.Linear(20, hidden), nn.Tanh(), nn.Linear(hidden, self.modes * len(SPEEDS)))
        self.back = nn.Sequential(nn.Linear(5, 16), nn.Tanh(), nn.Linear(16, 2))
        for net in (self.fade, self.read, self.back):
            nn.init.zeros_(net[2].weight)
            nn.init.zeros_(net[2].bias)
        nn.init.constant_(self.back[2].bias, .1)
        self.kappa = nn.Parameter(torch.tensor([1.] + [0.] * len(laws)))               # the first mode starts as the parameter-free law
        self.speed = nn.Parameter(torch.tensor([-6.] + [math.log(1 / t) for t in laws]))
        M = torch.zeros(self.modes, len(SPEEDS))
        M[0, 0] = 1
        self.M = nn.Parameter(M)

    def laws(self, x):
        """log of how much is left of every mode at every lead, counted from the call [n, T, modes]"""
        h = torch.cat([x['f'], x['rough'][:, None].expand(-1, x['f'].shape[1], -1)], -1)
        return (self.kappa.clamp(min=0) * x['f'][..., :1] - F.softplus(self.speed + self.fade(h))).clamp(min=-8).cumsum(1)

    def sizes(self, x):
        """how much of every mode there is after the readings so far [n, A, modes]"""
        n, A = torch.arange(len(x['f']))[:, None], x['last'].shape[1]
        h = torch.cat([x['f'][n, x['last']], x['rough'][:, None].expand(-1, A, -1), x['habits']], -1)
        return torch.einsum('nams,nas->nam', self.M + self.read(h).view(*x['last'].shape, self.modes, -1), x['memory'])

    def forward(self, x):
        n, L = torch.arange(len(x['f']))[:, None], self.laws(x)
        left = (L[n[:, :, None], x['lead']] - L[n, x['last']][:, :, None]).exp()
        c = (left * self.sizes(x)[:, :, None]).sum(-1) + (x['echo'] * self.back(x['f'][n[:, :, None], x['lead']])).sum(-1)
        return c * x['sd'][n[:, :, None], x['lead']] + x['excess'][:, :, None] * share(x)


class Box(nn.Module):
    """for comparison: the same inputs into a plain network, no fading law"""

    def __init__(self, hidden=40, basis=8):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(20 + len(SPEEDS), hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, basis * 3))
        nn.init.zeros_(self.net[4].weight)
        nn.init.zeros_(self.net[4].bias)
        self.tau = nn.Parameter(torch.linspace(math.log(1.5), math.log(600), basis))

    def forward(self, x):
        n, A, H, f = torch.arange(len(x['f']))[:, None], x['last'].shape[1], x['lead'].shape[2], x['f']
        a = self.net(torch.cat([f[n, x['last']], x['rough'][:, None].expand(-1, A, -1), x['habits'], x['memory']], -1)).view(*x['last'].shape, -1, 3)
        by_lead = torch.exp(-torch.arange(1, H + 1)[:, None] / self.tau.exp())
        by_fan = torch.stack([torch.ones_like(f[..., 0]), f[..., 2], f[..., 0].exp()], -1)[n[:, :, None], x['lead']]
        return (torch.einsum('nabf,hb->nahf', a, by_lead) * by_fan).sum(-1) * x['sd'][n[:, :, None], x['lead']] + x['excess'][:, :, None] * share(x)
