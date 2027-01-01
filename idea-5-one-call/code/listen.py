"""The updater as it would run on a server, a gateway or a phone: one series, numpy only.

    from listen import Listener
    a = Listener()                                                   # loads ../updater.npz (2952 numbers)
    a.start(low, median, high, history)                              # the three numbers per lead of the one call, and the readings before it
    while ...:
        low, median, high = a.hear(reading)                          # the forecast of everything that is still ahead, kept fresh
"""
import math
import os

import numpy as np

W, SHORT = 96, 192
SPEEDS = np.array([0., 2., 4., 8., 16., 32., 96.])
WIDTHS = (.25, .7)
DAMPING = .15
DECAY = np.array([math.exp(-1 / t) if t else 0. for t in SPEEDS])


def net(w, name, h):
    return np.tanh(h @ w[name + '.0.weight'].T + w[name + '.0.bias']) @ w[name + '.2.weight'].T + w[name + '.2.bias']


class Listener:
    def __init__(self, weights=os.path.join(os.path.dirname(os.path.abspath(__file__)), '../updater.npz')):
        self.w = {k: v.astype('float64') for k, v in np.load(weights).items()}

    def start(self, low, median, high, history):
        """once per call of the foundation model.  low, median, high: quantiles .1 .5 .9 of the next T readings;  history: readings before the call (>= 96, better 1024)"""
        w, m = self.w, np.asarray(median, 'float64')
        history = np.asarray(history, 'float64')
        T = len(m)
        # the fan
        sd = np.maximum(np.asarray(high, 'float64') - np.asarray(low, 'float64'), 0) / 2.56
        size = sd[:SHORT].mean() + .02 * history[-96:].std(ddof=1) + 1e-4
        sd = np.pad(np.log(sd + .02 * size), 4, mode='edge')
        sd = np.exp(np.convolve(sd, np.full(9, 1 / 9), 'valid'))
        before = np.concatenate([sd[:1], sd[:-1]])
        f = np.stack([.5 * np.log(np.clip(1 - sd[0] ** 2 / sd ** 2, 1e-4, 1)), 4 * np.log(sd / before), np.log(sd / size), np.full(T, np.log(sd[0] / size)),
                      .5 * np.log(np.minimum(np.arange(1, T + 1), SHORT) / W)], -1)
        # how the series moves
        g = np.array([[np.nanmean((h[k:] - h[:-k]) ** 2) / 2 for k in (1, 2, 4, 8, 16)] for h in (history[-96:], history[-1024:])])
        g = np.log2(g + 1e-6 * g[:, -1:] + 1e-9)
        self.rough = np.concatenate([(g[:, 1:] - g[:, :-1] - .5).ravel(), .3 * (g[:, 0] - 2 * np.log2(sd[0]))])
        # how much of every mode is left from one lead to the next
        h = np.concatenate([f, np.broadcast_to(self.rough, (T, 10))], -1)
        self.fade = np.exp(np.maximum(np.maximum(w['kappa'], 0) * f[:, :1] - np.logaddexp(0, w['speed'] + net(w, 'fade', h)), -8))
        # places that look alike
        s = sd[:SHORT].mean()
        z = np.pad((m - m[:SHORT].mean()) / (m[:SHORT].std(ddof=1) + .3 * s + 1e-6), 4, mode='edge')
        z = np.stack([z[4:4 + T], z[5:5 + T] - z[3:3 + T], z[7:7 + T] - z[4:4 + T], z[4:4 + T] - z[1:1 + T], z[8:8 + T], z[:T], .5 * np.log(sd / s)], -1)
        far = ((z[:W, None] - z[None]) ** 2).sum(-1)
        self.alike = [np.exp(-far / (2 * v * v)) * (1 - np.eye(W, T)) for v in WIDTHS]
        self.back = net(w, 'back', f)
        # nothing heard yet
        self.m, self.sd, self.f, self.T, self.k = m, sd, f, T, 0
        self.fan = np.stack([np.asarray(low, 'float64') - m, np.asarray(high, 'float64') - m])
        self.law = np.cumsum(np.minimum(f[:, 0] + f[:, 1] / 4, 0))
        self.u, self.memory, self.weight, self.lagged = np.zeros(W + 8), np.zeros(7), np.zeros(7), np.zeros(4)
        self.energy, self.N, self.E = 0., np.zeros((2, T)), np.zeros((2, T))

    def hear(self, reading, H=96):
        """one new reading -> quantiles .1, .5 and .9 of the H readings after it [3, H].  A missing reading (NaN) counts as no surprise"""
        w, k = self.w, self.k
        raw = (reading - self.m[k]) / self.sd[k]
        raw = raw if raw == raw else 0.
        u = raw / math.sqrt(1 + (DAMPING * raw) ** 2)
        # memories, habits, echoes
        self.memory, self.weight = DECAY * self.memory + u, DECAY * self.weight + 1
        self.u[k + 8] = u
        self.energy += u * u
        self.lagged += u * self.u[[k + 7, k + 6, k + 4, k]]
        habits = np.append(self.lagged / (self.energy + 2), .5 * math.log((self.energy + .5) / (k + 1.5)))
        for i, K in enumerate(self.alike):
            self.N[i, k + 1:] += K[k, k + 1:] * u
            self.E[i, k + 1:] += K[k, k + 1:]
        # the modes, and what is left of them at every lead ahead
        size = (w['M'] + net(w, 'read', np.concatenate([self.f[k], self.rough, habits])).reshape(w['M'].shape)) @ (self.memory / self.weight)
        ahead = slice(k + 1, min(k + 1 + H, self.T))
        left = np.cumprod(self.fade[ahead], 0) @ size
        echo = (self.N[:, ahead] / (self.E[:, ahead] + 1) * self.back[ahead].T).sum(0)
        self.k += 1
        share = np.exp(self.law[ahead] - self.law[k]) * self.sd[k] / self.sd[ahead]                # of an error in units of the fan, by the parameter-free law
        median = self.m[ahead] + (left + echo + (raw - u) * share) * self.sd[ahead]
        low, high = self.fan[:, ahead] * np.sqrt(np.maximum(1 - share ** 2, np.minimum(self.sd[0] / self.sd[ahead], 1) ** 2))
        return np.stack([median + low, median, median + high])
