"""The forecasters in the cloud.  They are trained on complete windows before anything else and never changed.

T-Mamba (version 2) with its data interface comes from https://github.com/unforgettablerep/t-mamba; its weights are made there with
`python scripts/benchmark.py --seeds 0 --save_dir WEIGHTS`.  The others are small versions of the usual ones, trained here in a few minutes on a CPU.
Folder of the repository: environment variable TMAMBA, folder of the data: TS_DATA.
"""
import copy
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.environ.get('TMAMBA', '../../../t-mamba'))
from tmamba.data import load                                             # noqa: E402

LONG, SHORT = (96, 192, 336, 720), (12, 24, 48, 96)
HORIZONS = dict(ETTh1=LONG, ETTh2=LONG, ETTm1=LONG, ETTm2=LONG, Weather=LONG, Exchange=LONG, Solar=LONG, ECL=LONG, Traffic=LONG, PEMS04=SHORT, PEMS08=SHORT)


def data(name, H, L=96):
    return load(name, os.environ.get('TS_DATA', './dataset'), L, H)


def t_mamba(series, path):
    from tmamba.model import TMamba
    net = TMamba(series.seq_len, series.pred_len, series.n_vars, series.day_len)
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return net


class Normalized(nn.Module):
    """windows with mean 0 and standard deviation 1, put back afterwards"""

    def forward(self, x, clock):
        mean, std = x.mean(1, keepdim=True), (x.var(1, keepdim=True, unbiased=False) + 1e-5).sqrt()
        return self.net(((x - mean) / std).transpose(1, 2)).transpose(1, 2) * std + mean


class DLinear(Normalized):
    def __init__(self, L, H, C):
        super().__init__()
        self.trend, self.rest, self.mean = nn.Linear(L, H), nn.Linear(L, H), nn.AvgPool1d(25, 1)

    def net(self, x):
        trend = self.mean(torch.cat([x[..., :1].expand(-1, -1, 12), x, x[..., -1:].expand(-1, -1, 12)], -1))
        return self.trend(trend) + self.rest(x - trend)


class ITransformer(Normalized):
    """every variate is a token"""

    def __init__(self, L, H, C, d=128, layers=2, heads=8):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, .1, 'gelu', batch_first=True)
        self.embed, self.body, self.head = nn.Linear(L, d), nn.TransformerEncoder(layer, layers, enable_nested_tensor=False), nn.Linear(d, H)

    def net(self, x):
        return self.head(self.body(self.embed(x)))


class PatchTST(Normalized):
    """patches of 16 steps with stride 8, every variate on its own"""

    def __init__(self, L, H, C, d=64, layers=2, heads=4):
        super().__init__()
        n = (L - 16) // 8 + 2
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, .1, 'gelu', batch_first=True)
        self.embed, self.place = nn.Linear(16, d), nn.Parameter(torch.randn(n, d) * .02)
        self.body, self.head = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False), nn.Linear(n * d, H)

    def net(self, x):
        b, c, _ = x.shape
        p = torch.cat([x, x[..., -1:].expand(-1, -1, 8)], -1).unfold(-1, 16, 8).flatten(0, 1)
        return self.head(self.body(self.embed(p) + self.place).flatten(1)).view(b, c, -1)


SMALL = dict(DLinear=DLinear, iTransformer=ITransformer, PatchTST=PatchTST)


def train_small(kind, series, seed=0, epochs=8, steps=400, lr=1e-3):
    """absolute errors with the weights h^(-1/2), Adam, epoch chosen on the validation part"""
    torch.manual_seed(seed)
    rng, H = np.random.default_rng(seed), series.pred_len
    net = SMALL[kind](series.seq_len, H, series.n_vars)
    batch = int(min(32, max(4, 2048 // series.n_vars)))
    weight = torch.arange(1, H + 1).float().rsqrt()[:, None]
    optimizer = torch.optim.Adam(net.parameters(), lr)
    val = series.starts['val'][:: max(1, len(series.starts['val']) * series.n_vars // 40000)]
    best, kept = np.inf, None
    for epoch in range(epochs):
        for g in optimizer.param_groups:
            g['lr'] = lr * .7 ** epoch
        net.train()
        order = rng.permutation(series.starts['train'])[: steps * batch]
        for first in np.array_split(order, len(order) // batch):
            x, y, clock = series.batch(first)
            loss = ((net(x, clock) - y).abs() * weight).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            error = np.mean([float((net(x, clock) - y).abs().mean()) for x, y, clock in map(series.batch, np.array_split(val, max(1, len(val) // 32)))])
        if error < best:
            best, kept = error, copy.deepcopy(net.state_dict())
    net.load_state_dict(kept)
    return net


def forecaster(kind, series, name, folder, seed=0):
    """-> frozen network.  folder: weights NAME_DATA_HORIZON_SEED.pt, missing ones of the small networks are trained and written there"""
    path = os.path.join(folder, f'{"v2" if kind == "T-Mamba" else kind}_{name}_{series.pred_len}_{seed}.pt')
    if kind == 'T-Mamba':
        net = t_mamba(series, path)
    elif os.path.exists(path):
        net = SMALL[kind](series.seq_len, series.pred_len, series.n_vars)
        net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    else:
        net = train_small(kind, series, seed)
        os.makedirs(folder, exist_ok=True)
        torch.save(net.state_dict(), path)
    for p in net.eval().parameters():
        p.requires_grad_(False)
    return net
