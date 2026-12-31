"""Closed-form test of the level rule on the benchmark split (all channels, every horizon).

    python level_linear.py ETTh2 96,192,336,720 [--cycle] [--lookback 96] [--windows N] [--out file.jsonl]

Every row is a shared linear map from the 96-step window (minus its mean m) to the next H steps (minus m).  The four variants differ only in the level term:
    RevIN    no level term (level carried over unchanged)
    none     - p_h * m                     p_h estimated by least squares
    none+DF  - (p_h - 5.38 h/T) * m        finite-sample part of the pull removed
    rule     - (p_h - 5.38 h/T)_+ * clip(m, -tau, tau)
"""
import argparse, json
import numpy as np, torch
from common import scaled, level_scale

p = argparse.ArgumentParser(); p.add_argument('data'); p.add_argument('horizons'); p.add_argument('--cycle', action='store_true')
p.add_argument('--windows', type=int); p.add_argument('--lookback', type=int, default=96); p.add_argument('--out'); a = p.parse_args()
L, lam = a.lookback, 1e-4
z, (t1, t2, t3) = scaled(a.data, a.cycle); C = z.shape[1]; NW = a.windows or max(900, 60000 // C); tau = torch.from_numpy(level_scale(z, t1, L))


def windows(starts, H):
    v = torch.from_numpy(np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(z, L + H, axis=0)[starts]))
    x, y = v[..., :L], v[..., L:]; m = x.mean(-1); g = torch.minimum(torch.maximum(m, -tau), tau)
    F = torch.cat([(x - m[..., None]).reshape(-1, L), torch.ones(m.numel(), 1), -m.reshape(-1, 1), -g.reshape(-1, 1)], 1)
    return F, (y - m[..., None]).reshape(-1, H)


for H in [int(h) for h in a.horizons.split(',')]:
    s = np.arange(0, t1 - L - H + 1); s = s[np.linspace(0, len(s) - 1, min(NW, len(s))).astype(int)]
    A = torch.zeros(L + 3, L + 3, dtype=torch.float64); Q = torch.zeros(L + 3, H, dtype=torch.float64); n = 0
    for i in np.array_split(s, max(1, len(s) * C * H // 40000000 + 1)):
        F, Y = windows(i, H); A += (F.T @ F).double(); Q += (F.T @ Y).double(); n += len(F)
    fit = lambda ix: torch.linalg.solve(A[ix][:, ix] / n + lam * torch.eye(len(ix)).double(), Q[ix] / n).float()
    b = list(range(L + 1)); V, W, G = fit(b), fit(b + [L + 1]), fit(b + [L + 2])
    df = (5.38 * torch.arange(1, H + 1) / t1)[None]
    te = np.arange(t2 - L, t3 - L - H + 1); te = te[::max(1, int(np.ceil(len(te) * C * H / 3e8)))]
    e = {k: [0., 0.] for k in ('RevIN', 'none', 'none+DF', 'rule')}; n = 0
    for i in np.array_split(te, max(1, len(te) * C * H // 30000000 + 1)):
        F, Y = windows(i, H); B, m, g = F[:, :L + 1], -F[:, L + 1:L + 2], -F[:, L + 2:]; n += Y.numel()
        P = {'RevIN': B @ V, 'none': B @ W[:-1] - m * W[-1:], 'none+DF': B @ W[:-1] - m * (W[-1:] - df), 'rule': B @ G[:-1] - g * (G[-1:] - df).clamp_min(0)}
        for k in e: r = Y - P[k]; e[k][0] += float((r ** 2).sum()); e[k][1] += float(r.abs().sum())
    e = {k: [round(v / n, 5) for v in e[k]] for k in e}
    print(a.data, H, 'cycle removed' if a.cycle else '', ' '.join(f'{k} {v[0]:.4f}/{v[1]:.4f}' for k, v in e.items()), flush=True)
    if a.out: open(a.out, 'a').write(json.dumps(dict(data=a.data, H=H, cycle=a.cycle, lookback=L, mse_mae=e)) + '\n')
