"""What will an outage cost?  Predicted from the second moments of the training part alone, compared with what is measured on the test part.

    python predicted_cost.py ETTh1 96 [--out ../results/predicted_cost.jsonl]

The forecast is y = A x with a linear map A that was fitted to complete training windows.  Repairing the window replaces x by x - Q r (r: the window without
its daily or weekly profile; Q r: what the observed entries do not explain).  The squared error grows by   trace(B S B') / H + 2 trace(B C) / H   with
B = A Q, S = E r r', C = E r e' (e: errors on complete windows).  No outage, no test window and no label is needed for this number.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../idea-1-window-level/code'))
from common import PERIOD, scaled                                        # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('data')
p.add_argument('H', type=int)
p.add_argument('--out')
a = p.parse_args()
torch.set_num_threads(1)
L, H, begin, rng, ridge = 96, a.H, time.time(), np.random.default_rng(0), 1e-3
z, (t1, t2, t3) = scaled(a.data)
if z.shape[1] > 40:
    z = z[:, rng.permutation(z.shape[1])[:40]]
N, period = z.shape[1], PERIOD.get(a.data, 1)
phase = np.arange(len(z)) % period
profile = np.stack([z[:t1][phase[:t1] == k].mean(0) for k in range(period)])
Z, R = (torch.from_numpy(np.ascontiguousarray(v)).double() for v in (z, z - profile[phase]))
eye = torch.eye(L).double()


def windows(lo, hi, most):
    s = np.arange(lo, hi - L - H + 1)
    s = torch.from_numpy(s[np.linspace(0, len(s) - 1, min(len(s), most // N)).astype(int)])
    v = Z[s[:, None] + torch.arange(L + H)].transpose(1, 2)
    return v[..., :L].reshape(-1, L), v[..., L:].reshape(-1, H), R[s[:, None] + torch.arange(L)].transpose(1, 2).reshape(-1, L)


x, y, r = windows(0, t1, 60000)
m, n = x.mean(-1, keepdim=True), len(x)
w = torch.linalg.solve((x - m).T @ (x - m) / n + ridge * eye, (x - m).T @ (y - m) / n)
A = ((eye - 1 / L) @ w + 1 / L).T                                        # subtracts the mean of the window and adds it again
S, e = r.T @ r / n + ridge * eye, y - x @ A.T
C, base_train = r.T @ e / n, e.square().mean().item()
xt, yt, rt = windows(t2 - L, t3, 16000)
et = yt - xt @ A.T
base = et.square().mean().item()


def unexplained(gone):
    """Q: what the repair cannot recover"""
    o, u = np.where(~gone)[0], np.where(gone)[0]
    q = torch.zeros(L, L).double()
    q[u, u] = 1
    q[np.ix_(u, o)] = -torch.linalg.solve(S[np.ix_(o, o)], S[np.ix_(o, u)]).T
    return q


outages = [('late', k, np.arange(L) >= L - k) for k in (1, 2, 3, 6, 9, 12, 18, 24, 36, 48, 60, 72)]
for _ in range(24):
    width = int(rng.integers(6, 73))
    start = int(rng.integers(0, L - width + 1))
    outages.append(('block', width, (np.arange(L) >= start) & (np.arange(L) < start + width)))
for _ in range(12):
    k = int(rng.integers(10, 87))
    gone = np.zeros(L, bool)
    gone[rng.permutation(L)[:k]] = True
    outages.append(('point', k, gone))
rows = []
for kind, k, gone in outages:
    B = A @ unexplained(gone)
    predicted = (((B @ S) * B).sum() + 2 * (B * C.T).sum()).item() / H
    rows.append(dict(kind=kind, missing=k, predicted=predicted / base_train, measured=(et + rt @ B.T).square().mean().item() / base - 1))
pred, meas = (np.array([v[k] for v in rows]) for k in ('predicted', 'measured'))
corr = np.corrcoef(pred, meas)[0, 1]
print(f'{a.data} H={H} complete windows: MSE {base:.4f}; {len(rows)} outages, correlation predicted/measured {corr:.3f}, largest cost {100 * meas.max():.0f}% ({time.time() - begin:.0f} s)', flush=True)
if a.out:
    with open(a.out, 'a') as f:
        f.write(json.dumps(dict(data=a.data, H=H, complete=base, complete_train=base_train, correlation=corr, outages=rows)) + '\n')
