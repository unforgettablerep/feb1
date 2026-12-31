"""What does a pooled least-squares forecaster learn from pure random walks (true pull = 0), and what does it cost out of sample?

    python unit_root_null.py 7 500        # channels, repetitions
"""
import sys
import numpy as np

N, R = int(sys.argv[1]), int(sys.argv[2]); T, E = 600, 150; rng = np.random.default_rng(0)
for r in (0.01, 0.025, 0.05, 0.1, 0.2):
    H = int(round(r * T)); hs = np.unique(np.linspace(1, H, 8).round().astype(int)); c = []; S = {k: [] for k in ('RevIN', 'none', 'none+DF', 'clip', 'rule')}
    for _ in range(R):
        y = np.cumsum(rng.standard_normal((T + E + H, N)), 0); sd = y[:T].std(0); z = (y - y[:T].mean(0)) / sd; acc = dict.fromkeys(S, 0.); k = []
        for h in hs:
            x = z[:T - h]; d = z[h:T] - x; g = np.clip(x, -1, 1); dc = d - d.mean()
            p = -((x - x.mean()) * dc).sum() / ((x - x.mean()) ** 2).sum(); q = -((g - g.mean()) * dc).sum() / ((g - g.mean()) ** 2).sum()
            xe = z[T:T + E]; de = z[T + h:T + E + h] - xe; ge = np.clip(xe, -1, 1); a, b = d.mean() + p * x.mean(), d.mean() + q * g.mean(); df = 5.38 * h / T; k.append(p * T / h)
            err = {'RevIN': de - d.mean(), 'none': de - a + p * xe, 'none+DF': de - a + (p - df) * xe, 'clip': de - b + q * ge, 'rule': de - b + max(q - df, 0) * ge}
            for m in S: acc[m] += float((err[m] ** 2 * sd ** 2).mean()) / h
        c.append(np.mean(k)); [S[m].append(acc[m]) for m in S]
    base = np.mean(S['RevIN'])
    print(f'channels {N}  H/T {r:.3f}  learned pull = {np.mean(c):.2f} (s.e. {np.std(c) / np.sqrt(R):.2f}) x h/T | extra test error against RevIN: ' + '  '.join(f'{m} {100 * (np.mean(S[m]) / base - 1):+.1f}%' for m in S if m != 'RevIN'), flush=True)
