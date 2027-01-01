"""What one call and one update cost, on one thread of a CPU.  Run it on an idle machine.

    python cost.py ../updater.npz --out ../results/cost.jsonl [--models chronos-3-mini ..]

Calls: seconds per series for 192 readings ahead with the fastest batch size (1, 4 or 16), median of five; operations (products and additions) counted by PyTorch.
Updates: listen.py (numpy, one series, double precision), median over 20 x 96 readings; the operations are counted by hand in `multiplications`.
"""
import argparse
import json
import time

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from listen import Listener

T, H = 192, 96


def multiplications():
    """of one update for the 96 readings that follow (products, divisions and special functions; the worst case, right after the call)"""
    surprise = 6
    memories = 3 * 7 + 6 * 7                                        # decay, weights, modes
    habits = 1 + 4 + 4 + 3
    echoes = 2 * (T - 1)
    sizes = 20 * 32 + 32 + 32 * 42                                  # the network for the sizes of the modes
    median = (2 * 6 + 2 * 2 + 3 + 2) * H                            # what is left of every mode; echoes; the parameter-free law; sum in units of the fan, excess
    interval = 6 * H
    return surprise + memories + habits + echoes + sizes + median + interval


def walk(n, rng):
    return (np.sin(np.arange(n) * 2 * np.pi / 96) + np.cumsum(rng.normal(0, .05, n))).astype('float32')


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('updater')
    a.add_argument('--models', nargs='*', default=['chronos-3-tiny', 'chronos-3-mini', 'chronos-3-small', 'chronos-2-small', 'chronos-2', 'timesfm-2.5', 'toto-2', 'tirex'])
    a.add_argument('--contexts', nargs='*', type=int, default=[2048, 8192])
    a.add_argument('--out')
    a = a.parse_args()
    torch.set_num_threads(1)
    rng, lines = np.random.default_rng(0), []
    one, times, starts = Listener(a.updater), [], []
    for _ in range(20):
        x = walk(1024 + T, rng)
        m = walk(T, rng)
        t = time.perf_counter()
        one.start(m - 1, m, m + 1, x[:1024])
        starts.append(time.perf_counter() - t)
        for v in x[1024:1024 + 96]:
            t = time.perf_counter()
            one.hear(v)
            times.append(time.perf_counter() - t)
    lines.append(dict(what='update', seconds=float(np.median(times)), start=float(np.median(starts)), multiplications=multiplications(), parameters=int(sum(v.size for v in one.w.values()))))
    print(lines[-1], flush=True)
    from models import Model
    for name in a.models:
        fm = Model(name)
        for L in a.contexts:
            if name == 'tirex' and L > 2048:                        # it does not look further back
                continue
            best = None
            for batch in (1, 4, 16):
                if batch * L > 2 ** 16:
                    continue
                X = [walk(L, rng) for _ in range(batch)]
                fm.quantiles(X, T, batch)
                s = []
                for _ in range(5):
                    t = time.perf_counter()
                    fm.quantiles(X, T, batch)
                    s.append((time.perf_counter() - t) / batch)
                if best is None or np.median(s) < best[0]:
                    best = float(np.median(s)), batch
            with FlopCounterMode(display=False) as counter:
                fm.quantiles([walk(L, rng)], T, 1)
            lines.append(dict(what=name, context=L, seconds=best[0], batch=best[1], operations=counter.get_total_flops(), parameters=sum(p.numel() for p in (fm.net.model if hasattr(fm.net, 'model') and not hasattr(fm.net, 'parameters') else fm.net).parameters())))
            print(lines[-1], flush=True)
    if a.out:
        with open(a.out, 'w') as f:
            f.writelines(json.dumps(r) + '\n' for r in lines)
