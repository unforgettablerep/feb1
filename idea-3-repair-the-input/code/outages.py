"""Outages of an input window and the fills of common practice."""
import numpy as np
import torch

PATTERNS = [('block', 0.25), ('block', 0.5), ('point', 0.5), ('late', 6), ('late', 24), ('async', 48), ('outage', 0.25)]


def draw(kind, level, size, n, rng):
    """-> [L, N], True where a value was observed

    block p     every variate misses one block of p L values
    point p     every value is missing with probability p
    late h      the last h values of all variates have not arrived yet
    async h     every variate has its own delay between 0 and h
    outage p    the share p of the variates has no value in the window (what they reported before it is known)
    """
    seen = np.ones((size, n), bool)
    if kind == 'block':
        width = int(level * size)
        for i, start in enumerate(rng.integers(0, size - width + 1, n)):
            seen[start: start + width, i] = False
    elif kind == 'point':
        seen = rng.random((size, n)) >= level
    elif kind == 'late':
        seen[size - level:] = False
    elif kind == 'async':
        seen = np.arange(size)[:, None] < size - rng.integers(0, level + 1, n)
    elif kind == 'outage':
        seen[:, rng.permutation(n)[: max(1, round(level * n))]] = False
    return torch.from_numpy(seen)


def usual_fills(x, seen, period):
    """x [B, T, N]: the window and what is known before it, seen [T, N], period: length of the daily or weekly cycle -> fills of common practice;
    0 is the mean of the training part"""
    size, step = len(seen), torch.arange(len(seen))[:, None].expand(seen.shape)
    before = torch.where(seen, step, -1).cummax(0).values                # last observed step up to now, next one from now on
    after = torch.where(seen, step, size).flip(0).cummin(0).values.flip(0)
    empty = ~seen.any(0)
    a = torch.where(before < 0, after, before).clamp(0, size - 1)
    b = torch.where(after >= size, before, after).clamp(0, size - 1)
    share = torch.where(b > a, (step - a) / (b - a).clamp(min=1), 0.0)

    def take(k):
        return x.gather(1, k[None].expand_as(x)).masked_fill(empty, 0)

    out = {'mean': x.masked_fill(~seen, 0), 'forward': torch.where(seen, x, take(a)), 'linear': torch.where(seen, x, take(a) * (1 - share) + take(b) * share)}
    seasonal, found = out['linear'].clone(), seen.clone()
    for k in (-1, 1, -2, 2, -3, 3):                                      # the same time of a neighbouring cycle, if it was observed
        source = step + k * period
        good = (source >= 0) & (source < size) & ~found & (period < size)
        good &= seen.gather(0, source.clamp(0, size - 1))
        seasonal = torch.where(good, take(source.clamp(0, size - 1)), seasonal)
        found |= good
    return {**out, 'seasonal': seasonal}
