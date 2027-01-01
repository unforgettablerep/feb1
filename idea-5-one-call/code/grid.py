"""A forecast that somebody else made: the day-ahead forecasts of the Belgian grid operator (Elia: wind, solar, load; median with P10 and P90; every 15 minutes, 2025 and 2026),
kept fresh with the measurements by the same updater.  No foundation model is involved, and the updater has seen nothing of this kind.

    python grid.py get FOLDER                                              downloads the three public files
    python grid.py wind|solar|load FOLDER ../updater.npz [--out ../results/grid.jsonl]

At every time t the last 96 measurements are compared with the day-ahead forecasts that were valid for them, and the next 12 hours are corrected.  For comparison:
the day-ahead forecast itself, the last measurement, and the most recent forecast of the operator.  When that one was issued is not in the file: it can be later than t.
"""
import argparse
import collections
import csv
import json
import os
import shutil
import urllib.parse
import urllib.request

import numpy as np
import torch

from benchmark import changes
from train import load
from updater import W, prepare, rule

H, LEADS, FROM = 96, (0, 3, 7, 11, 23, 47), np.datetime64('2025-01-01T00:00')
URL = 'https://opendata.elia.be/api/explore/v2.1/catalog/datasets/{}/exports/csv?where=' + urllib.parse.quote("datetime>=date'2025-01-01'") + '&limit=-1&delimiter=%3B'
# file, measured column, day-ahead forecast (11h: the version of 11 a.m. the day before), time of day (UTC, quarter-hours) from which tomorrow's forecast is known, step
KIND = dict(wind=('ods031', 'measured', 'dayahead11h', 44, 23), solar=('ods032', 'measured', 'dayahead11h', 44, 47), load=('ods001', 'totalload', 'dayahead', 72, 29))


def read(folder, kind):
    """{series: [time, 6]}: measured, forecast, P10, P90, most recent forecast, capacity"""
    source, measured, ahead, _, _ = KIND[kind]
    columns = measured, ahead + 'forecast', ahead + 'confidence10', ahead + 'confidence90', 'mostrecentforecast', 'monitoredcapacity'
    n, S = 729 * 96, {}
    with open(f'{folder}/elia_{source}.csv', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f, delimiter=';'):
            name = ' '.join(filter(None, (r.get('offshoreonshore'), r.get('region') or 'Belgium', r.get('gridconnectiontype'))))
            i = int((np.datetime64(r['datetime'][:16]) - FROM) / np.timedelta64(15, 'm'))
            if 0 <= i < n and not (kind == 'solar' and name in ('Belgium', 'Flanders', 'Wallonia')):          # sums of the provinces
                S.setdefault(name, np.full((n, 6), np.nan, 'float32'))[i] = [float(r[c]) if r.get(c) else np.nan for c in columns]
    return S


def rows(A, t, known_from):
    """the situation at the times t: 96 quarter-hours up to now, 96 ahead"""
    i = t[:, None] + np.arange(1 - W, H + 1)
    w = A[i]
    known = (i // 96 <= t[:, None] // 96) | ((i // 96 == t[:, None] // 96 + 1) & (t[:, None] % 96 >= known_from))
    before = w[:, np.maximum(np.arange(W + H) - 96, 0)]                                   # not known yet: the forecast of the day before
    q = np.where(known[:, :, None], w[:, :, [2, 1, 3]], before[:, :, [2, 1, 3]]).transpose(0, 2, 1)
    return q, w[:, :, 0], w[:, W:, 4]


@torch.no_grad()
def evaluate(A, kind, net):
    """-> times, {method: absolute errors [n, 48] in % of the capacity (load: of the mean load)}"""
    _, _, _, known_from, step = KIND[kind]
    t = np.arange(96 * 4, len(A) - H, step)
    q, y, recent = rows(A, t, known_from)
    history = np.stack([A[a - W - 127 - 96:a - W + 1, 0] for a in t])
    ok = np.isfinite(q).all((1, 2)) & np.isfinite(y).all(1) & np.isfinite(recent).all(1) & np.isfinite(history).all(1)
    t, q, y, recent, history = t[ok], *(torch.from_numpy(v[ok]) for v in (q, y, recent, history))
    x = prepare(*q.unbind(1), history[:, -96:], y, torch.from_numpy(changes(history.numpy().T)), torch.full((len(t), 1), W), H)
    now, truth = y[:, W - 1:W], y[:, W:]
    F = {'day-ahead': x['old'][:, 0], 'last value': now.expand(-1, H), 'rule': (x['old'] + rule(x))[:, 0], 'ours': (x['old'] + net(x))[:, 0], 'most recent': recent}
    size = float(np.nanmedian(A[:, 5])) if np.isfinite(A[:, 5]).any() else float(np.nanmean(A[:, 0]))
    return t, {k: (100 * (f.clamp(min=0) - truth).abs() / size)[:, :48].numpy() for k, f in F.items()}


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('what', choices=('get', *KIND))
    a.add_argument('folder')
    a.add_argument('updater', nargs='?')
    a.add_argument('--out')
    a = a.parse_args()
    if a.what == 'get':
        os.makedirs(a.folder, exist_ok=True)
        for source, *_ in KIND.values():
            with urllib.request.urlopen(urllib.request.Request(URL.format(source), headers={'User-Agent': 'research-client/1.0'}), timeout=300) as r, open(f'{a.folder}/elia_{source}.csv', 'wb') as out:
                shutil.copyfileobj(r, out)
        raise SystemExit
    torch.set_num_threads(1)
    net, total, months = load(a.updater), collections.defaultdict(list), collections.defaultdict(list)
    for name, A in read(a.folder, a.what).items():
        t, E = evaluate(A, a.what, net)
        month = (FROM + t * np.timedelta64(15, 'm')).astype('datetime64[M]')
        r = dict(kind=a.what, series=name, times=len(t), errors={k: e.mean(0).round(4).tolist() for k, e in E.items()},
                 months={str(m): {k: round(float(e[month == m, :12].mean()), 4) for k, e in E.items()} for m in np.unique(month)})
        if a.out:
            with open(a.out, 'a') as out:
                out.write(json.dumps(r) + '\n')
        for k, e in E.items():
            total[k].append(e.mean(0))
        for m, v in r['months'].items():
            months[m].append([v[k] for k in ('day-ahead', 'most recent', 'ours')])
        print(f'{a.what} {name} ({len(t)} times), mean of the next 3 h: ' + ', '.join(f'{k} {e[:, :12].mean():.2f}' for k, e in E.items()), flush=True)
    print(f'{a.what}, mean of {len(total["ours"])} series; absolute error in % after 15 min, 1, 2, 3, 6, 12 h | mean of the next 3 h')
    for k, e in total.items():
        e = np.mean(e, 0)
        print(f'   {k:12s}', ' '.join(f'{e[j]:6.2f}' for j in LEADS), f' | {e[:12].mean():.2f}')
    M = np.array([np.mean(v, 0) for v in months.values()])
    print(f'   months: {len(M)}; ours below the day-ahead forecast in {(M[:, 2] < M[:, 0]).sum()}, below the most recent forecast of the operator in {(M[:, 2] < M[:, 1]).sum()}')
