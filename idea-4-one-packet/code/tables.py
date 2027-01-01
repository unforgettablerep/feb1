"""Prints the tables of the report from ../results/*.jsonl (Markdown).      python tables.py [main tasks same seeds controls lost mixed cut eight other exchange]

Published numbers of other models: scripts/table.py of the t-mamba repository (environment variable TMAMBA); their sources are written there.
"""
import collections
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.environ.get('TMAMBA', os.path.join(HERE, '../../../t-mamba')), 'scripts'))
import table as published                                                # noqa: E402

LONG, SHORT = (96, 192, 336, 720), (12, 24, 48, 96)
ORDER = ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Weather', 'Exchange', 'ECL', 'Traffic', 'Solar', 'PEMS04', 'PEMS08')
TASKS = [(d, h) for d in ORDER for h in (SHORT if d.startswith('PEMS') else LONG)]
MODELS = ('vLinear (2026)', 'OLinear', 'CvLoss (2026)', 'GTR (2026)', 'TQNet', 'SimpleTM')


def read(name):
    path = os.path.join(HERE, '../results', name)
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


def pct(v, digits=1):
    return f'{v:+.{digits}f}%'.replace('-', '−')


def two(v, digits=3):
    return f'{v[0]:.{digits}f} / {v[1]:.{digits}f}'


def change(pairs):
    """geometric mean of the ratios of (MSE, MAE) pairs -> % for both"""
    return [100 * (math.exp(sum(math.log(a[i] / b[i]) for a, b in pairs) / len(pairs)) - 1) for i in (0, 1)]


def mean(v):
    v = list(v)
    return [sum(x[i] for x in v) / len(v) for i in (0, 1)]


def errors(name='benchmark.jsonl', part='test', seed=0):
    """{(data, H): {budget: (MSE, MAE), 'complete': ...}}"""
    out = collections.defaultdict(dict)
    for r in read(name):
        if r['seed'] == seed:
            out[r['data'], r['H']].update({r['budget']: r['packet'][part], 'complete': r['complete'][part]})
    return out


def average(E, d, key):
    hs = [h for n, h in TASKS if n == d]
    return mean(E[d, h][key] for h in hs) if all(key in E.get((d, h), {}) for h in hs) else None


def main(budget=88):
    """averages over the horizons: the packets, the same forecaster with complete windows, published models"""
    E = errors()
    other = {m: dict(zip(published.NAMES, published.PUBLISHED[m])) for m in MODELS}
    print('| MSE / MAE | **一包 11 字节** | 一包 4 字节 | 同一个 T‑Mamba，完整窗口（192 字节） | ' + ' | '.join(m.replace(' (2026)', '') for m in MODELS) + ' |\n|' + '---|' * (4 + len(MODELS)))
    pairs = collections.defaultdict(list)
    for d in ORDER:
        mine = average(E, d, budget)
        if not mine:
            continue
        row = {'4': average(E, d, 32), 'full': average(E, d, 'complete'), **{m: other[m].get(d) for m in MODELS}}
        if d.startswith('PEMS'):
            row['CvLoss (2026)'] = None                                   # averages without 96 steps
        for k, v in row.items():
            if v:
                pairs[k].append((mine, v))
        print(f'| {d} | **{two(mine)}** | ' + ' | '.join(two(v) if v else '—' for v in row.values()) + ' |')
    print('| **11 字节相对它** | | ' + ' | '.join('{} / {}'.format(*map(pct, change(pairs[k]))) if pairs[k] else '—' for k in ('4', 'full', *MODELS)) + ' |')
    print(f'\n({len(pairs["full"])} data sets) lower MSE / MAE on so many: ' + ', '.join(f'{k} {sum(a[0] < b[0] for a, b in v)} / {sum(a[1] < b[1] for a, b in v)} of {len(v)}' for k, v in pairs.items()))


def tasks():
    """every task, change against the same forecaster with complete windows"""
    E = errors()
    print('| 任务 | 完整窗口 | 4 字节 | 11 字节 | 16 字节 |\n|---|---|---|---|---|')
    for k in TASKS:
        if 88 in E.get(k, {}):
            e = E[k]
            print(f'| {k[0]}‑{k[1]} | {two(e["complete"])} | ' + ' | '.join('{} / {}'.format(*map(pct, change([(e[b], e['complete'])]))) for b in (32, 88, 128) if b in e) + ' |')
    for b in (32, 88, 128):
        v = [(e[b], e['complete']) for e in E.values() if b in e]
        if v:
            print(b, len(v), 'tasks', *map(pct, change(v)), 'not worse in', sum(x[0][0] <= x[1][0] for x in v), 'MSE', sum(x[0][1] <= x[1][1] for x in v), 'MAE; worst', *(pct(max(100 * (x[0][i] / x[1][i] - 1) for x in v)) for i in (0, 1)))


def same():
    """the same information: sensors that know nothing but the window"""
    E, W = errors(), errors('window.jsonl')
    print('| 任务 | 只看窗口，4 字节 | 只看窗口，11 字节 | 加上慢变状态，4 字节 | 加上慢变状态，11 字节 |\n|---|---|---|---|---|')
    done = [k for k in TASKS if 88 in W.get(k, {}) and 88 in E.get(k, {})]
    for k in done:
        print(f'| {k[0]}‑{k[1]} | ' + ' | '.join('{} / {}'.format(*map(pct, change([(e[k][b], e[k]['complete'])]))) for e in (W, E) for b in (32, 88)) + ' |')
    if done:
        print(f'| **{len(done)} 组平均** | ' + ' | '.join('{} / {}'.format(*map(pct, change([(e[k][b], e[k]['complete']) for k in done]))) for e in (W, E) for b in (32, 88)) + ' |')


def seeds():
    """spread over the seeds of the code"""
    out = collections.defaultdict(dict)
    for r in read('benchmark.jsonl'):
        out[r['data'], r['H'], r['budget']][r['seed']] = [100 * (a / b - 1) for a, b in zip(r['packet']['test'], r['complete']['test'])]
    out = {k: v for k, v in out.items() if len(v) > 1}
    spread = [[max(x[i] for x in v.values()) - min(x[i] for x in v.values()) for i in (0, 1)] for k, v in out.items() if k[2] == 88]
    if spread:
        print(f'{len(spread)} tasks with {min(map(len, out.values()))} to {max(map(len, out.values()))} seeds, 11 bytes: largest minus smallest change, median',
              *(f'{sorted(s[i] for s in spread)[len(spread) // 2]:.2f}' for i in (0, 1)), 'largest', *(f'{max(s[i] for s in spread):.2f}' for i in (0, 1)))


CODES = collections.OrderedDict(mean='分段平均（PAA）', dct='余弦变换', pmc='分段常数，带误差界（PMC）', pca='主成分（重建最优的线性码）', codebook='码本（向量量化）', learned='同一结构，按重建误差训练',
                                forecast='**本文，只看窗口**', direct='传感器自己预测，只发预测的系数（云端没有网络）')


def controls(budgets=(16, 32, 64, 88, 128)):
    """other codes with the same number of bits"""
    rows = collections.defaultdict(dict)
    for r in read('controls.jsonl'):
        rows[r['code'], r['budget']][r['data']] = (r['packet']['test'], r['complete']['test'])
    sets = [d for d in ORDER if all(d in rows[c, 88] for c in CODES)]
    print('| 编码 | ' + ' | '.join(f'{b // 8} 字节' for b in budgets) + ' |\n|' + '---|' * (1 + len(budgets)))
    for c, name in CODES.items():
        if sets:
            print(f'| {name} | ' + ' | '.join('{} / {}'.format(*map(pct, change([rows[c, b][d] for d in sets]))) for b in budgets) + ' |')
    print(f'\n({len(sets)} data sets: {", ".join(sets)})\n\n| 11 字节 | ' + ' | '.join(sets) + ' |\n|' + '---|' * (1 + len(sets)))
    for c, name in CODES.items():
        if sets:
            print(f'| {name} | ' + ' | '.join('{} / {}'.format(*map(pct, change([rows[c, 88][d]]))) for d in sets) + ' |')


def deployment(what):
    return [r for r in read('deployment.jsonl') if r['what'] == what]


def lost():
    rows = deployment('lost')
    sets = [d for d in ORDER if any(r['data'] == d for r in rows)]
    print('| 丢失率 | 读数，线性插值 | 读数，填往常的值 | 读数，条件均值修补 | **11 字节的包** |\n|---|---|---|---|---|')
    for p in sorted({r['loss'] for r in rows}):
        some = [r for r in rows if r['loss'] == p]
        print(f'| {100 * p:.0f}% | ' + ' | '.join('{} / {}'.format(*map(pct, change([(r[k]['test'], r['complete']['test']) for r in some]))) for k in ('lines', 'hours', 'mean', 'packet')) + ' |')
    print(f'\n({len(sets)} data sets)\n\n| 丢失 30%：修补 → 包 | ' + ' | '.join(sets) + ' |\n|' + '---|' * (1 + len(sets)))
    print('| MSE | ' + ' | '.join(next('{} → {}'.format(*(pct(100 * (r[k]['test'][0] / r['complete']['test'][0] - 1)) for k in ('mean', 'packet'))) for r in rows if r['data'] == d and r['loss'] == .3) for d in sets) + ' |')


def mixed():
    rows = deployment('mixed')
    shares = sorted({r['share'] for r in rows})
    print('| 发包的传感器 | ' + ' | '.join(f'{100 * s:.0f}%' for s in shares) + ' |\n|' + '---|' * (1 + len(shares)))
    print('| MSE / MAE | ' + ' | '.join('{} / {}'.format(*map(pct, change([(r['packet']['test'], r['complete']['test']) for r in rows if r['share'] == s]))) for s in shares) + ' |')


def cut():
    rows = deployment('cut')
    budgets = sorted({r['budget'] for r in rows})
    print('| 字节 | ' + ' | '.join(f'{b // 8}' for b in budgets) + ' |\n|' + '---|' * (1 + len(budgets)))
    for k, name in (('packet', '按这个长度打包'), ('cut', '22 字节的包，只留前面这些')):
        print(f'| {name} | ' + ' | '.join('{} / {}'.format(*map(pct, change([(r[k]['test'], r['complete']['test']) for r in rows if r['budget'] == b]))) for b in budgets) + ' |')


def eight():
    rows = deployment('eight_bits')
    for b in sorted({r['budget'] for r in rows}):
        some = [r for r in rows if r['budget'] == b]
        print(b, len(some), 'data sets; 8-bit weights against exact ones', *map(lambda v: pct(v, 2), change([(r['rounded']['test'], r['packet']['test']) for r in some])), 'largest',
              pct(max(100 * (r['rounded']['test'][0] / r['packet']['test'][0] - 1) for r in some), 2))


def other():
    """other forecasters: complete windows, packets trained for them, packets trained for T-Mamba"""
    mine, moved = collections.defaultdict(dict), {(r['data'], r['to'], r['budget']): r for r in read('exchange.jsonl')}
    for r in read('other.jsonl'):
        mine[r['data'], r['forecaster']][r['budget']] = r
    print('| 数据集 | 云端的预测器 | 完整窗口 | 为它训练的包，11 字节 | 为 T‑Mamba 训练的包，11 字节 |\n|---|---|---|---|---|')
    for (d, kind), r in mine.items():
        m = moved.get((d, kind, 88))
        print(f'| {d} | {kind} | {two(r[88]["complete"]["test"])} | ' + '{} / {}'.format(*map(pct, change([(r[88]['packet']['test'], r[88]['complete']['test'])]))) + ' | '
              + ('{} / {}'.format(*map(pct, change([(m['packet']['test'], m['whole']['test'])]))) if m else '—') + ' |')


if __name__ == '__main__':
    for name in sys.argv[1:] or ['main', 'tasks', 'same', 'seeds', 'controls', 'lost', 'mixed', 'cut', 'eight', 'other']:
        print(f'## {name}\n')
        globals()[name]()
        print()
