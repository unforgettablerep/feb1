"""Prints the tables of the report from ../results/*.jsonl (Markdown).      python tables.py [main longer tasks same seeds controls lost bursts memory mixed cut eight other ablations]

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
MODELS = ('vLinear (2026)', 'CvLoss (2026)', 'PhiMixer (2026)', 'TVTS (2026)', 'GTR (2026)', 'OLinear', 'TQNet', 'SimpleTM')


def read(name):
    path = os.path.join(HERE, '../results', name)
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


def pct(v, digits=1):
    v = round(v, digits)
    return f'{v:+.{digits}f}%'.replace('-', '−') if v else f'{0:.{digits}f}%'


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


# published averages over 96, 192, 336, 720 steps for models that see longer windows: OLinear (2505.08550, table 26), GTR (2602.10847, table 11)
LONGER = {
    'OLinear，96–720 步里挑最好的': dict(ETTm1=(.338, .365), Weather=(.221, .251), ECL=(.151, .240), Traffic=(.382, .240), Solar=(.189, .211)),
    'GTR，336 步': dict(ETTh1=(.415, .428), ETTh2=(.345, .393), ETTm1=(.345, .377), ETTm2=(.254, .314), Weather=(.227, .264), ECL=(.159, .254), Solar=(.196, .252)),
    'GTR，720 步': dict(ETTh1=(.421, .437), ETTh2=(.349, .397), ETTm1=(.348, .381), ETTm2=(.253, .317), Weather=(.225, .266), ECL=(.158, .256), Solar=(.197, .259)),
}


def longer(budget=88):
    """the packets against published models whose windows are longer than 96 steps"""
    E, pairs = errors(), collections.defaultdict(list)
    print('| MSE / MAE | **一包 11 字节** | ' + ' | '.join(LONGER) + ' |\n|' + '---|' * (2 + len(LONGER)))
    for d in ORDER:
        mine = average(E, d, budget)
        if mine and any(d in v for v in LONGER.values()):
            print(f'| {d} | **{two(mine)}** | ' + ' | '.join(two(v[d]) if d in v else '—' for v in LONGER.values()) + ' |')
            for k, v in LONGER.items():
                if d in v:
                    pairs[k].append((mine, v[d]))
    print('| **11 字节相对它** | | ' + ' | '.join('{} / {}'.format(*map(pct, change(pairs[k]))) if pairs[k] else '—' for k in LONGER) + ' |')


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
    """the same information: sensors that know nothing but the window; and the cloud with all raw data, nothing rounded"""
    E, W, A = errors(), errors('window.jsonl'), errors('everything.jsonl')
    done = [k for k in TASKS if 88 in W.get(k, {}) and 88 in E.get(k, {})]
    raw = [k for k in done if 1536 in A.get(k, {})]
    columns = [(W, 32, done), (W, 88, done), (E, 32, done), (E, 88, done), (A, 1536, raw)]
    print('| 任务 | 只看窗口，4 字节 | 只看窗口，11 字节 | 加上慢变状态，4 字节 | 加上慢变状态，11 字节 | 对照：云端有全部原始数据 |\n|---|---|---|---|---|---|')
    cell = lambda pairs: '{} / {}'.format(*map(pct, change(pairs))) if pairs else '—'
    for k in done:
        print(f'| {k[0]}‑{k[1]} | ' + ' | '.join(cell([(e[k][b], e[k]['complete'])] if k in some else []) for e, b, some in columns) + ' |')
    if done:
        print(f'| **{len(done)} 组平均** | ' + ' | '.join(cell([(e[k][b], e[k]['complete']) for k in some] if some == done else []) for e, b, some in columns) + ' |')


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


def lost(what='lost'):
    rows = deployment(what)
    sets = [d for d in ORDER if any(r['data'] == d for r in rows)]
    print('| 丢失率 | 读数，线性插值 | 读数，填往常的值 | 读数，条件均值修补 | **11 字节的包** |\n|---|---|---|---|---|')
    for p in sorted({r['loss'] for r in rows}):
        some = [r for r in rows if r['loss'] == p]
        print(f'| {100 * p:.0f}% | ' + ' | '.join('{} / {}'.format(*map(pct, change([(r[k]['test'], r['complete']['test']) for r in some]))) for k in ('lines', 'hours', 'mean', 'packet')) + ' |')
    print(f'\n({len(sets)} data sets)\n\n| 丢失 30%：修补 → 包 | ' + ' | '.join(sets) + ' |\n|' + '---|' * (1 + len(sets)))
    print('| MSE | ' + ' | '.join(next('{} → {}'.format(*(pct(100 * (r[k]['test'][0] / r['complete']['test'][0] - 1)) for k in ('mean', 'packet'))) for r in rows if r['data'] == d and r['loss'] == .3) for d in sets) + ' |')


def bursts():
    """losses in series, four reports long on average"""
    lost('bursts')


def memory():
    """new packets read together with the last four ones of the same sensor"""
    rows = {(r['data'], r['budget']): r for r in deployment('memory')}
    sets = [d for d in ORDER if (d, 88) in rows]
    if not sets:
        return
    print('| | 4 字节，只看新包 | 4 字节，云端记得以前的包 | 11 字节，只看新包 | 11 字节，云端记得以前的包 |\n|---|---|---|---|---|')
    for some in [[d] for d in sets] + [sets]:
        cells = ['{} / {}'.format(*map(pct, change([(rows[d, b][k]['test'], rows[d, b]['complete']['test']) for d in some]))) for b in (32, 88) for k in ('packet', 'memory')]
        print(f'| {some[0] if len(some) == 1 and len(sets) > 1 else f"**{len(sets)} 个数据集平均**"} | ' + ' | '.join(cells) + ' |')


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
    """other forecasters in the cloud: complete windows, packets trained for them, packets trained for T-Mamba without and with a new training of the cloud's part"""
    mine, moved = collections.defaultdict(dict), {(r['data'], r['H'], r['to'], r['budget']): r for r in read('exchange.jsonl')}
    for r in read('other.jsonl'):
        mine[r['data'], r['H'], r['forecaster']][r['budget']] = r
    print('| 数据集 | 云端的预测器 | 完整窗口 | 传感器和云端都为它训练 | 沿用 T‑Mamba 的编码，什么都不改 | 沿用 T‑Mamba 的编码，只重训云端 |\n|---|---|---|---|---|---|')
    cell = lambda r, k, ref: '{} / {}'.format(*map(pct, change([(r[k]['test'], r[ref]['test'])]))) if r and k in r else '—'
    for (d, H, kind), r in mine.items():
        if 88 in r:
            m = moved.get((d, H, kind, 88))
            print(f'| {d}‑{H} | {kind} | {two(r[88]["complete"]["test"])} | {cell(r[88], "packet", "complete")} | {cell(m, "packet", "whole")} | {cell(m, "cloud", "whole")} |')


WITHOUT = collections.OrderedDict(start='不训练，只用起点', plain='起点不按预测器的灵敏度加权', correction='云端不加修正', width='没有包头（只有一档幅度）', units='不区分一周里的忙闲时段',
                                  budget='只按 11 字节训练', frozen='预测器不冻结，和编码一起训练')


def ablations():
    """one part of the method less, 96 steps ahead"""
    rows, E = collections.defaultdict(dict), errors()
    for r in read('ablations.jsonl'):
        rows[r['without'], r['budget']][r['data']] = (r['packet']['test'], r['complete']['test'])
    sets = [d for d in ORDER if all(d in rows[w, b] for w in WITHOUT if w != 'frozen' for b in (32, 88)) and 88 in E.get((d, 96), {})]
    if not sets:
        return
    line = lambda name, pairs: print(f'| {name} | ' + ' | '.join('{} / {}'.format(*map(pct, change(v))) for v in pairs) + ' |')
    print('| | 4 字节 | 11 字节 |\n|---|---|---|')
    line('**完整的方法**', [[(E[d, 96][b], E[d, 96]['complete']) for d in sets] for b in (32, 88)])
    parts = [(w, name) for w, name in WITHOUT.items() if all(d in rows[w, 88] for d in sets)]
    for w, name in parts:
        line(name, [[rows[w, b][d] for d in sets] for b in (32, 88)])
    print(f'\n({len(sets)} data sets: {", ".join(sets)})\n\n| 11 字节 | ' + ' | '.join(sets) + ' |\n|' + '---|' * (1 + len(sets)))
    line('**完整的方法**', [[(E[d, 96][88], E[d, 96]['complete'])] for d in sets])
    for w, name in parts:
        line(name, [[rows[w, 88][d]] for d in sets])


if __name__ == '__main__':
    for name in sys.argv[1:] or ['main', 'longer', 'tasks', 'same', 'seeds', 'controls', 'lost', 'bursts', 'memory', 'mixed', 'cut', 'eight', 'other', 'ablations']:
        print(f'## {name}\n')
        globals()[name]()
        print()
