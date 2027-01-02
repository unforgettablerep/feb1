"""Prints the tables of the report from ../results/*.jsonl (Markdown).      python tables.py [main longer tasks models gap single ways unseen absolute equal recent asked band grid cost]

Results of T-Mamba and published numbers of other models: results/benchmark_v2.jsonl and scripts/table.py of the t-mamba repository (environment variable TMAMBA);
the sources are written there.
"""
import collections
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TMAMBA = os.environ.get('TMAMBA', os.path.join(HERE, '../../../t-mamba'))
sys.path.insert(0, os.path.join(TMAMBA, 'scripts'))
import table as published                                                # noqa: E402

LONG, SHORT = (96, 192, 336, 720), (12, 24, 48, 96)
ORDER = ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Weather', 'Exchange', 'ECL', 'Traffic', 'Solar', 'PEMS04', 'PEMS08')
MODELS = ('vLinear (2026)', 'CvLoss (2026)', 'PhiMixer (2026)', 'TVTS (2026)', 'GTR (2026)', 'OLinear', 'TQNet', 'SimpleTM')
NAMES = {'chronos-3-tiny': 'Chronos‑3 tiny', 'chronos-3-mini': 'Chronos‑3 mini', 'chronos-3-small': 'Chronos‑3 small', 'chronos-2': 'Chronos‑2', 'chronos-2-small': 'Chronos‑2 small',
         'timesfm-2.5': 'TimesFM‑2.5', 'toto-2': 'Toto‑2.0 22m', 'tirex': 'TiRex'}
MAIN = 'chronos-3-mini'
RELATED = ('ECL', 'Solar', 'Traffic', 'PEMS04', 'PEMS08')                # Chronos-3 was trained on the training parts of ECL and Solar and on other traffic data from California


def horizons(d):
    return SHORT if d.startswith('PEMS') else LONG


def read(name):
    path = os.path.join(HERE, '../results', name)
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


def two(v, digits=3):
    return f'{v[0]:.{digits}f} / {v[1]:.{digits}f}'


def pct(v, digits=1):
    v = round(v, digits)
    return f'{v:+.{digits}f}%'.replace('-', '−') if v else f'{0:.{digits}f}%'


def change(pairs):
    """geometric mean of the ratios of (MSE, MAE) pairs -> % for both"""
    return [100 * (math.exp(sum(math.log(a[i] / b[i]) for a, b in pairs) / len(pairs)) - 1) for i in (0, 1)]


def benchmark():
    """{method: {(data, H): (MSE, MAE)}}, T-Mamba v2 included"""
    out = collections.defaultdict(dict)
    for r in read('benchmark.jsonl'):
        out[r['method']][r['data'], r['H']] = r['mse'], r['mae']
    for key, seeds in next(iter(published.load([os.path.join(TMAMBA, 'results/benchmark_v2.jsonl')]).values())).items():
        out['T-Mamba v2'][key] = tuple(np.mean([[v['mse'], v['mae']] for v in seeds.values()], 0))
    return out


def average(E, d):
    return tuple(np.mean([E[d, h] for h in horizons(d)], 0)) if all((d, h) in E for h in horizons(d)) else None


def main():
    """averages over the four horizons: one call per 96 readings with and without the updater, T-Mamba v2, published models"""
    B = benchmark()
    other = {m: dict(zip(published.NAMES, published.PUBLISHED[m])) for m in MODELS}
    for m in MODELS:
        if m.startswith('CvLoss'):
            other[m] = {d: v for d, v in other[m].items() if not d.startswith('PEMS')}            # averages without 96 steps
    rows = [d for d in ORDER if average(B['ours'], d)]
    columns = {'一次调用，不更新': {d: average(B['old'], d) for d in rows}, 'T‑Mamba v2': {d: average(B['T-Mamba v2'], d) for d in rows}} | {m.replace(' (2026)', ''): other[m] for m in MODELS}
    print('| MSE / MAE | **Ours：一次调用 + 更新** | ' + ' | '.join(columns) + ' |\n|' + '---|' * (2 + len(columns)))
    pairs = collections.defaultdict(list)
    for d in rows:
        mine = average(B['ours'], d)
        for k, c in columns.items():
            if c.get(d):
                pairs[k].append((mine, c[d]))
        print(f'| {d} | **{two(mine)}** | ' + ' | '.join(two(c[d]) if c.get(d) else '—' for c in columns.values()) + ' |')
    print('| **Ours 相对它** | | ' + ' | '.join('{} / {}'.format(*map(pct, change(pairs[k]))) for k in columns) + ' |')
    clean = {k: [(average(B['ours'], d), c[d]) for d in rows if d not in RELATED and c.get(d)] for k, c in columns.items()}
    print('| **同上，只算 ETT、Weather、Exchange** | | ' + ' | '.join('{} / {}'.format(*map(pct, change(v))) for v in clean.values()) + ' |')
    print('| **Ours 更低的数据集** | | ' + ' | '.join(f'{sum(a[0] < b[0] for a, b in pairs[k])} / {sum(a[1] < b[1] for a, b in pairs[k])}（共 {len(pairs[k])}）' for k in columns) + ' |')
    seeds = [change([(average(B['ours'], d), average(B[s], d)) for d in rows]) for s in ('seed1', 'seed2') if all(average(B[s], d) for d in rows)]
    print('\nours against the two other seeds:', ', '.join('{} / {}'.format(*map(pct, s)) for s in seeds), '| against the parameter-free rule:', '{} / {}'.format(*map(pct, change([(average(B['ours'], d), average(B['rule'], d)) for d in rows]))))


# published averages over 96, 192, 336, 720 steps for models that see longer windows: OLinear (2505.08550, table 26), GTR (2602.10847, table 11)
LONGER = {
    'OLinear，96–720 步里挑最好的': dict(ETTm1=(.338, .365), Weather=(.221, .251), ECL=(.151, .240), Traffic=(.382, .240), Solar=(.189, .211)),
    'GTR，336 步': dict(ETTh1=(.415, .428), ETTh2=(.345, .393), ETTm1=(.345, .377), ETTm2=(.254, .314), Weather=(.227, .264), ECL=(.159, .254), Solar=(.196, .252)),
    'GTR，720 步': dict(ETTh1=(.421, .437), ETTh2=(.349, .397), ETTm1=(.348, .381), ETTm2=(.253, .317), Weather=(.225, .266), ECL=(.158, .256), Solar=(.197, .259)),
}


def longer():
    """against published models whose windows are longer than 96 steps"""
    B, pairs = benchmark(), collections.defaultdict(list)
    print('| MSE / MAE | **Ours，8192 步，一次调用** | ' + ' | '.join(LONGER) + ' |\n|' + '---|' * (2 + len(LONGER)))
    for d in ORDER:
        mine = average(B['ours'], d)
        if mine and any(d in v for v in LONGER.values()):
            print(f'| {d} | **{two(mine)}** | ' + ' | '.join(two(v[d]) if d in v else '—' for v in LONGER.values()) + ' |')
            for k, v in LONGER.items():
                if d in v:
                    pairs[k].append((mine, v[d]))
    print('| **Ours 相对它** | | ' + ' | '.join('{} / {}'.format(*map(pct, change(pairs[k]))) if pairs[k] else '—' for k in LONGER) + ' |')


def tasks():
    """all horizons"""
    B = benchmark()
    print('| 数据集 | 步长 | 不更新 | 无参数规则 | **Ours** | T‑Mamba v2 |\n|---|---|---|---|---|---|')
    for d in ORDER:
        for h in horizons(d):
            if (d, h) in B['ours']:
                print(f'| {d} | {h} | ' + ' | '.join(two(B[m][d, h]) for m in ('old', 'rule', 'ours', 'T-Mamba v2')) + ' |')


def extra(model, method, h, data=None):
    """error in % above calling the foundation model again at every reading, mean over the data sets (MSE, MAE)"""
    R = {(r['method'], r['data']): r for r in read('again.jsonl') if r['model'] == model}
    data = data or [d for d in ORDER if (method, d) in R]
    return tuple(100 * (np.mean([np.divide(R[method, d][str(h)], R['again', d][str(h)]) for d in data], 0) - 1)) if data else None


def models():
    """the same updater behind other foundation models"""
    print('| 基础模型（历史长度） | ' + ' | '.join(f'后 {h} 步：{k}' for h in (12, 96) for k in ('不更新', '无参数规则', '教科书公式', '**Ours**')) + ' |\n|' + '---|' * 9)
    done = {r['model'] for r in read('again.jsonl')}
    for name, L in [(MAIN, 2048), (MAIN, 8192)] + [(n, 2048) for n in NAMES if n != MAIN]:
        if f'{name}_{L}' in done:
            v = [[extra(f'{name}_{L}', m, h) for m in ('old', 'rule', 'textbook', 'ours')] for h in (12, 96)]
            print(f'| {NAMES[name]}（{L}） | ' + ' | '.join(('**{} / {}**' if j == 3 else '{} / {}').format(*map(pct, w)) for part in v for j, w in enumerate(part)) + ' |')


def single():
    """how often does the old forecast need an update at all?  Absolute error of single forecasts as a multiple of that after calling again, mean of the quantiles over the data sets"""
    R = {(r['method'], r['data']): r for r in read('again.jsonl') if r['model'] == f'{MAIN}_2048'}
    print('| 单次预测的误差 ÷ 重新调用的误差 | 一半的预测低于 | 75% 低于 | 90% 低于 | 95% 低于 |\n|---|---|---|---|---|')
    for h in (12, 96):
        for m, name in (('old', '不更新'), ('ours', '**Ours**')):
            print(f'| 后 {h} 步，{name} | ' + ' | '.join(f'{v:.2f}' for v in np.mean([R[m, d][f'{h} single'] for d in ORDER], 0)) + ' |')


def gap():
    """between two patches: a streaming foundation model takes in whole patches (32 readings), so that after 1, 8 or 24 further readings its forecast is still that of the last
    complete patch.  TiRex is recurrent and has patches of 32"""
    R = {(r['model'], r['method'], r['data']): r for r in read('again.jsonl')}

    def part(model, method, h):
        return [100 * (v - 1) for v in np.mean([np.divide(R[model, method, d][f'{h} by age'][j], R[model, 'again', d][f'{h} by age'][j]) for d in ORDER for j in (0, 1, 2)], 0)]
    print('| 上一个 patch 之后又来了 1、8、24 个读数 | 后 12 步：沿用 patch 结束时的预测 | 后 12 步：**Ours** | 后 96 步：沿用 patch 结束时的预测 | 后 96 步：**Ours** |\n|---|---|---|---|---|')
    for name, sets in (('TiRex（循环结构，patch 32）', ['tirex']), ('8 个基础模型平均', list(NAMES))):
        v = [np.mean([part(f'{n}_2048', m, h) for n in sets], 0) for h in (12, 96) for m in ('old', 'ours')]
        print(f'| {name} | ' + ' | '.join(('**{} / {}**' if j % 2 else '{} / {}').format(*map(pct, w)) for j, w in enumerate(v)) + ' |')


def ways():
    """other ways to keep the same forecasts fresh"""
    T = (('old', '不更新', '—'), ('kept', '把最新误差原样加到后面', '不用'), ('history', '以最新误差为条件，相关性取自历史（Baron 等的 copula）', '不用'),
         ('twice', '以最新误差为条件，相关性靠多问一次模型（Ask Twice）', '不用，但要多调用一次'), ('rule', '以最新误差为条件，相关性从扇形读出（本文的无参数规则）', '不用'),
         ('textbook', '以全部误差为条件，相关性用教科书的 ψ 权公式从扇形读出（Box–Jenkins，加了稳定化）', '不用'),
         ('fading', '最新误差按固定速度衰减（水文里的自回归误差校正）', '要'), ('smooth', '平滑后的误差按固定速度衰减', '要'), ('raft', 'RAFT：逐步长回归（气象）', '要'),
         ('gauss', '以全部误差为条件，协方差从旧预测估计（The Living Forecast 的更新公式）', '要'),
         ('ours', '**Ours（一套权重）**', '不用'), ('own', '**Ours，再用该数据集的旧调用训练 300 步**', '要'))
    print('| 做法 | 需要目标数据上的旧预测吗 | 后 12 步 | 后 96 步 |\n|---|---|---|---|')
    for m, name, needs in T:
        v = [extra(f'{MAIN}_2048', m, h) for h in (12, 96)]
        if v[0] is not None:
            print(f'| {name} | {needs} | ' + ' | '.join('{} / {}'.format(*map(pct, w)) for w in v) + ' |')


def unseen():
    """five-fold over the training collections: every collection is tested by an updater that has not seen it"""
    G = collections.defaultdict(list)
    for r in read('unseen.jsonl'):
        G[r['kind'], r['flat'], r['truth'], r['part'], r['excess'], r['when']].append(r)
    names = {('updater', False, .5, 1., 1.): '**Ours**', ('box', False, .5, 1., 1.): '同样输入，换成普通网络（没有衰减律）', ('updater', True, .5, 1., 1.): '不看扇形，只给中位数',
             ('updater', False, .5, 1., 0.): '扇形以外的大意外只压缩、不传递', ('updater', False, 1., 1., 1.): '只学真实值', ('updater', False, 0., 1., 1.): '只学“再调用一次”的答案',
             ('updater', False, .5, .5, 1.): '训练数据减半'}
    print('| 做法 | 参数 | 准时：后 12 步 | 准时：后 96 步 | 晚到：后 12 步 | 晚到：后 96 步 | Ours 更低的集合（准时，后 12 / 96 步 MSE） |\n|---|---|---|---|---|---|---|')

    def line(rows, k):
        v = 100 * (np.mean([r[k] for r in rows], 0) - 1)
        return [f'{pct(v[0])} / {pct(v[1])}', f'{pct(v[2])} / {pct(v[3])}']
    base = [G['updater', False, .5, 1., 1., w] for w in ('on time', 'late')]
    mine = {r['collection']: r['new'] for r in base[0]}

    def better(rows, k):
        rows = [r for r in rows if r['collection'] in mine]
        return ' / '.join(str(sum(mine[r['collection']][j] < r[k][j] for r in rows)) for j in (0, 2)) + f'（共 {len(rows)}）'
    if base[0]:
        print(f'| 不更新 | 0 | ' + ' | '.join(c for b in base for c in line(b, 'old')) + f' | {better(base[0], "old")} |')
        print(f'| 无参数规则 | 0 | ' + ' | '.join(c for b in base for c in line(b, 'rule')) + f' | {better(base[0], "rule")} |')
    for k, name in names.items():
        rows = [G[(*k, w)] for w in ('on time', 'late')]
        if rows[0]:
            print(f'| {name} | {rows[0][0]["parameters"]} | ' + ' | '.join(c for b in rows for c in line(b, 'new')) + (' | — |' if name == '**Ours**' else f' | {better(rows[0], "new")} |'))
    print('\ncollections:', len(base[0]))


def absolute():
    """one call with a long history and updates against calling again with a short one or with a smaller model (same windows)"""
    R = {(r['model'], r['method'], r['data']): r for r in read('absolute.jsonl')}
    names = [d for d in ORDER if (f'{MAIN}_8192', 'ours', d) in R]
    print('| 做法 | 每 96 个读数调用几次 | 后 12 步 MSE / MAE | 后 96 步 MSE / MAE |\n|---|---|---|---|')
    for model, method, name, calls in (('chronos-3-tiny_2048', 'again', '更小的模型（Chronos‑3 tiny），历史 2048，每个读数都调用', 96), (f'{MAIN}_2048', 'old', 'Chronos‑3 mini，历史 2048，不更新', 1),
                                       (f'{MAIN}_2048', 'again', 'Chronos‑3 mini，历史 2048，每个读数都调用', 96), (f'{MAIN}_8192', 'old', 'Chronos‑3 mini，历史 8192，不更新', 1),
                                       (f'{MAIN}_8192', 'ours', '**Chronos‑3 mini，历史 8192，Ours**', 1), (f'{MAIN}_8192', 'again', 'Chronos‑3 mini，历史 8192，每个读数都调用', 96)):
        print(f'| {name} | {calls} | ' + ' | '.join(('**{}**' if method == 'ours' else '{}').format(two(np.mean([R[model, method, d][h] for d in names], 0))) for h in ('12', '96')) + ' |')
    print('\ndata sets:', len(names), 'windows:', sum(R[f'{MAIN}_8192', 'ours', d]['rows'] for d in names))


def equal():
    """the same computing time spent on a smaller model that is called more often and not updated (windows of `absolute`, errors interpolated between the six ages)"""
    C = {(r['what'], r.get('context')): r for r in read('cost.jsonl')}
    R = {(r['model'], r['method'], r['data']): r for r in read('absolute.jsonl')}
    ages, small, big = [1, 8, 24, 48, 72, 95], 'chronos-3-tiny', f'{MAIN}_8192'
    update = C['update', None]
    calls = (C[MAIN, 8192]['seconds'] + update['start'] + 96 * update['seconds']) / C[small, 2048]['seconds']
    print('| 同样的计算时间 | 每 96 个读数调用几次 | 后 12 步 MSE / MAE | 后 96 步 MSE / MAE |\n|---|---|---|---|')
    cells = []
    for h in ('12', '96'):
        old, again = (np.mean([R[f'{small}_2048', m, d][f'{h} by age'] for d in ORDER], 0) for m in ('old', 'again'))
        cells.append([float(np.mean(again[:, i]) * np.interp(np.arange(0, 96 / calls), [0, *ages], [1, *(old / again)[:, i]]).mean()) for i in (0, 1)])
    print(f'| Chronos‑3 tiny，历史 2048，不更新 | {calls:.1f} | ' + ' | '.join(map(two, cells)) + ' |')
    mine = [np.mean([R[big, 'ours', d][h] for d in ORDER], 0) for h in ('12', '96')]
    print('| **Chronos‑3 mini，历史 8192，Ours** | 1 | ' + ' | '.join(f'**{two(v)}**' for v in mine) + ' |')
    print('| 小模型高出 | | ' + ' | '.join('{} / {}'.format(*(pct(100 * (a / b - 1), 0) for a, b in zip(*v))) for v in zip(cells, mine)) + ' |')


def recent():
    """series that were measured after the training data of the foundation model ends"""
    R = {(r['method'], r['data']): r for r in read('again.jsonl') if r['model'] == f'{MAIN}_8192'}
    print('| 2025 年 7 月以后的数据 | 调用次数 | 后 12 步：不更新 | 后 12 步：无参数规则 | 后 12 步：**Ours** | 后 96 步：不更新 | 后 96 步：无参数规则 | 后 96 步：**Ours** |\n|' + '---|' * 8)
    for d, name in (('river', '河流水位，波托马克河流域'), ('airport', '气象，美国 16 个机场'), ('river2', '河流水位，威拉米特河流域（方法定稿后才第一次评测）'), ('airport2', '气象，美国以外 16 个机场（方法定稿后才第一次评测）')):
        if ('ours', d) in R:
            v = [extra(f'{MAIN}_8192', m, h, [d]) for h in (12, 96) for m in ('old', 'rule', 'ours')]
            print(f'| {name} | {R["ours", d]["rows"]} | ' + ' | '.join(('**{} / {}**' if j % 3 == 2 else '{} / {}').format(*map(pct, w)) for j, w in enumerate(v)) + ' |')


def asked():
    """the foundation model is asked again only after a large surprise"""
    R = {(r['model'], r['method'], r['data']): r for r in read('again.jsonl')}
    print('| | 每 96 个读数最多多调用几次 | 11 个数据集：后 12 步 | 11 个数据集：后 96 步 | 每 96 个读数最多多调用几次 | 2025 年 7 月以后的 4 组：后 12 步 | 2025 年 7 月以后的 4 组：后 96 步 |\n|' + '---|' * 7)
    for m, name in (('ours', '只调用一次'), ('ask above 7', '最新误差超过 7 个扇形宽度时再问一次'), ('ask above 4', '超过 4 个'), ('ask above 2', '超过 2 个')):
        cells = []
        for model, sets in ((f'{MAIN}_2048', ORDER), (f'{MAIN}_8192', ('river', 'airport', 'river2', 'airport2'))):
            cells += [f'{96 * np.mean([R[model, m, d].get("asked", 0) for d in sets]):.1f}', *('{} / {}'.format(*map(pct, extra(model, m, h, sets))) for h in (12, 96))]
        print(f'| {name} | ' + ' | '.join(cells) + ' |')


def band():
    G = collections.defaultdict(list)
    for r in read('band.jsonl'):
        G[r['method']].append(r)
    print('| 80% 区间 | 后 12 步：覆盖率 | 后 12 步：分位损失（相对重新调用） | 后 96 步：覆盖率 | 后 96 步：分位损失 |\n|---|---|---|---|---|')
    for m, name in (('old', '旧扇形，不更新'), ('shifted', '只平移，不收窄'), ('ours', '**Ours：平移并收窄**'), ('again', '重新调用')):
        cells = []
        for h in ('12', '96'):
            cells += [f'{100 * np.mean([r[h][0] for r in G[m]]):.0f}%', pct(100 * (np.mean([r[h][1] / b[h][1] for r, b in zip(G[m], G['again'])]) - 1)) if m != 'again' else '0']
        print(f'| {name} | ' + ' | '.join(cells) + ' |')


def grid():
    G = collections.defaultdict(list)
    for r in read('grid.jsonl'):
        G[r['kind']].append(r)
    print('| 平均绝对误差 | 序列 | 官方日前预测 | 官方最近一次预测 | 最后一个实测值 | 无参数规则 | **Ours** | Ours 低于日前预测的月份 |\n|' + '---|' * 8)
    for kind, name in (('wind', '风电（占装机容量 %）'), ('solar', '光伏（占装机容量 %）'), ('load', '负荷（占平均负荷 %）')):
        rows = G[kind]
        v = {m: np.mean([np.mean(r['errors'][m][:12]) for r in rows]) for m in ('day-ahead', 'most recent', 'last value', 'rule', 'ours')}
        months = collections.defaultdict(list)
        for r in rows:
            for k, e in r['months'].items():
                months[k].append((e['ours'], e['day-ahead']))
        M = [np.mean(e, 0) for e in months.values()]
        print(f'| {name} | {len(rows)} | ' + ' | '.join(f'**{x:.2f}**' if m == 'ours' else f'{x:.2f}' for m, x in v.items()) + f' | {sum(a < b for a, b in M)} / {len(M)} |')


def cost():
    R = read('cost.jsonl')                                               # `operations` counts every multiplication together with its addition, so half of them are products
    update = R[0]
    print('| 一条序列、单线程 CPU | 参数 | 一次计算的乘法量 | 时间 | 是一次更新的多少倍（时间） |\n|---|---|---|---|---|')
    print(f'| **Ours 更新一次** | {update["parameters"]} | {update["multiplications"]:,} | {1e3 * update["seconds"]:.2f} ms | 1 |')
    for r in R[1:]:
        print(f'| {NAMES[r["what"]]}，历史 {r["context"]} | {r["parameters"] / 1e6:.0f}M | {r["operations"] / 2e9:.1f}G | {1e3 * r["seconds"]:.0f} ms | {r["seconds"] / update["seconds"]:.0f} |')


if __name__ == '__main__':
    for name in sys.argv[1:] or ('main', 'longer', 'tasks', 'models', 'gap', 'single', 'ways', 'unseen', 'absolute', 'equal', 'recent', 'asked', 'band', 'grid', 'cost'):
        print(f'\n## {name}\n')
        globals()[name]()
