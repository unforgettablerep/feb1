"""Prints every table of the report from ../results/*.jsonl (Markdown).      python tables.py [linear networks high patchtst real tmamba incomplete cost]"""
import collections
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PATTERNS = ['block 0.25', 'block 0.5', 'point 0.5', 'late 6', 'late 24', 'async 48', 'outage 0.25']
HEAD = '每个通道缺 1/4 | 每个通道缺 1/2 | 随机缺一半的点 | 迟到 6 步 | 迟到 24 步 | 各通道迟到 0–48 步 | 1/4 的通道停传'


def read(name):
    path = os.path.join(HERE, '../results', name)
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


def pct(v):
    return f'{v:+.1f}%'.replace('-', '−')


def increase(rows, base):
    """rows: [(data set, errors)] -> {fill: {pattern: {data set: % increase of the MSE over complete windows, geometric mean over the seeds}}}"""
    g = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    for data, errors in rows:
        for pattern, v in errors.items():
            for name, e in v.items():
                g[name][pattern][data].append(math.log(e[0] / base(errors)))
    return {n: {p: {d: sum(v) / len(v) for d, v in q.items()} for p, q in k.items()} for n, k in g.items()}


def mean(v):
    return 100 * (math.exp(sum(v.values()) / len(v)) - 1)


def compare(g, names, reference):
    print(f'| 做法 | 完整输入 | {HEAD} |\n|' + '---|' * (len(PATTERNS) + 2))
    for key, label in names:
        if key in g:
            print(f'| {label} | ' + ' | '.join(pct(mean(g[key][p])) if p in g[key] else '—' for p in ('complete', *PATTERNS)) + ' |')      # — : complete windows are not touched, or the method does not apply
    for key, label in names:
        if key in g and key != reference:
            wins = [sum(g[reference][p][d] < g[key][p][d] for d in g[key][p]) for p in PATTERNS if p in g[key]]
            print(f'  {reference} better than {key}: ' + ' '.join(map(str, wins)) + f' of {len(g[key][next(p for p in PATTERNS if p in g[key])])}')
    print('  worst data set of ' + reference + ': ' + ', '.join('{} {} {}'.format(p, *(lambda d: (d, pct(100 * (math.exp(g[reference][p][d]) - 1))))(max(g[reference][p], key=g[reference][p].get))) for p in PATTERNS))


def linear():
    rows = read('linear_equivalence.jsonl')
    patterns = ['block 0.125', 'block 0.25', 'block 0.5', 'point 0.5', 'late 6', 'late 24', 'late 48']
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        for p in patterns:
            for k, e in r['mse'][p].items():
                g[k][p].append(math.log(e / r['complete']))
    print('| 补法 | 缺一块（1/8） | 缺一块（1/4） | 缺一块（1/2） | 随机缺一半的点 | 迟到 6 步 | 迟到 24 步 | 迟到 48 步 |\n|' + '---|' * 8)
    for k, label in (('zero', '填训练均值'), ('observed mean', '填观测值的均值'), ('interpolation', '线性插值'), ('seasonal copy', '复制相邻周期'), ('conditional mean', '**条件均值（闭式）**'), ('retrained', '为这种缺测重新训练')):
        print(f'| {label} | ' + ' | '.join(pct(100 * (math.exp(sum(g[k][p]) / len(g[k][p])) - 1)) for p in patterns) + ' |')
    gap = [(100 * (r['mse'][p]['conditional mean'] - r['mse'][p]['retrained']) / r['complete'], r['data'], p) for r in rows for p in patterns]
    print(f'  {len(rows)} data sets; conditional mean minus retraining: ' + ' to '.join('{:+.2f} points ({}, {})'.format(*v) for v in (min(gap), max(gap))))


def networks():
    names = [('frozen + mean', '填训练均值'), ('frozen + forward', '沿用最后一个值'), ('frozen + linear', '线性插值'), ('frozen + seasonal', '复制相邻周期'),
             ('masked', '带缺测训练（掩码 + 补零）'), ('cyclic', '带缺测训练（掩码 + 周期均值）'), ('older', '改从最后一个完整窗口预测'), ('repaired', '带缺测训练（输入先修补）'), ('augmented', '一半训练窗口带缺测并修补'),
             ('frozen + learned', '学习型插补（专门训练来补值的网络）'), ('frozen + repair, own', '修补，只用本通道'), ('frozen + repair', '**修补，网络不动**')]
    learned = {(r['data'], r['backbone'], r['seed']): r for r in read('learned_fill.jsonl')}           # networks.py --trained imputer
    for backbone in ('mlp', 'itr'):
        rows = [r for r in read('networks.jsonl') if r['backbone'] == backbone]
        if rows:
            print(f"\n{backbone}: {len({r['data'] for r in rows})} data sets, seeds {sorted({r['seed'] for r in rows})}, {len(rows)} runs")
            same = [learned.get((r['data'], r['backbone'], r['seed'])) for r in rows]
            if all(same):
                for r, e in zip(rows, same):
                    assert abs(r['mse_mae']['complete']['frozen'][0] / e['mse_mae']['complete']['frozen'][0] - 1) < 1e-3, 'not the same network'
                    for pattern in PATTERNS:
                        r['mse_mae'][pattern]['frozen + learned'] = e['mse_mae'][pattern]['frozen + learned']
                for k in ('repair', 'learned'):
                    ratio = [math.exp(sum(math.log(e['fill_mse'][p][k] / e['fill_mse'][p]['linear']) for e in same) / len(same)) for p in PATTERNS]
                    print(f'  MSE of the fills against linear interpolation, {k}: ' + ' '.join(pct(100 * (v - 1)) for v in ratio))
            compare(increase([(r['data'], r['mse_mae']) for r in rows], lambda e: e['complete']['frozen'][0]), names, 'frozen + repair')


def high():
    """the highest 20 % of the values of every variate are missing (networks.py --high)"""
    rows = [r for r in read('learned_fill.jsonl') if 'high' in r]
    if not rows:
        return
    names = [('frozen + mean', '填训练均值'), ('frozen + forward', '沿用最后一个值'), ('frozen + linear', '线性插值'), ('frozen + seasonal', '复制相邻周期'),
             ('masked', '带缺测训练（掩码 + 补零）'), ('cyclic', '带缺测训练（掩码 + 周期均值）'), ('frozen + learned', '学习型插补'),
             ('frozen + repair, own', '修补，只用本通道'), ('frozen + repair', '**修补，网络不动**')]
    print('| 做法 | MSE 的增加 | 修补比它好的数据集 | 补值的平均偏差（标准差为 1） |\n|---|---|---|---|')
    for key, label in names:
        ratio = [r['high']['mse'][key] / r['high']['complete'] for r in rows]
        wins = sum(r['high']['mse']['frozen + repair'] < r['high']['mse'][key] for r in rows)
        bias = [r['high']['bias'][key[9:]] for r in rows] if key.startswith('frozen') else []
        print(f'| {label} | {pct(100 * (math.exp(sum(map(math.log, ratio)) / len(ratio)) - 1))} | ' + ('—' if key == 'frozen + repair' else f'{wins}/{len(rows)}')
              + ' | ' + (f'{sum(bias) / len(bias):+.2f}'.replace('-', '−') if bias else '—') + ' |')
    print('\n| 数据集 | 缺测比例 | 线性插值 | 学习型插补 | 修补 |\n|---|---|---|---|---|')
    for r in rows:
        print(f"| {r['data']} | {100 * r['high']['missing']:.0f}% | " + ' | '.join(pct(100 * (r['high']['mse'][k] / r['high']['complete'] - 1)) for k in ('frozen + linear', 'frozen + learned', 'frozen + repair')) + ' |')


def tmamba():
    rows = read('tmamba.jsonl')
    names = [('mean', '填训练均值'), ('forward', '沿用最后一个值'), ('linear', '线性插值'), ('seasonal', '复制相邻周期'), ('older window', '改从最后一个完整窗口预测'),
             ('repair, own', '修补，只用本通道'), ('repair', '**修补，模型不动**')]
    if not rows:
        return
    print(f"{len({r['data'] for r in rows})} data sets")
    compare(increase([(r['data'], r['errors']) for r in rows], lambda e: e['complete']['complete'][0]), names, 'repair')
    print('\n每个数据集：线性插值 / 修补\n\n| 数据集 | 完整输入 | ' + HEAD + ' |\n|' + '---|' * (len(PATTERNS) + 2))
    for r in rows:
        base = r['errors']['complete']['complete']
        print(f"| {r['data']}‑{r['pred_len']} | {base[0]:.3f} / {base[1]:.3f} | "
              + ' | '.join(' / '.join(pct(100 * (r['errors'][p][k][0] / base[0] - 1)) for k in ('linear', 'repair')) for p in PATTERNS) + ' |')


def patchtst():
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in read('patchtst.jsonl'):
        for k, e in r['mse_mae'].items():
            g[(r['data'], r['rate'])][k].append(e)
    print('| 数据集，缺测率 | 完整输入 | 填训练均值 | 沿用最后一个值 | 线性插值 | 条件均值，本通道 | **条件均值，全部通道** |\n|' + '---|' * 7)
    for (data, rate), v in sorted(g.items()):
        base = sum(e[0] for e in v['complete']) / len(v['complete'])
        cells = [f'{base:.4f}']
        for k in ('training mean', 'forward fill', 'interpolation', 'cond. mean, own channel', 'cond. mean, all channels'):
            e = sum(e[0] for e in v[k]) / len(v[k])
            cells.append(f'{e:.4f}（{pct(100 * (e / base - 1))}）')
        print(f'| {data}，{100 * rate:.0f}% | ' + ' | '.join(cells) + f' |      ({len(v["complete"])} runs)')


def incomplete():
    g, names = collections.defaultdict(dict), ('complete', 'block 0.3', 'block 0.6', 'point 0.6')
    for r in read('incomplete_training.jsonl'):
        for k, v in r['mse'].items():
            g[r['data']][(k, r['rounds'])] = 100 * (v['complete'] / r['mse']['complete']['complete'] - 1)
    rounds = sorted({r for v in g.values() for _, r in v})
    done = {d: v for d, v in g.items() if len(v) == len(names) * len(rounds)}
    print(f'| 训练段的缺法 | 协方差只用同时观测到的值 | 迭代修补 {rounds[-1]} 轮 |\n|---|---|---|')
    for k, label in zip(names[1:], ('缺 30%，成块', '缺 60%，成块', '缺 60%，零散')):
        print(f'| {label} | ' + ' | '.join(pct(100 * (math.exp(sum(math.log(1 + v[(k, r)] / 100) for v in done.values()) / len(done)) - 1)) for r in (rounds[0], rounds[-1])) + ' |')
    print('\n| 数据集 | 缺 30%，成块 | 缺 60%，成块 | 缺 60%，零散 |\n|---|---|---|---|')
    for d, v in done.items():
        print(f'| {d} | ' + ' | '.join(f'{pct(v[(k, rounds[0])])} → {pct(v[(k, rounds[-1])])}' for k in names[1:]) + ' |')


def real():
    """real gaps: MSE against linear interpolation, on the series whose windows have gaps; geometric mean over horizons and seeds"""
    rows = read('real_gaps.jsonl')
    if not rows:
        return
    names = [('mean', '填训练均值'), ('forward', '沿用最后一个值'), ('seasonal', '复制相邻周期'), ('masked', '带缺测训练（掩码 + 补零）'), ('cyclic', '带缺测训练（掩码 + 周期均值）'),
             ('repair, own', '修补，只用本通道'), ('repair', '**修补，网络不动**')]
    groups = [('some missing', '有缺测'), ('10 % and more', '缺 10% 以上'), ('25 % and more', '缺 25% 以上'), ('last value missing', '最后一个值缺失'), ('last 6 missing', '最后 6 小时缺失'),
              ('last 24 missing', '最后 24 小时缺失')]
    print(f"{len(rows)} runs: " + ', '.join(sorted({f"{r['backbone']} H={r['H']}" for r in rows})) + f", seeds {sorted({r['seed'] for r in rows})}, {rows[0]['windows']} windows\n")
    print('| 做法 | ' + ' | '.join(label for _, label in groups) + ' |\n|' + '---|' * (len(groups) + 1))
    print('| 序列 × 窗口数 | ' + ' | '.join(str(rows[0]['groups'][g]['series']) for g, _ in groups) + ' |')

    def change(some, g, key):
        v = [math.log(r['groups'][g][key][0] / r['groups'][g]['linear'][0]) for r in some]
        return pct(100 * (math.exp(sum(v) / len(v)) - 1))

    for key, label in names:
        print(f'| {label} | ' + ' | '.join(change(rows, g, key) for g, _ in groups) + ' |')
    for key, _ in names[:-1] + [('linear', '')]:
        print(f'  repair better than {key}: ' + ' '.join(str(sum(r['groups'][g]['repair'][0] < r['groups'][g][key][0] for r in rows)) for g, _ in groups) + f' of {len(rows)} runs')
    for r in rows:
        b = r['blocks']
        print(f"  {r['backbone']} H={r['H']} seed {r['seed']}: last value missing, ten parts of the test period, repair / interpolation: "
              + ' '.join(f'{x / y:.2f}' if y else '-' for x, y in zip(b['repair'], b['linear'])))
    print('\n| 线性预测器 | 做法 | ' + ' | '.join(label for _, label in groups) + ' |\n|' + '---|' * (len(groups) + 2))
    for backbone, title in (('affine', '窗口原样输入'), ('centred', '先减去窗口均值')):
        some = [r for r in read('real_gaps_linear.jsonl') if r['backbone'] == backbone]
        for key, label in (('mean', '填训练均值'), ('seasonal', '复制相邻周期'), ('repair', '**修补**')):
            print(f'| {title} | {label} | ' + ' | '.join(change(some, g, key) for g, _ in groups) + ' |')
    mamba = read('real_gaps_tmamba.jsonl')
    if mamba:
        print('\n| T‑Mamba | ' + ' | '.join(label for _, label in groups) + ' |\n|' + '---|' * (len(groups) + 1))
        for key, label in names:
            if key in mamba[0]['groups']['complete']:
                print(f'| {label} | ' + ' | '.join(change(mamba, g, key) for g, _ in groups) + ' |')
    every = [('小型 MLP', 'mlp'), ('小型 iTransformer', 'itr'), ('线性，先减去窗口均值', 'centred'), ('线性，窗口原样输入', 'affine'), ('T‑Mamba 第二版', 'tmamba')]
    every = [(title, [r for r in rows + read('real_gaps_linear.jsonl') + mamba if r['backbone'] == k]) for title, k in every]
    every = [(title, some) for title, some in every if some]
    print('\n| 完整窗口的 MSE | ' + ' | '.join(title for title, _ in every) + ' |\n|' + '---|' * (len(every) + 1))
    for H in (24, 96):
        cells = [[r['groups']['complete']['linear'][0] for r in some if r['H'] == H] for _, some in every]
        print(f'| 预测 {H} 步 | ' + ' | '.join(f'{sum(v) / len(v):.3f}' if v else '—' for v in cells) + ' |')


def cost():
    for r in read('predicted_cost.jsonl'):
        print(f"  {r['data']:9s} correlation {r['correlation']:.3f}, largest measured increase {100 * max(o['measured'] for o in r['outages']):.0f}%")


if __name__ == '__main__':
    for name in sys.argv[1:] or ['linear', 'networks', 'high', 'patchtst', 'real', 'tmamba', 'incomplete', 'cost']:
        print(f'\n## {name}')
        globals()[name]()
