"""Draws the figures of the report from ../results/*.jsonl."""
import collections
import json
import math
import os

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                          # noqa: E402
from matplotlib import font_manager as fm                                # noqa: E402

FONT = os.environ.get('CJK_FONT', '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc')
if os.path.exists(FONT):
    fm.fontManager.addfont(FONT)
    plt.rcParams['font.family'] = fm.FontProperties(fname=FONT).get_name()
plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 11, 'text.color': '#191919', 'axes.labelcolor': '#191919', 'xtick.color': '#666666', 'ytick.color': '#666666',
                     'axes.edgecolor': '#c9c9c9', 'figure.facecolor': 'white'})
BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'
HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Exchange', 'Weather', 'ECL', 'Traffic', 'Solar', 'PEMS03', 'PEMS04', 'PEMS07', 'PEMS08']
NAMES = {'block 0.25': '每个通道缺一整块（1/4）', 'block 0.5': '每个通道缺一整块（1/2）', 'point 0.5': '随机缺一半的点', 'late 6': '全部迟到 6 步', 'late 24': '全部迟到 24 步',
         'async 48': '各通道迟到 0–48 步不等', 'outage 0.25': '1/4 的通道整窗停传'}


def read(name):
    path = os.path.join(HERE, '../results', name)
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


def save(fig, name):
    fig.savefig(os.path.join(HERE, '../figs', name), dpi=200)
    plt.close(fig)


def clean(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def lanes(ax, values, series, title, most):
    """one row per outage, one lane per series; values {series: {pattern: %}}"""
    clean(ax)
    y = np.arange(len(NAMES))[::-1]
    ax.grid(axis='x', color='#e6e6e6', lw=.8)
    ax.set_axisbelow(True)
    ax.axvline(0, color='#666666', lw=1.5, ls=(0, (4, 3)), zorder=2)
    series = [s for s in series if s[0] in values]
    for b in y[:-1]:
        ax.axhline(b - .5, color='#f0f0f0', lw=.8, zorder=1)
    for (key, colour, label), dy in zip(series, np.linspace(.27, -.27, len(series))):
        rows = [(values[key][p], b + dy) for p, b in zip(NAMES, y) if p in values[key]]
        ax.scatter([v for v, _ in rows], [b for _, b in rows], s=64, color=colour, edgecolor='white', lw=1.5, zorder=3, label=label)
        if key == series[-1][0]:
            for v, b in rows:
                ax.text(max(v, 0) + most * .022, b, f'{v:+.1f}%', va='center', fontsize=9.5, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels(NAMES.values())
    ax.tick_params(axis='y', length=0, labelcolor='#191919')
    ax.set_xlim(-3, most)
    ax.set_ylim(-.6, len(NAMES) - .4)
    ax.set_xlabel('测试 MSE 相对完整输入的增加（%，越靠左越好）')
    ax.set_title(title, loc='left', fontsize=11.5)


def limit(panels, series):
    """end of the axis: no value is cut off, the same axis for all panels"""
    return 20 * math.ceil(max(v for values in panels for s in series for v in values.get(s[0], {}).values()) / 20 + .1)


def means(rows, base):
    """geometric mean over the data sets (seeds of one data set count as one) of error / error on complete windows"""
    g = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    for data, errors in rows:
        for pattern, v in errors.items():
            for name, e in v.items():
                g[name][pattern][data].append(math.log(e[0] / base(errors)))
    return {n: {p: 100 * (math.exp(np.mean([np.mean(v) for v in d.values()])) - 1) for p, d in q.items()} for n, q in g.items()}


# figure 1: networks ----------------------------------------------------------------------------------------------------------------------
rows = read('networks.jsonl')
series = [('frozen + linear', ORANGE, '线性插值'), ('cyclic', AQUA, '专门带缺测训练的网络'), ('older', YELLOW, '改从最后一个完整窗口预测'), ('frozen + repair', BLUE, '修补输入，网络不动（本文）')]
panels = [(b, title) for b, title in (('mlp', '小型 MLP'), ('itr', '小型 iTransformer')) if any(r['backbone'] == b for r in rows)]
fig, axes = plt.subplots(1, len(panels), figsize=(3.6 + 4.6 * len(panels), 5.6), sharey=True, squeeze=False)
values = [means([(r['data'], r['mse_mae']) for r in rows if r['backbone'] == b], lambda e: e['complete']['frozen'][0]) for b, _ in panels]
for ax, (backbone, title), v in zip(axes[0], panels, values):
    n = len({r['data'] for r in rows if r['backbone'] == backbone})
    lanes(ax, v, series, f'{title}（{n} 个数据集的几何平均）', limit(values, series))
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0, 1, .87))
fig.legend(handles, labels, frameon=False, ncol=4 if len(panels) > 1 else 2, loc='upper left', bbox_to_anchor=(.01, .95))
fig.suptitle('网络不重新训练，只修补输入：比插值好得多，也好于专门带缺测训练的网络', x=.018, y=.985, ha='left', fontsize=13)
save(fig, 'fig1_networks.png')

# figure 2: the cost of an outage, known in advance ----------------------------------------------------------------------------------------
rows = sorted(read('predicted_cost.jsonl'), key=lambda r: ORDER.index(r['data']))
fig, axes = plt.subplots(3, 5, figsize=(12, 7.6))
for ax, r in zip(axes.flat, rows):
    clean(ax)
    q = 100 * np.array([[o['predicted'], o['measured']] for o in r['outages']])
    top = max(q.max() * 1.08, 1)
    low = min(q.min() * 1.08, 0)
    ax.plot([low, top], [low, top], color='#666666', lw=1.5, ls=(0, (4, 3)), zorder=2)
    ax.scatter(q[:, 0], q[:, 1], s=34, color=BLUE, edgecolor='white', lw=.8, zorder=3, clip_on=False)
    ax.set_xlim(low, top)
    ax.set_ylim(low, top)
    ax.locator_params(nbins=4)
    ax.set_title(f"{r['data']}（相关系数 {r['correlation']:.2f}）", loc='left', fontsize=10.5)
for ax in axes.flat[len(rows):]:
    ax.axis('off')
fig.supxlabel('事先算出的误差增幅（%，只用训练段的二阶矩）', fontsize=11.5)
fig.supylabel('测试段实测的误差增幅（%）', fontsize=11.5)
fig.suptitle('停测的代价多半能事先估出来：每个点是一种停测方式，虚线是完全吻合', x=.018, y=.985, ha='left', fontsize=13)
fig.tight_layout(rect=(.005, 0, 1, .985))
save(fig, 'fig2_predicted_cost.png')

# figure 3: T-Mamba -----------------------------------------------------------------------------------------------------------------------
rows = read('tmamba.jsonl')
if rows:
    series = [('linear', ORANGE, '线性插值'), ('older window', YELLOW, '改从最后一个完整窗口预测'), ('repair', BLUE, '修补输入，模型不动（本文）')]
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    n = len({r['data'] for r in rows})
    values = means([(r['data'], r['errors']) for r in rows], lambda e: e['complete']['complete'][0])
    lanes(ax, values, series, '', limit([values], series))
    handles, labels = ax.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, .87))
    fig.legend(handles, labels, frameon=False, ncol=3, loc='upper left', bbox_to_anchor=(.01, .94))
    fig.suptitle(f'同一个训练好的 T-Mamba：{n} 个数据集的几何平均', x=.018, y=.985, ha='left', fontsize=13)
    save(fig, 'fig3_tmamba.png')
