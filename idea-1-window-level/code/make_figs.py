"""Draws the two figures of the report from ../results/*.csv."""
import csv, collections
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import os
FONT = os.environ.get('CJK_FONT', '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc')
if os.path.exists(FONT): fm.fontManager.addfont(FONT); plt.rcParams['font.family'] = fm.FontProperties(fname=FONT).get_name()
plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 11, 'text.color': '#191919', 'axes.labelcolor': '#191919', 'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.edgecolor': '#c9c9c9', 'figure.facecolor': 'white'})
BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'
R = '../results/'; rd = lambda f: list(csv.DictReader(open(R + f)))
clean = lambda ax: [ax.spines[s].set_visible(False) for s in ('top', 'right')]

# ---------- figure 1: random walks, the true level never reverts ----------
d = [r for r in rd('random_walk_null.csv') if r['channels'] == '40']; x = np.arange(len(d))
fig, ax = plt.subplots(figsize=(7.4, 4.3)); clean(ax); ax.grid(axis='y', color='#e6e6e6', lw=.8); ax.set_axisbelow(True)
for k, c, n in (('none: extra test error %', ORANGE, '不做归一化'), ('clip only %', YELLOW, '只截断'), ('none+DF %', AQUA, '只扣除偏差'), ('rule %', BLUE, '本文规则（截断 + 扣除偏差）')):
    v = [float(r[k]) for r in d]; ax.plot(x, v, color=c, lw=2, marker='o', ms=8, mec='white', mew=1.5, label=n, clip_on=False, zorder=3)
ax.axhline(0, color='#666666', lw=1.5, ls=(0, (4, 3)), zorder=2); ax.text(-.12, -5.6, 'RevIN = 0', color='#666666', fontsize=10, ha='left')
ax.text(x[-1] - .12, float(d[-1]['none: extra test error %']), f"+{float(d[-1]['none: extra test error %']):.0f}%", ha='right', va='center', fontsize=10.5)
ax.text(x[-1] - .02, float(d[-1]['clip only %']) + 4.5, f"+{float(d[-1]['clip only %']):.0f}%", ha='right', va='bottom', fontsize=10.5)
ax.set_xticks(x); ax.set_xticklabels([f"{100 * float(r['H/T']):g}%" for r in d]); ax.set_ylim(-10, 102); ax.set_xlabel('预测步长 / 训练长度（H/T）'); ax.set_ylabel('测试 MSE 相对 RevIN 的增加（%）')
ax.set_title('水平并不回归时，"学出来的回归"是有限样本偏差（40 通道随机游走，模拟）', loc='left', fontsize=12); ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(0, .98))
fig.tight_layout(); fig.savefig('../figs/fig1_random_walk.png', dpi=200); plt.close(fig)

# ---------- figure 2: 13 benchmarks, closed form and network ----------
order = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Exchange', 'Weather', 'ECL', 'Traffic', 'Solar', 'PEMS03', 'PEMS04', 'PEMS07', 'PEMS08']
lin = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rd('linear_test.csv'):
    for k in ('RevIN', 'none', 'none+DF', 'rule'): lin[r['data']][k].append(float(r[k + ' MSE']))
L = {n: {k: 100 * (np.mean(lin[n][k]) / np.mean(lin[n]['RevIN']) - 1) for k in ('none', 'none+DF', 'rule')} for n in order}
g = collections.defaultdict(dict)
for r in rd('network_test.csv'):
    if r['backbone'] == 'mlp' and r['cycle removed'] == 'no': g[(r['data'], r['horizon'], r['seed'])][r['variant']] = (float(r['MSE without the 5.38 h/T term']), float(r['MSE with the 5.38 h/T term']))
N = {n: collections.defaultdict(list) for n in order}
for (n, h, s), v in g.items():
    if all(k in v for k in ('RevIN', 'none', 'rule')):
        b = v['RevIN'][0]; N[n]['none'].append(np.log(v['none'][0] / b)); N[n]['none+DF'].append(np.log(v['none'][1] / b)); N[n]['rule'].append(np.log(v['rule'][1] / b))
N = {n: {k: 100 * (np.exp(np.mean(v)) - 1) for k, v in N[n].items()} for n in order}
fig, axs = plt.subplots(1, 2, figsize=(11, 6.4), sharey=True); y = np.arange(len(order))[::-1]; lo, hi = -52, 62
for ax, Q, t in ((axs[0], L, '线性模型（闭式解，全部通道，4 个步长平均）'), (axs[1], N, '小型 MLP（1 个种子，大面板取 16 个通道）')):
    clean(ax); ax.grid(axis='x', color='#e6e6e6', lw=.8); ax.set_axisbelow(True); ax.axvline(0, color='#666666', lw=1.5, ls=(0, (4, 3)), zorder=2)
    for b in y[:-1]: ax.axhline(b - .5, color='#f0f0f0', lw=.8, zorder=1)
    for k, c, n, dy in (('none', ORANGE, '不做归一化', .25), ('none+DF', AQUA, '不做归一化 + 扣除偏差', 0), ('rule', BLUE, '本文规则', -.25)):  # one lane per variant, so that equal values stay visible
        v = np.array([Q[m][k] for m in order]); ok = v <= hi - 3
        ax.scatter(v[ok], y[ok] + dy, s=52, color=c, edgecolor='white', lw=1, zorder=3, label=n)
        ax.scatter(np.full((~ok).sum(), hi - 2.), y[~ok] + dy, s=60, color=c, marker='>', zorder=3, clip_on=False)
        for a_, b in zip(v[~ok], y[~ok]): ax.text(hi - 5, b + dy * 1.0 + (.12 if k == 'none' else -.12), f'{a_:+.0f}%', ha='right', va='center', fontsize=9.5)
    ax.set_xlim(lo, hi); ax.set_yticks(y); ax.set_yticklabels(order); ax.tick_params(axis='y', length=0, labelcolor='#191919'); ax.set_xlabel('测试 MSE 相对 RevIN 的变化（%，越靠左越好）'); ax.set_title(t, loc='left', fontsize=11.5)
    ax.text(1, len(order) - .5, 'RevIN = 0', color='#666666', fontsize=9.5, va='bottom'); ax.set_ylim(-.6, len(order) + .05)
h, l = axs[0].get_legend_handles_labels(); fig.tight_layout(rect=(0, 0, 1, .9)); fig.legend(h, l, frameon=False, ncol=3, loc='upper left', bbox_to_anchor=(.06, .955))
fig.suptitle('同一套设置用在 13 个数据集：规则的最坏情况接近 RevIN，而直接去掉归一化会在 ETTh2、ETTm2、Exchange 上失控', x=.065, y=.985, ha='left', fontsize=12.5)
fig.savefig('../figs/fig2_benchmarks.png', dpi=200)
