"""Draws the figures of the report from ../results/*.jsonl.      python figures.py [example calls benchmark grid efficiency]"""
import collections
import os
import sys

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                          # noqa: E402
from matplotlib import font_manager as fm                                # noqa: E402
from matplotlib.patheffects import withStroke                            # noqa: E402

import tables                                                            # noqa: E402
from tables import HERE, MAIN, NAMES, ORDER, average, change, published, read        # noqa: E402

FONT = os.environ.get('CJK_FONT', '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc')
if os.path.exists(FONT):
    fm.fontManager.addfont(FONT)
    plt.rcParams['font.family'] = fm.FontProperties(fname=FONT).get_name()
plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 11, 'text.color': '#191919', 'axes.labelcolor': '#191919', 'xtick.color': '#666666', 'ytick.color': '#666666',
                     'axes.edgecolor': '#c9c9c9', 'figure.facecolor': 'white'})
BLUE, ORANGE, AQUA, YELLOW, VIOLET, GREY, INK = '#257de0', '#f47230', '#00b894', '#f2a600', '#7a5cff', '#8a8a8a', '#3a3a3a'
HALO = [withStroke(linewidth=3, foreground='white')]
AGES = np.array([1, 8, 24, 48, 72, 95])


def save(fig, name):
    os.makedirs(os.path.join(HERE, '../figs'), exist_ok=True)
    fig.savefig(os.path.join(HERE, '../figs', name), dpi=200)
    plt.close(fig)


def clean(ax, grid='y'):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid, color='#e6e6e6', lw=.8)
    ax.set_axisbelow(True)


def example():
    """one call, the surprises since then, the updated forecast"""
    r = read('example.jsonl')[0]
    k, past, old, y, new, again = r['age'], *(np.array(r[n]) for n in ('past', 'old', 'y', 'ours', 'again'))
    end, h = k + 96, np.arange(1, 193)
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(11.5, 3.9), width_ratios=(1.25, .62, 1.25))
    fig.subplots_adjust(left=.05, right=.99, top=.9, bottom=.13, wspace=.17)
    v = np.concatenate([past[-60:], y[:end], old[:, :end].ravel()])
    low, high = v.min(), v.max()
    low, high = low - .05 * (high - low), high + .42 * (high - low)
    for a in (ax, cx):
        clean(a)
        a.set_ylim(low, high)
        a.set_xlabel('离调用大模型的时间（读数）')
        a.axvline(0, ymax=.7, color='#c9c9c9', lw=1)
    ax.plot(range(-59, 1), past[-60:], color=INK, lw=2)
    ax.plot(h[:k], y[:k], color=INK, lw=2, label='实测')
    ax.fill_between(h[:end], old[0, :end], old[2, :end], color=GREY, alpha=.18, lw=0)
    ax.plot(h[:end], old[1, :end], color=GREY, lw=2, label='大模型的预测与 80% 区间（只调用这一次）')
    ax.set_title('① 时刻 0：调用一次大模型', loc='left', fontsize=11.5)
    ax.set_xlim(-60, end)
    clean(bx)
    u = (y[:k] - old[1, :k]) / np.array(r['sd'])[:k]
    bx.bar(h[:k], u, width=.72, color=AQUA)
    bx.axhline(0, color='#666666', lw=1)
    bx.set_title('② 惊讶 = 差 ÷ 扇形宽度', loc='left', fontsize=11.5)
    bx.set_xlabel(f'已到的 {k} 个读数')
    cx.plot(range(-59, 1), past[-60:], color='#c9c9c9', lw=1.5)
    cx.plot(h[:k], y[:k], color=INK, lw=2)
    cx.plot(h[k:end], y[k:end], color=INK, lw=1.4, ls=(0, (1, 1)), label='后来的实测')
    cx.plot(h[k:end], old[1, k:end], color=GREY, lw=2, label=f'旧预测（平均绝对误差 {r["errors"]["old"]:.3f}）')
    cx.fill_between(h[k:end], new[0], new[2], color=BLUE, alpha=.16, lw=0)
    cx.plot(h[k:end], again, color=ORANGE, lw=2, label=f'此刻重新调用大模型（{r["errors"]["again"]:.3f}）')
    cx.plot(h[k:end], new[1], color=BLUE, lw=2, label=f'Ours：不再调用，约 5 千次乘法（{r["errors"]["ours"]:.3f}）')
    cx.axvline(k, ymax=.7, color='#c9c9c9', lw=1)
    cx.set_xlim(-60, end)
    cx.set_title(f'③ 时刻 {k}：旧预测被更新', loc='left', fontsize=11.5)
    for a in (ax, cx):
        a.legend(frameon=False, fontsize=9.5, loc='upper left', labelspacing=.25, borderaxespad=.1, handlelength=1.6)
    save(fig, 'fig1_example.png')


def by_age(method, h, i, model=f'{MAIN}_2048'):
    """extra error in % after 1 .. 95 readings, mean over the data sets"""
    R = {(r['method'], r['data']): r[f'{h} by age'] for r in read('again.jsonl') if r['model'] == model}
    return np.mean([[100 * (R[method, d][j][i] / R['again', d][j][i] - 1) for j in range(len(AGES))] for d in ORDER if (method, d) in R], 0)


def schedule(e, every):
    """extra error if the model is called every `every` readings: mean over the ages 0 .. every - 1"""
    return np.interp(np.arange(every), np.r_[0, AGES], np.r_[0, e]).mean()


def calls():
    """extra error against the number of calls"""
    every = np.array([96, 48, 32, 24, 16, 12, 8, 6, 4, 3, 2, 1])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
    fig.subplots_adjust(left=.065, right=.985, top=.82, bottom=.14, wspace=.13)
    for ax, h in zip(axes, (12, 96)):
        clean(ax)
        for m, name, colour in (('old', '不更新', GREY), ('raft', 'RAFT（在每个数据集的旧预测上拟合）', AQUA), ('ours', 'Ours（不用目标数据）', BLUE)):
            e = by_age(m, h, 0)
            ax.plot(96 / every, [schedule(e, K) for K in every], color=colour, lw=2, marker='o', ms=6, mec='white', mew=1, label=name, zorder=3 + (m == 'ours'))
        mine, old = schedule(by_age('ours', h, 0), 96), by_age('old', h, 0)
        K = np.arange(1, 97)
        same = np.interp(mine, [schedule(old, k) for k in K], K)
        ax.plot([1, 96 / same], [mine, mine], color=BLUE, lw=1.2, ls=(0, (4, 3)), zorder=2)
        ax.text(96 / same * 1.12, mine, f'同样的误差要调用 {96 / same:.0f} 次', fontsize=10, va='bottom', path_effects=HALO)
        ax.set_xscale('log')
        ax.set_xticks([1, 2, 4, 8, 16, 32, 96])
        ax.set_xticklabels(['1', '2', '4', '8', '16', '32', '96'])
        ax.minorticks_off()
        top = 70 if h == 12 else 32
        ax.set_ylim(-.03 * top, top)
        if schedule(old, 96) > top:
            ax.text(3.9, .92 * top, f'只调用 1 次时 +{schedule(old, 96):.0f}%', fontsize=10, color='#666666')
        ax.set_xlabel('每 96 个读数调用大模型的次数')
        ax.set_title(f'接下来 {h} 步', loc='left', fontsize=11.5)
    axes[0].set_ylabel('MSE 比每个读数都重新调用高出（%）')
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc='upper right', bbox_to_anchor=(.99, 1.005), ncol=3, fontsize=10.5, columnspacing=1.6, handletextpad=.5)
    fig.suptitle('11 个数据集平均，Chronos-3 mini', x=.065, y=.975, ha='left', fontsize=12)
    save(fig, 'fig2_calls.png')


def grid():
    """the forecasts of the grid operator"""
    G = collections.defaultdict(list)
    for r in read('grid.jsonl'):
        G[r['kind']].append(r)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4))
    fig.subplots_adjust(left=.05, right=.99, top=.82, bottom=.14, wspace=.14)
    hours = np.arange(1, 49) / 4
    for ax, (kind, title, top) in zip(axes, (('wind', '风电，5 组', 7.), ('solar', '光伏，11 个省', 3.), ('load', '全国负荷', 5.))):
        clean(ax)
        for m, name, colour, style in (('last value', '最后一个实测值', YELLOW, '-'), ('day-ahead', '官方日前预测（Ours 的输入）', GREY, '-'), ('most recent', '官方最近一次预测', AQUA, '-'), ('ours', 'Ours', BLUE, '-')):
            ax.plot(hours, np.mean([r['errors'][m] for r in G[kind]], 0), color=colour, lw=2, ls=style, label=name, zorder=3 + (m == 'ours'))
        ax.set_ylim(0, top)
        ax.set_xlim(0, 12.1)
        ax.set_xticks([0, 3, 6, 9, 12])
        ax.set_xlabel('往后几小时')
        ax.set_title(title, loc='left', fontsize=11.5)
    axes[0].set_ylabel('平均绝对误差（%）')
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc='upper right', bbox_to_anchor=(.995, 1.005), ncol=4, fontsize=10.5, columnspacing=1.6, handletextpad=.5)
    fig.suptitle('比利时电网 2025–2026 年', x=.05, y=.975, ha='left', fontsize=12)
    save(fig, 'fig4_grid.png')


def signed(v):
    v = round(v)
    return f'+{v}' if v > 0 else f'-{-v}' if v else '0'


def benchmark(reference='vLinear (2026)'):
    """complete test parts against a model of 2026 that is trained for every data set and called at every reading"""
    E, other = tables.benchmark(), dict(zip(published.NAMES, published.PUBLISHED[reference]))
    sets = [d for d in ORDER if average(E['ours'], d)]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), sharey=True)
    fig.subplots_adjust(left=.085, right=.985, top=.85, bottom=.14, wspace=.06)
    kinds = (('old', '一次调用，不更新', GREY, 70), ('T-Mamba v2', 'T-Mamba v2：逐数据集训练，每个读数都计算', VIOLET, 70), ('ours', 'Ours：一次调用 + 更新，不用目标数据训练', BLUE, 90))
    for i, (ax, title) in enumerate(zip(axes, ('MSE', 'MAE'))):
        clean(ax, 'x')
        ax.axvline(0, color='#666666', lw=1.5, ls=(0, (4, 3)))
        for y, d in enumerate([*sets[::-1], None]):
            y += .4 * (d is None)
            v = [change([(average(E[k], s), other[s]) for s in ([d] if d else sets)])[i] for k, *_ in kinds]
            ax.plot([min(v), max(v)], [y, y], color='#c9c9c9', lw=2, zorder=2)
            for z, (x, (_, name, colour, size)) in enumerate(zip(v, kinds)):
                ax.scatter(x, y, s=size, color=colour, edgecolor='white', lw=1.5, zorder=3 + z, label=name if d is None else None)
            ax.text(v[-1], y + .3, signed(v[-1]), fontsize=9, ha='center', path_effects=HALO, zorder=7)
        ax.set_title(f'{title} 相对 {reference.split(" ")[0]} 的变化（%）', loc='left', fontsize=11.5)
        ax.set_yticks([*range(len(sets)), len(sets) + .4])
        ax.set_yticklabels([*sets[::-1], '平均'], color='#191919')
        ax.tick_params(axis='y', length=0)
        ax.set_ylim(-.6, len(sets) + 1.1)
    fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, loc='lower center', bbox_to_anchor=(.535, -.005), ncol=3, fontsize=10.5, columnspacing=2, handletextpad=.3)
    fig.suptitle(f'完整测试段，4 个预测长度平均：Chronos-3 mini 每 96 个读数只调用一次（参照：{reference.split(" ")[0]}，2026 年，论文数字）', x=.085, ha='left', fontsize=12)
    save(fig, 'fig3_benchmark.png')


def efficiency(context=2048):
    """error (same windows for all models) against computing time; area of the bubbles: weights in memory"""
    C = {r['what']: r for r in read('cost.jsonl') if r.get('context') in (None, context)}
    R = {(r['model'], r['method'], r['data']): r for r in read('same_windows.jsonl')}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
    fig.subplots_adjust(left=.065, right=.985, top=.83, bottom=.13, wspace=.15)
    update, start = C['update']['seconds'], C['update']['start']                        # every reading; once per call
    for ax, h in zip(axes, ('12', '96')):
        clean(ax, 'both')
        for name in NAMES:
            key = f'{name}_{context}'
            if name not in C or any((key, 'ours', d) not in R for d in ORDER):
                continue
            size, t = C[name]['parameters'] / 1e6 * 5, C[name]['seconds']
            again, mine = (np.mean([R[key, m, d][h][0] for d in ORDER]) for m in ('again', 'ours'))
            x = 1e3 * t, 1e3 * ((t + start) / 96 + update)
            ax.annotate('', (x[1], mine), (x[0], again), arrowprops=dict(arrowstyle='-', color='#c9c9c9', lw=1.2), zorder=1)
            ax.scatter(x[0], again, s=size, color=ORANGE, alpha=.55, edgecolor='white', lw=1, zorder=3)
            ax.scatter(x[1], mine, s=size, color=BLUE, alpha=.6, edgecolor='white', lw=1, zorder=4)
            r = (size / np.pi) ** .5
            right = name == 'tirex'                                                     # it would collide with its neighbours on the left
            ax.annotate(NAMES[name], (x[1], mine), (r + 2, 4) if right else (-r - 3, 0), textcoords='offset points', fontsize=9, ha='left' if right else 'right', va='bottom' if right else 'center',
                        path_effects=HALO, zorder=6)
        ax.set_xscale('log')
        ax.set_xlim(.03, 500)
        ax.set_xticks([.1, 1, 10, 100])
        ax.set_xticklabels(['0.1', '1', '10', '100'])
        ax.minorticks_off()
        ax.margins(y=.1)
        ax.set_xlabel('每条序列、每个读数的计算时间（毫秒，单线程 CPU，对数）')
        ax.set_title(f'接下来 {h} 步', loc='left', fontsize=11.5)
    axes[0].set_ylabel('MSE，11 个数据集平均')
    marks = [plt.Line2D([], [], ls='', marker='o', ms=10, color=c, alpha=.6, mec='white') for c in (ORANGE, BLUE)]
    fig.legend(marks, ['每个读数都调用大模型', 'Ours：每 96 个读数调用一次 + 更新'], frameon=False, loc='upper right', bbox_to_anchor=(.99, 1.005), ncol=2, fontsize=10.5, handletextpad=.2)
    fig.suptitle('气泡面积 = 大模型的参数量', x=.065, y=.975, ha='left', fontsize=12)
    save(fig, 'fig5_efficiency.png')


if __name__ == '__main__':
    for name in sys.argv[1:] or ['example', 'calls', 'benchmark', 'grid', 'efficiency']:
        globals()[name]()
