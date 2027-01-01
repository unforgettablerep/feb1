"""Draws the figures of the report from ../results/*.jsonl.      python figures.py [example rates codes lost against]"""
import collections
import os
import sys

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                          # noqa: E402
from matplotlib import font_manager as fm                                # noqa: E402
from matplotlib.patches import FancyBboxPatch                            # noqa: E402
from matplotlib.patheffects import withStroke                            # noqa: E402

from tables import CODES, HERE, MODELS, ORDER, average, change, deployment, errors, published, read     # noqa: E402

FONT = os.environ.get('CJK_FONT', '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc')
if os.path.exists(FONT):
    fm.fontManager.addfont(FONT)
    plt.rcParams['font.family'] = fm.FontProperties(fname=FONT).get_name()
plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 11, 'text.color': '#191919', 'axes.labelcolor': '#191919', 'xtick.color': '#666666', 'ytick.color': '#666666',
                     'axes.edgecolor': '#c9c9c9', 'figure.facecolor': 'white'})
BLUE, ORANGE, AQUA, YELLOW, GREY = '#257de0', '#f47230', '#00b894', '#f2a600', '#8a8a8a'
HALO = [withStroke(linewidth=3, foreground='white')]


def signed(v):
    return f'{v:+.1f}' if round(v, 1) else '0.0'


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
    """one typical window: readings and surrogate window, the packet bit by bit, both forecasts"""
    r = read('example.jsonl')[0]
    L, H, n = len(r['readings']), len(r['truth']), r['budget']
    fig = plt.figure(figsize=(11.5, 5.6))
    grid = fig.add_gridspec(2, 2, height_ratios=(3.1, 1), hspace=.5, wspace=.14, left=.055, right=.985, top=.93, bottom=.05)
    low = min(map(min, (r['readings'], r['truth'], r['packet'], r['whole']))) - .15
    high = max(map(max, (r['readings'], r['surrogate'], r['truth'], r['packet'], r['whole'])))
    high += .34 * (high - low)
    ax = fig.add_subplot(grid[0, 0])
    clean(ax)
    ax.plot(range(-L + 1, 1), r['readings'], color='#3a3a3a', lw=2, label=f'传感器里的 {L} 个读数（{2 * L} 字节，不上传）')
    ax.plot(range(-L + 1, 1), r['surrogate'], color=BLUE, lw=2, label=f'云端由 {n // 8} 字节还原的替代窗口')
    ax.set_title('① 窗口：还原得并不细，但预测器需要的都在', loc='left', fontsize=11.5)
    ax.set_xlabel('时间步')
    bx = fig.add_subplot(grid[0, 1])
    clean(bx)
    bx.plot(range(1, H + 1), r['truth'], color='#3a3a3a', lw=2, label='真实值')
    bx.plot(range(1, H + 1), r['whole'], color=ORANGE, lw=2, label=f'T-Mamba，完整窗口（MSE {np.mean((np.array(r["whole"]) - r["truth"]) ** 2):.3f}）')
    bx.plot(range(1, H + 1), r['packet'], color=BLUE, lw=2, label=f'同一个 T-Mamba，只收到 {n // 8} 字节（MSE {np.mean((np.array(r["packet"]) - r["truth"]) ** 2):.3f}）')
    bx.set_title('③ 预测', loc='left', fontsize=11.5)
    bx.set_xlabel('预测步长')
    for a in (ax, bx):
        a.set_ylim(low, high)
        a.legend(frameon=False, fontsize=9.5, loc='upper left', ncol=1, labelspacing=.25, borderaxespad=.1)
    cx = fig.add_subplot(grid[1, :])
    cx.axis('off')
    kind = lambda k: 1 if k == 0 else 2 if k < 40 else 3
    colours, left = {0: GREY, 1: AQUA, 2: BLUE, 3: YELLOW}, dict(enumerate(r['bits']))
    bits = [(0, r['width'] >> i & 1) for i in (2, 1, 0)]
    for k in r['order']:
        left[k] -= 1
        bits.append((kind(k), r['cells'][k] >> left[k] & 1))
    assert len(bits) == n and not any(left.values())
    for i, (c, bit) in enumerate(bits):
        x = i + .45 * (i // 8)
        cx.add_patch(FancyBboxPatch((x + .06, 0), .84, 1, boxstyle='round,pad=0,rounding_size=.14', color=colours[c], lw=0))
        cx.text(x + .48, .47, str(bit), ha='center', va='center', color='white' if c != 3 else '#191919', fontsize=9)
    wide = n + .45 * (n // 8 - 1)
    cx.set_xlim(-.3, wide + .1)
    cx.set_ylim(-1.5, 2.2)
    cx.text(0, 1.45, f'② 空中的那一包：{n} 比特，越靠前对预测越有用，从任何位置截断都能解码', fontsize=11.5, va='bottom')
    count = collections.Counter(c for c, _ in bits)
    x = 0
    for c, name in ((0, '包头：幅度档位'), (1, '窗口水平'), (2, '窗口形状'), (3, '窗口之前的慢变状态')):
        cx.add_patch(FancyBboxPatch((x + .06, -1.15), .84, .62, boxstyle='round,pad=0,rounding_size=.14', color=colours[c], lw=0))
        cx.text(x + 1.3, -.84, f'{name}（{count[c]} 比特）', va='center', fontsize=10)
        x += 21
    save(fig, 'fig1_example.png')


def rates():
    """error against the size of the packet"""
    rows = collections.defaultdict(dict)
    for r in deployment('cut'):
        rows[r['data']][r['budget']] = (r['packet']['test'], r['complete']['test'])
    sets = [d for d in ORDER if d in rows]
    budgets = sorted(next(iter(rows.values())))
    lines = -(-(len(sets) + 1) // 4)
    fig, axes = plt.subplots(lines, 4, figsize=(11.5, 1.1 + 2.1 * lines), sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=.065, right=.985, top=1 - .74 / (1.1 + 2.1 * lines), bottom=.63 / (1.1 + 2.1 * lines), hspace=.34, wspace=.1)
    for ax, d in zip(axes.flat, [None] + sets):
        clean(ax)
        ax.axhline(0, color='#666666', lw=1.5, ls=(0, (4, 3)))
        v = np.array([change([rows[s][b] for s in (sets if d is None else [d])]) for b in budgets])
        for i, (colour, name) in enumerate(((BLUE, 'MSE'), (ORANGE, 'MAE'))):
            ax.plot([b / 8 for b in budgets], v[:, i].clip(-16, 26), color=colour, lw=2, marker='o', ms=5.5, mec='white', mew=1, label=name, zorder=3)
        ax.axvline(11, color='#c9c9c9', lw=1, zorder=1)
        ax.set_title(f'{len(sets)} 个数据集平均' if d is None else d, loc='left', fontsize=11, fontweight='bold' if d is None else 'normal')
    for i, ax in enumerate(axes.flat):
        if i > len(sets):
            ax.axis('off')
        elif i + 4 > len(sets):
            ax.tick_params(labelbottom=True)
            ax.set_xlabel('每个传感器的字节数')
    ax = axes.flat[0]
    ax.set_xscale('log')
    ax.set_xticks([2, 4, 8, 11, 22])
    ax.set_xticklabels(['2', '4', '8', '11', '22'])
    ax.minorticks_off()
    ax.set_ylim(-16, 26)
    for ax in axes[:, 0]:
        ax.set_ylabel('误差变化（%）')
    axes.flat[0].legend(frameon=False, fontsize=10, loc='upper right')
    fig.suptitle('误差相对“完整窗口（192 字节）”的变化，越低越好；竖线是 11 字节', x=.065, ha='left', fontsize=12.5)
    save(fig, 'fig2_rates.png')


def codes(budgets=(32, 64, 88, 128)):
    """other codes with the same number of bits"""
    rows = collections.defaultdict(dict)
    for r in read('controls.jsonl'):
        rows[r['code'], r['budget']][r['data']] = (r['packet']['test'], r['complete']['test'])
    sets = [d for d in ORDER if all(d in rows[c, 88] for c in CODES)]
    names = dict(mean='分段平均', dct='余弦变换', pmc='分段常数（PMC）', pca='主成分', codebook='码本', learned='按重建误差训练', forecast='本文（只看窗口）', direct='传感器自己预测*')
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    fig.subplots_adjust(left=.14, right=.985, top=.85, bottom=.14, wspace=.06)
    at88 = {c: change([rows[c, 88][d] for d in sets]) for c in names}
    order = sorted(names, key=lambda c: at88[c][0])[::-1]
    for i, (ax, title) in enumerate(zip(axes, ('MSE', 'MAE'))):
        clean(ax, 'x')
        ax.axvline(0, color='#666666', lw=1.5, ls=(0, (4, 3)))
        for y, c in enumerate(order):
            for b, colour, size in ((32, ORANGE, 62), (88, BLUE, 82)):
                v = change([rows[c, b][d] for d in sets])[i]
                ax.scatter(min(v, 30), y, s=size, color=colour, edgecolor='white', lw=1.5, zorder=3, marker='o' if v <= 30 else '>')
                if b == 88 or v > 30:
                    ax.text(min(v, 30), y + .3, signed(v), fontsize=9.5, color='#191919', ha='center', va='center', path_effects=HALO, zorder=6)
        ax.set_title(f'{title} 相对完整窗口的变化（%）', loc='left', fontsize=11.5)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([names[c] for c in order], color='#191919')
        ax.tick_params(axis='y', length=0)
        ax.set_ylim(-.6, len(order) - .2)
        ax.set_xlim(right=min(33, ax.get_xlim()[1] + 1.5))
    for colour, name in ((BLUE, '11 字节'), (ORANGE, '4 字节')):
        axes[1].scatter([], [], s=70, color=colour, label=name)
    fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, loc='upper right', bbox_to_anchor=(.99, .975), ncol=2, fontsize=10, columnspacing=1.2, handletextpad=.3)
    fig.suptitle(f'同样多的比特，不同的编码（{len(sets)} 个数据集平均，越靠左越好）', x=.14, ha='left', fontsize=12.5)
    fig.text(.14, .012, '* 这一行还用到窗口之前的慢变状态，其余各行只看 96 步窗口', fontsize=9.5, color='#666666')
    save(fig, 'fig3_codes.png')


def lost():
    """reports that do not arrive"""
    rows = deployment('lost')
    losses = sorted({r['loss'] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    fig.subplots_adjust(left=.055, right=.845, top=.85, bottom=.13, wspace=.58)
    for i, (ax, title) in enumerate(zip(axes, ('MSE', 'MAE'))):
        clean(ax)
        ax.axhline(0, color='#666666', lw=1.5, ls=(0, (4, 3)))
        ends = []
        for key, colour, name in (('lines', YELLOW, '读数，线性插值'), ('hours', ORANGE, '读数，填往常的值'), ('mean', AQUA, '读数，条件均值修补'), ('packet', BLUE, '11 字节的包')):
            v = [change([(r[key]['test'], r['complete']['test']) for r in rows if r['loss'] == p])[i] for p in losses]
            ax.plot([100 * p for p in losses], v, color=colour, lw=2, marker='o', ms=7, mec='white', mew=1.2, zorder=3)
            ends.append((v[-1], name, colour))
        low, high = ax.get_ylim()
        at = -np.inf
        for v, name, colour in sorted(ends):                              # labels at the ends, kept apart
            at = max(v, at + .075 * (high - low))
            ax.text(100 * losses[-1] + 1.8, at, f'{name} {v:+.0f}%', fontsize=9.5, va='center')
        ax.set_xticks([100 * p for p in losses])
        ax.set_xlabel('每次上报丢失的概率（%）')
        ax.set_title(f'{title} 相对“一个不丢的完整窗口”的变化（%）', loc='left', fontsize=11.5)
    fig.suptitle(f'每 24 步上报一次，上报会丢（{len({r["data"] for r in rows})} 个数据集平均）', x=.06, ha='left', fontsize=12.5)
    save(fig, 'fig4_lost.png')


def against(reference='vLinear (2026)'):
    """packets and complete windows against a published model, every data set"""
    E, other = errors(), dict(zip(published.NAMES, published.PUBLISHED[reference]))
    sets = [d for d in ORDER if average(E, d, 88)]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), sharey=True)
    fig.subplots_adjust(left=.085, right=.985, top=.85, bottom=.14, wspace=.06)
    for i, (ax, title) in enumerate(zip(axes, ('MSE', 'MAE'))):
        clean(ax, 'x')
        ax.axvline(0, color='#666666', lw=1.5, ls=(0, (4, 3)))
        for y, d in enumerate([*sets[::-1], None]):
            y += .4 * (d is None)
            a, b = (change([(average(E, s, k), other[s]) for s in ([d] if d else sets)])[i] for k in ('complete', 88))
            ax.plot([a, b], [y, y], color='#c9c9c9', lw=2, zorder=2)
            ax.scatter(a, y, s=70, color=ORANGE, edgecolor='white', lw=1.5, zorder=3, label='完整窗口，192 字节' if d is None else None)
            ax.scatter(b, y, s=84, color=BLUE, edgecolor='white', lw=1.5, zorder=4, label='一包，11 字节' if d is None else None)
            ax.text(b, y + .3, signed(b), fontsize=9, ha='center', path_effects=HALO, zorder=6)
        ax.set_title(f'{title} 相对 {reference.split(" ")[0]} 的变化（%）', loc='left', fontsize=11.5)
        ax.set_yticks([*range(len(sets)), len(sets) + .4])
        ax.set_yticklabels([*sets[::-1], '平均'], color='#191919')
        ax.tick_params(axis='y', length=0)
        ax.set_ylim(-.6, len(sets) + 1.1)
    fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, loc='lower center', bbox_to_anchor=(.535, -.005), ncol=2, fontsize=10.5, columnspacing=2, handletextpad=.3)
    fig.suptitle(f'同一个冻结的 T-Mamba：收到完整窗口，或每个传感器只收到 11 字节（参照：{reference.split(" ")[0]}，2026 年，论文数字）', x=.085, ha='left', fontsize=12)
    save(fig, 'fig5_against.png')


if __name__ == '__main__':
    for name in sys.argv[1:] or ['example', 'rates', 'codes', 'lost', 'against']:
        globals()[name]()
