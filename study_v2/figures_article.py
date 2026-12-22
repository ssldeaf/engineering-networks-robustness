"""Рисунки статьи в едином печатном стиле (чёрный, серый, один синий).

Запуск из корня репозитория: python study_v2/figures_article.py
Рис. task_scheme и feature_scheme считаются на небольших учебных графах прямо здесь.
Остальные три рисунка строятся по сохранённым CSV; расчёты не повторяются.
"""
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator

RESULTS = Path(__file__).resolve().parent / 'results'
INK, MID, PALE, FAINT, ACCENT = '#1a1a1a', '#8a8a8a', '#c4c4c4', '#e4e4e4', '#1f3f6e'
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif'], 'mathtext.fontset': 'stix',
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.fontsize': 8, 'legend.frameon': False, 'axes.linewidth': .6, 'axes.edgecolor': INK,
    'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'text.color': INK, 'axes.labelcolor': INK,
    'xtick.color': INK, 'ytick.color': INK, 'pdf.fonttype': 42, 'savefig.dpi': 200})
comma = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ',').replace('-', '\u2212'))


def save(fig, name):
    fig.savefig(RESULTS / f'{name}.pdf', metadata={'CreationDate': None})
    fig.savefig(RESULTS / f'{name}.png')
    plt.close(fig)


def lcc(n, edges):
    g = nx.Graph(); g.add_nodes_from(range(n)); g.add_edges_from(edges)
    return max(nx.connected_components(g), key=lambda c: (len(c), -min(c)))


def bare(ax):
    ax.set_aspect('equal'); ax.axis('off'); ax.margins(.06)


def draw_state(ax, pos, all_edges, left):
    big = lcc(len(pos), left); left = set(left)
    for u, v in all_edges:
        x, y = zip(pos[u], pos[v])
        if (u, v) not in left: ax.plot(x, y, color=PALE, lw=.6, ls=(0, (1, 2)), zorder=1)
        else: ax.plot(x, y, color=INK if u in big else MID, lw=1.1 if u in big else .8, zorder=2)
    for v, p in enumerate(pos):
        ax.plot(*p, 'o', ms=3.4, mfc=ACCENT if v in big else 'white', mec=ACCENT if v in big else MID, mew=.7, zorder=3)
    bare(ax)
    return len(big)


def task_scheme():
    rng = np.random.default_rng(4)
    w, h = 8, 6
    grid = nx.convert_node_labels_to_integers(nx.grid_2d_graph(w, h), ordering='sorted')
    pos = np.array([(i // h, i % h) for i in range(w * h)], float) + rng.uniform(-.16, .16, (w * h, 2))
    edges = [tuple(sorted(e)) for e in grid.edges()]
    for i in rng.permutation(len(edges)):                      # прореживание без потери связности
        if len(edges) <= 66: break
        e = tuple(sorted(list(grid.edges())[i % grid.number_of_edges()]))
        grid.remove_edge(*e)
        if nx.is_connected(grid): edges.remove(e)
        else: grid.add_edge(*e)
    n, M = len(pos), len(edges)
    order = [edges[i] for i in rng.permutation(M)]
    k, later = round(.2 * M), round(.42 * M)
    curve = lambda seq: np.array([len(lcc(n, seq[j:])) / n for j in range(M + 1)])
    main = curve(order)
    runs = []
    for _ in range(1000):
        rest = [order[k:][i] for i in rng.permutation(M - k)]
        runs.append([len(lcc(n, rest[j:])) / n for j in range(M - k + 1)])
    runs = np.array(runs); mean = runs.mean(0); y = runs[:, 1:].mean()

    fig, ax = plt.subplots(1, 4, figsize=(7.1, 1.95), layout='constrained', width_ratios=[1, 1, 1, 1.35])
    for a, start, title in zip(ax, (0, k, later), ('а) исходный граф $G_0$', 'б) наблюдаемый граф $G_k$', 'в) дальнейший распад')):
        size = draw_state(a, pos, edges, order[start:])
        a.set_title(title); a.text(.5, -.02, f'в крупнейшей части {size} из {n}', transform=a.transAxes, ha='center', va='top', fontsize=8)
    a = ax[3]; q = np.arange(M + 1) / M
    for r in runs[:15]: a.plot(q[k:], r, color=PALE, lw=.5)
    a.plot(q[:k + 1], main[:k + 1], color=INK, lw=1.5)
    a.plot(q[k:], mean, color=ACCENT, lw=1.5)
    a.plot([q[k], 1], [y, y], color=ACCENT, lw=1, ls=(0, (4, 2)))
    a.axvline(q[k], color=INK, lw=.6, ls=(0, (1, 2)))
    a.text(.985, y + .025, f'$Y_k$ = {y:.2f}'.replace('.', ','), ha='right', va='bottom', color=ACCENT)
    a.text(q[k] + .02, 1.06, 'прогноз', ha='left', va='bottom', fontsize=8); a.text(q[k] - .02, 1.06, 'известно', ha='right', va='bottom', fontsize=8)
    a.set(xlim=(0, 1), ylim=(0, 1.05), xlabel='доля удалённых рёбер', ylabel='доля вершин')
    a.set_title('г) прогнозируемая величина', pad=14); a.xaxis.set_major_formatter(comma); a.yaxis.set_major_formatter(comma)
    save(fig, 'task_scheme'); print('task: n', n, 'M', M, 'k', k, 'Y', round(y, 4))


def cover(g, dist, size, rng):
    """Лучшее из жадных покрытий, в котором каждая коробка связна (так её можно обвести)."""
    best = None
    for _ in range(4000):
        boxes = []
        for v in map(int, rng.permutation(g.number_of_nodes())):
            for b in boxes:
                if all(dist[v][u] < size for u in b): b.append(v); break
            else: boxes.append([v])
        ok = all(nx.is_connected(g.subgraph(b)) for b in boxes)
        key = (len(boxes), not ok)
        if best is None or key < best[0]: best = (key, boxes)
    assert not best[0][1]
    return best[1]


def feature_scheme():
    rng = np.random.default_rng(1)
    pos = np.array([(0, 1), (1, 1), (1, 2), (0, 2), (2, 1), (2, 2), (3, 2), (3, 1), (4, 1), (4, 2), (2, 0), (3, 0),
                    (4, 0), (1, 0), (5, 1), (5, 2), (0, 0), (5, 0)], float)
    edges = [(0, 1), (1, 2), (2, 3), (1, 4), (2, 5), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (6, 9), (4, 10), (10, 11),
             (11, 12), (8, 12), (13, 1), (8, 14), (9, 15), (0, 16), (12, 17), (3, 0)]
    g = nx.Graph(edges); dist = dict(nx.all_pairs_shortest_path_length(g))
    for size in (2, 4):
        for b in cover(g, dist, size, rng): assert all(dist[u][v] < size for u, v in combinations(b, 2))
    fig, ax = plt.subplots(1, 5, figsize=(7.1, 1.35), layout='constrained')
    for a, size, name in zip(ax, (2, 4), 'аб'):
        boxes = cover(g, dist, size, rng)
        for b in boxes:
            for u, v in g.subgraph(b).edges(): a.plot(*zip(pos[u], pos[v]), color=PALE, lw=9, solid_capstyle='round', zorder=1, clip_on=False)
            for v in b: a.plot(*pos[v], 'o', ms=9, color=PALE, mew=0, zorder=1, clip_on=False)
        for u, v in edges: a.plot(*zip(pos[u], pos[v]), color=INK, lw=.8, zorder=2)
        a.plot(*pos.T, 'o', ms=3, color=INK, zorder=3); bare(a)
        a.set_title(f'{name}) размер коробки {size}', pad=7); a.text(.5, -.09, f'коробок: {len(boxes)}', transform=a.transAxes, ha='center', va='top', fontsize=8)
        print('cover', size, len(boxes))
    root = 1
    for a, level, name in zip(ax[2:], (1, 3, max(dist[root].values())), 'вгд'):
        inside = {v for v in g if dist[root][v] <= level}; sub = g.subgraph(inside)
        for u, v in edges:
            on = u in inside and v in inside
            a.plot(*zip(pos[u], pos[v]), color=ACCENT if on else PALE, lw=1.2 if on else .6, zorder=2 if on else 1)
        for v in g: a.plot(*pos[v], 'o', ms=3.2, mfc=ACCENT if v in inside else 'white', mec=ACCENT if v in inside else PALE, mew=.7, zorder=3)
        a.plot(*pos[root], 'o', ms=7, mfc='none', mec=ACCENT, mew=.8, zorder=4); bare(a)
        cycles = sub.number_of_edges() - sub.number_of_nodes() + nx.number_connected_components(sub)
        a.set_title(f'{name}) расстояние до {level}', pad=7); a.text(.5, -.09, f'вершин: {len(inside)}, циклов: {cycles}', transform=a.transAxes, ha='center', va='top', fontsize=8)
        print('level', level, len(inside), cycles)
    save(fig, 'feature_scheme')


def confirmation_effects():
    c = pd.read_csv(RESULTS / 'confirmation_contrasts.csv')
    names = ['Фрактальные признаки\nповреждённого графа ($F_1,\\,F_2$)', 'История фрактальных\nпризнаков ($F_3,\\,F_4$)',
             'Персистентные признаки\nповреждённого графа ($T_1,\\,T_2$)', 'История персистентных\nпризнаков ($T_3,\\,T_4$)']
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.35), sharey=True, sharex=True, layout='constrained')
    for ax, algo, full in zip(axes, ('Ridge', 'HGB'), ('Линейная модель (Ridge)', 'Градиентный бустинг (HGB)')):
        z = c[c.model == algo].reset_index(drop=True)
        assert list(z.baseline + z.addition) == ['F1F2', 'F3F4', 'T1T2', 'T3T4']
        for i, r in z.iterrows():
            ax.hlines(i + .13, r.refit_max_low * 100, r.refit_max_high * 100, color=MID, lw=1)
            ax.hlines(i - .13, r.fixed_simultaneous_low * 100, r.fixed_simultaneous_high * 100, color=ACCENT, lw=2)
            ax.plot(r.delta * 100, i - .13, 'o', color=ACCENT, ms=4); ax.plot(r.delta * 100, i + .13, 'o', mfc='white', mec=MID, ms=3.6)
        ax.axvline(0, color=INK, lw=.7); ax.axvline(float(z.margin.iloc[0]) * 100, color=INK, lw=.7, ls=(0, (4, 3)))
        ax.set_title(full); ax.set_xlabel('уменьшение ошибки, процентные пункты'); ax.xaxis.set_major_formatter(comma)
        ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
    axes[0].set_yticks(range(4), names); axes[0].invert_yaxis()
    fig.legend(handles=[Line2D([], [], color=ACCENT, lw=2, marker='o', ms=4, label='модели не меняются'),
                        Line2D([], [], color=MID, lw=1, marker='o', mfc='white', ms=3.6, label='модели обучаются заново'),
                        Line2D([], [], color=INK, lw=.7, ls=(0, (4, 3)), label='практический порог')], loc='outside lower center', ncol=3)
    save(fig, 'confirmation_effects')


def analytic_bounds():
    # 24 строки, отобранные из confirmation_rows.csv: q=0.2, первая последовательность, графы 000-002
    z = pd.read_csv(RESULTS / 'analytic_bounds_rows.csv')
    assert len(z) == 24
    x = np.arange(24) + np.arange(24) // 3 * .9
    fig, ax = plt.subplots(figsize=(3.4, 2.1), layout='constrained')
    ax.vlines(x, z.lower, z.upper, color=PALE, lw=3, label='гарантированные границы')
    ax.plot(x, z.y, 'o', color=ACCENT, ms=2.8, label='эталонное значение')
    ax.set_xticks(x[1::3], z.family.values[1::3], rotation=35, ha='right', rotation_mode='anchor', fontsize=7)
    ax.tick_params(axis='x', length=0); ax.set(ylim=(0, 1), ylabel='$Y_k$'); ax.yaxis.set_major_formatter(comma)
    fig.legend(*ax.get_legend_handles_labels(), loc='outside upper center', ncol=2, handletextpad=.4)
    save(fig, 'analytic_bounds')


def cover_calibration():
    cal = pd.read_csv(RESULTS / 'working_cover_calibration.csv')
    fig, ax = plt.subplots(figsize=(3.4, 2.2), layout='constrained')
    for level in (1, np.log(3) / np.log(2), 2): ax.axhline(level, color=PALE, lw=.7, ls=(0, (4, 3)), zorder=0)
    for family, name, marker, col, face in [('flower', 'цветок', 'D', INK, 'white'), ('grid', 'решётка', 's', ACCENT, ACCENT),
                                            ('gasket', 'граф Серпинского', '^', INK, INK), ('path', 'путь', 'o', MID, MID)]:
        z = cal[(cal.family == family) & cal.color_db.notna()].groupby('n').color_db.agg(['mean', 'min', 'max'])
        ax.errorbar(z.index, z['mean'], yerr=[z['mean'] - z['min'], z['max'] - z['mean']], fmt=marker + '-', color=col, mfc=face, mec=col, ms=3.6, lw=.9, capsize=2)
        ax.annotate(name, (z.index[-1], z['mean'].iloc[-1]), xytext=(5, 2), textcoords='offset points', va='bottom' if family == 'flower' else 'center', color=col, fontsize=8)
    ax.set_xscale('log'); ax.set_xticks([128, 512, 2048, 4096], ['128', '512', '2048', '4096']); ax.xaxis.set_minor_locator(NullLocator())
    ax.set(xlabel='число вершин', ylabel='наклон покрытия', xlim=(100, 14000), ylim=(.8, 2.2)); ax.yaxis.set_major_formatter(comma)
    save(fig, 'cover_calibration')


if __name__ == '__main__':
    for f in (task_scheme, feature_scheme, confirmation_effects, analytic_bounds, cover_calibration): f()
