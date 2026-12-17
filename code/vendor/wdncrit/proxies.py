"""Показатели критичности труб по уровням стоимости (больше значение — критичнее труба).

Уровень 1a — только структура (неориентированный мультиграф активных связей):
    bridge        — труба-мост (1/0);
    ebc           — посредничество ребра по кратчайшим путям в числе рёбер (NetworkX, точно).
Уровень 1b — + источники и спрос:
    topo_loss     — 1 − φ_T(E∖{e}) / φ_T(E): доля спроса, отрезанного от всех источников;
    ebcq_hop      — нагрузка спросом на дерево кратчайших (по числу рёбер) путей от ближайшего источника.
Уровень 2 — + длины, диаметры, шероховатость:
    rho_inv       — 1 − min(ρ_e, 1), ρ_e = b_e / d_e, b_e — «самый широкий» обход по диаметру в G∖{e};
    reff_ratio    — эффективное сопротивление между концами трубы в G∖{e}, делённое на r_e
                    (линеаризованные проводимости g = 1/r, r — коэффициент Хазена–Вильямса);
    ebcq_r        — как ebcq_hop, но пути кратчайшие по r.
Уровень 3 — + один штатный гидравлический расчёт:
    flow_share    — |Q_e| / D_tot;
    flow_x_rho    — |Q_e| · (1 − min(ρ_e, 1)) / D_tot.
Насосы и клапаны не отказывают, но входят в граф; их «диаметр» в фильтрации считается
бесконечным, а проводимость — большой (они не узкое место обхода).
"""
from __future__ import annotations

from collections import deque

import networkx as nx
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import splu

from . import topo


def hw_r(net):
    """Коэффициент сопротивления r (СИ): h = r·Q^1.852 (Хазен–Вильямс). Для Дарси–Вейсбаха (v0.4.1) —
    r = 8 f L / (g π² D⁵) при коэффициенте трения развитой турбулентности; показатель степени в прокси не меняется."""
    if getattr(net, 'headloss', 'H-W') == 'D-W':
        from .hydraulics import DW_ROUGH_TO_M, G
        eps = net.roughness * DW_ROUGH_TO_M / net.diameter
        f = 0.25 / np.log10(np.maximum(eps, 1e-12) / 3.7) ** 2
        r = 8 * f * net.length / (G * np.pi ** 2 * net.diameter ** 5)
    else:
        r = 10.67 * net.length / (net.roughness ** 1.852 * net.diameter ** 4.871)
    pipes = net.link_type == 'pipe'
    rmin = np.nanmin(r[pipes]) if pipes.any() else 1.0
    r = np.where(pipes, r, rmin * 1e-3)
    return r


def _active(net, pipes_only=False):
    ok = net.active & (net.u != net.v)
    if pipes_only:
        ok &= net.link_type == 'pipe'
    return np.where(ok)[0]


# ---------- уровень 1a ----------
def bridges(net):
    """Мосты неориентированного мультиграфа активных связей (параллельные трубы — не мосты)."""
    act = _active(net)
    adj = [[] for _ in range(net.n)]
    for k in act:
        adj[net.u[k]].append((net.v[k], k)); adj[net.v[k]].append((net.u[k], k))
    disc = -np.ones(net.n, int); low = np.zeros(net.n, int); is_b = np.zeros(net.m, bool)
    t = 0
    for s in range(net.n):
        if disc[s] >= 0:
            continue
        disc[s] = low[s] = t; t += 1
        stack = [(s, -1, iter(adj[s]))]
        while stack:
            x, pe, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                stack.pop()
                if stack:
                    p = stack[-1][0]
                    low[p] = min(low[p], low[x])
                    if low[x] > disc[p]:
                        is_b[pe] = True
                continue
            y, k = nxt
            if k == pe:
                continue
            if disc[y] < 0:
                disc[y] = low[y] = t; t += 1
                stack.append((y, k, iter(adj[y])))
            else:
                low[x] = min(low[x], disc[y])
    return is_b


def edge_betweenness(net):
    """Точное посредничество рёбер (параллельные связи делят значение поровну)."""
    act = _active(net)
    G = nx.Graph()
    G.add_nodes_from(range(net.n))
    mult = {}
    for k in act:
        a, b = sorted((int(net.u[k]), int(net.v[k])))
        mult.setdefault((a, b), []).append(k)
    G.add_edges_from(mult.keys())
    eb = nx.edge_betweenness_centrality(G, normalized=True)
    out = np.zeros(net.m)
    for (a, b), ks in mult.items():
        val = eb.get((a, b), eb.get((b, a), 0.0))
        for k in ks:
            out[k] = val / len(ks)
    return out


# ---------- уровень 1b / 2: нагрузка спросом на дерево кратчайших путей ----------
def _directed_min_graph(net, w):
    """Ориентированная разреженная матрица с минимальным весом среди параллельных связей."""
    best = {}
    for k in _active(net):
        a, b = int(net.u[k]), int(net.v[k])
        pairs = [(a, b)] if net.directed[k] else [(a, b), (b, a)]
        for p in pairs:
            if p not in best or w[k] < w[best[p]]:
                best[p] = k
    rows = np.array([p[0] for p in best]); cols = np.array([p[1] for p in best])
    ks = np.array(list(best.values()))
    A = sp.csr_matrix((w[ks] + 1e-300, (rows, cols)), shape=(net.n, net.n))
    link_of = {p: k for p, k in best.items()}
    return A, link_of


def ebcq(net, w):
    """Каждый узел потребления посылает свой спрос по кратчайшему пути от ближайшего источника."""
    A, link_of = _directed_min_graph(net, w)
    src = np.where(net.source)[0]
    dist, pred, _ = dijkstra(A, directed=True, indices=src, min_only=True, return_predecessors=True)
    load = np.zeros(net.m)
    d = np.where(net.demand > 0, net.demand, 0.0)
    order = np.argsort(-dist)  # от дальних к ближним: накопление по дереву
    acc = d.copy()
    for x in order:
        p = pred[x]
        if p < 0 or not np.isfinite(dist[x]):
            continue
        k = link_of[(int(p), int(x))]
        load[k] += acc[x]
        acc[p] += acc[x]
    return load / d.sum()


def ebcq_hop_split(net):
    """Как ebcq с единичными весами, но спрос узла делится между всеми кратчайшими путями
    от ближайших источников пропорционально числу путей (схема Брандеса); параллельная
    связь — отдельный путь. Не зависит от порядка данных и правила выбора предшественника."""
    act = _active(net)
    out_adj = [[] for _ in range(net.n)]
    for k in act:
        a, b = int(net.u[k]), int(net.v[k])
        out_adj[a].append((b, k))
        if not net.directed[k]:
            out_adj[b].append((a, k))
    dist = np.full(net.n, -1); sigma = np.zeros(net.n)
    src = np.where(net.source)[0]
    dq = deque()
    for s_ in src:
        dist[s_] = 0; sigma[s_] = 1.0; dq.append(s_)
    order = []
    preds = [[] for _ in range(net.n)]      # (предшественник, связь)
    while dq:
        x = dq.popleft(); order.append(x)
        for y, k in out_adj[x]:
            if dist[y] < 0:
                dist[y] = dist[x] + 1; dq.append(y)
            if dist[y] == dist[x] + 1:
                sigma[y] += sigma[x]; preds[y].append((x, k))
    d = np.where(net.demand > 0, net.demand, 0.0)
    acc = d.copy(); load = np.zeros(net.m)
    for x in reversed(order):
        if not preds[x]:
            continue
        # каждая связь (p, k) несёт σ_p кратчайших путей; σ_x = Σ σ_p по всем входящим связям,
        # включая параллельные (раунд 2, C2: прежде знаменатель считал предшественника один раз)
        tot = sum(sigma[p_] for p_, _ in preds[x])
        for p_, k in preds[x]:
            share = acc[x] * sigma[p_] / tot
            load[k] += share
            acc[p_] += share
    return load / d.sum()


# ---------- уровень 2: самый широкий обход ----------
def widest_bypass(net, pipes_only=False):
    """b_e: наибольший минимальный диаметр пути между концами связи в G∖{e} (0 — обхода нет).

    Максимальное остовное лес T по диаметру. Для e ∉ T обход — путь в T. Для e ∈ T
    T∖{e} + лучшее заменяющее ребро f* — максимальный остов G∖{e}; путь u…a, f*, b…v.
    """
    act = _active(net, pipes_only)
    w = np.where(net.link_type == 'pipe', net.diameter, np.inf)
    w = np.where(np.isnan(w), np.inf, w)
    order = act[np.argsort(-w[act], kind='stable')]
    par = np.arange(net.n)

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    in_T = np.zeros(net.m, bool)
    for k in order:
        a, b = find(net.u[k]), find(net.v[k])
        if a != b:
            par[a] = b; in_T[k] = True
    # корневание дерева
    tadj = [[] for _ in range(net.n)]
    for k in np.where(in_T)[0]:
        tadj[net.u[k]].append((net.v[k], k)); tadj[net.v[k]].append((net.u[k], k))
    parent = -np.ones(net.n, int); pedge = -np.ones(net.n, int); depth = np.zeros(net.n, int); root = -np.ones(net.n, int)
    for s in range(net.n):
        if root[s] >= 0:
            continue
        root[s] = s; dq = deque([s])
        while dq:
            x = dq.popleft()
            for y, k in tadj[x]:
                if root[y] < 0:
                    root[y] = s; parent[y] = x; pedge[y] = k; depth[y] = depth[x] + 1; dq.append(y)

    def path_edges(a, b):
        ea, eb_ = [], []
        while depth[a] > depth[b]:
            ea.append(pedge[a]); a = parent[a]
        while depth[b] > depth[a]:
            eb_.append(pedge[b]); b = parent[b]
        while a != b:
            ea.append(pedge[a]); a = parent[a]
            eb_.append(pedge[b]); b = parent[b]
        return ea + eb_

    b_e = np.zeros(net.m)
    # заменяющие рёбра: нетревесные рёбра по убыванию веса покрывают ещё не покрытые рёбра цикла
    repl = -np.ones(net.m, int)
    nontree = [k for k in order if not in_T[k] and net.u[k] != net.v[k]]
    jump = np.arange(net.n)  # сжатие путей по уже покрытым рёбрам (к предку)

    def up(x):
        while jump[x] != x:
            jump[x] = jump[jump[x]]; x = jump[x]
        return x
    for f in nontree:
        a, b = up(net.u[f]), up(net.v[f])
        while a != b:
            if depth[a] < depth[b]:
                a, b = b, a
            repl[pedge[a]] = f
            jump[a] = parent[a]
            a = up(a)
        # для e = f ∉ T: обход — путь в T
        es = path_edges(net.u[f], net.v[f])
        b_e[f] = min(w[e] for e in es) if es else np.inf
    for k in np.where(in_T)[0]:
        f = repl[k]
        if f < 0:
            b_e[k] = 0.0
            continue
        # концы f по сторонам разреза T∖{k}
        child = net.u[k] if parent[net.u[k]] == net.v[k] and pedge[net.u[k]] == k else net.v[k]

        def in_sub(x):  # x в поддереве child?
            while depth[x] > depth[child]:
                x = parent[x]
            return x == child
        fu, fv = net.u[f], net.v[f]
        u_side, v_side = net.u[k], net.v[k]
        if in_sub(fu) != in_sub(u_side):
            fu, fv = fv, fu
        es = path_edges(u_side, fu) + path_edges(fv, v_side)
        b_e[k] = min([w[f]] + [w[e] for e in es])
    return b_e


def rho(net, pipes_only=False):
    b = widest_bypass(net, pipes_only)
    d = np.where(net.link_type == 'pipe', net.diameter, np.nan)
    return b / d


# ---------- уровень 2: эффективное сопротивление обхода ----------
def reff_bypass_ratio(net, r, pipes_only=False):
    """R_eff между концами трубы в G∖{e}, делённое на r_e (∞ для моста)."""
    act = _active(net, pipes_only)
    g = 1.0 / r
    gpipe = g[net.link_type == 'pipe']
    g = np.where(net.link_type == 'pipe', g, np.nanmax(gpipe) * 10)
    rows = np.r_[net.u[act], net.v[act], net.u[act], net.v[act]]
    cols = np.r_[net.v[act], net.u[act], net.u[act], net.v[act]]
    vals = np.r_[-g[act], -g[act], g[act], g[act]]
    L = sp.csr_matrix((vals, (rows, cols)), shape=(net.n, net.n))
    ncomp, lab = connected_components(L != 0, directed=False)
    out = np.full(net.m, np.nan)
    for c in range(ncomp):
        nodes = np.where(lab == c)[0]
        ks = [k for k in act if lab[net.u[k]] == c and net.link_type[k] == 'pipe']
        if len(nodes) < 2 or not ks:
            continue
        pos = -np.ones(net.n, int); pos[nodes] = np.arange(len(nodes))
        Lc = L[nodes][:, nodes].tocsc()
        ground = len(nodes) - 1
        keep = np.arange(len(nodes) - 1)
        lu = splu(Lc[keep][:, keep].tocsc())
        for k in ks:
            a, b = pos[net.u[k]], pos[net.v[k]]
            rhs = np.zeros(len(nodes) - 1)
            if a != ground:
                rhs[a] += 1
            if b != ground:
                rhs[b] -= 1
            x = lu.solve(rhs)
            va = x[a] if a != ground else 0.0
            vb = x[b] if b != ground else 0.0
            R = va - vb
            inv = 1.0 / R - g[k]
            out[k] = np.inf if inv <= 1e-9 / R else (1.0 / inv) / r[k]
    return out


def all_proxies(net, phiT_minus, base_Q=None):
    """Таблица показателей для отказываемых труб; phiT_minus — φ_T(E∖{e}) в том же порядке."""
    pipes = net.failable_pipes()
    r = hw_r(net)
    rh = rho(net)
    out = dict(
        bridge=bridges(net)[pipes].astype(float),
        ebc=edge_betweenness(net)[pipes],
        topo_loss=1.0 - np.asarray(phiT_minus) / topo.phi_T(net),
        ebcq_hop=ebcq(net, np.ones(net.m))[pipes],
        ebcq_hop_split=ebcq_hop_split(net)[pipes],
        rho=rh[pipes],
        rho_inv=1.0 - np.minimum(rh[pipes], 1.0),
        # площадь изменения профиля колец β1(w) при удалении трубы: Δβ1(w) = −1 при w ≤ min(d_e, b_e)
        # (не-мост), иначе 0; показатель критичности — минус эта площадь (меньше резерва — критичнее)
        tda_db1_area=-np.minimum(net.diameter[pipes], widest_bypass(net)[pipes]),
        rho_inv_pipes=1.0 - np.minimum(rho(net, pipes_only=True)[pipes], 1.0),
        reff_ratio=reff_bypass_ratio(net, r)[pipes],
        reff_ratio_pipes=reff_bypass_ratio(net, r, pipes_only=True)[pipes],
        ebcq_r=ebcq(net, r)[pipes],
    )
    if base_Q is not None:
        fs = np.abs(base_Q[pipes]) / net.D_tot
        out['flow_share'] = fs
        out['flow_x_rho'] = fs * out['rho_inv']
    return out


TIERS = {
    'bridge': '1a', 'ebc': '1a', 'topo_loss': '1b', 'ebcq_hop': '1b', 'ebcq_hop_split': '1b',
    'rho_inv': '2', 'tda_db1_area': '2', 'rho_inv_pipes': '2', 'reff_ratio': '2', 'reff_ratio_pipes': '2',
    'ebcq_r': '2', 'flow_share': '3', 'flow_x_rho': '3',
}
