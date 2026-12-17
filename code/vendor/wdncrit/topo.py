"""Топологическая подача φ_T: доля требуемого спроса в узлах, достижимых из источников.

Достижимость считается по смешанному графу (направленные насосы, CV, PRV/PSV; остальные
связи — в обе стороны) без отказавших связей. При одном и том же активном графе и полном
множестве источников φ_H ≤ φ_T (гидравлика не может подать воду в недостижимый узел).
"""
from __future__ import annotations

from collections import deque

import numpy as np


def adjacency(net, removed=()):
    """Списки смежности (узел -> [(сосед, id связи)]) по активным связям без removed."""
    rem = set(int(k) for k in removed)
    adj = [[] for _ in range(net.n)]
    for k in range(net.m):
        if not net.active[k] or k in rem:
            continue
        a, b = int(net.u[k]), int(net.v[k])
        adj[a].append((b, k))
        if not net.directed[k]:
            adj[b].append((a, k))
    return adj


def fed_mask(net, removed=()):
    adj = adjacency(net, removed)
    seen = np.zeros(net.n, bool)
    dq = deque(np.where(net.source)[0].tolist())
    for s in dq:
        seen[s] = True
    while dq:
        x = dq.popleft()
        for y, _ in adj[x]:
            if not seen[y]:
                seen[y] = True
                dq.append(y)
    return seen


def phi_T(net, removed=()):
    fed = fed_mask(net, removed)
    d = np.where(net.demand > 0, net.demand, 0.0)
    return float(d[fed].sum() / d.sum())


def single_failure_phi_T(net, pipes=None):
    """φ_T(E \\ {e}) для каждой трубы e (прямой перебор, O(m·(n+m)))."""
    pipes = net.failable_pipes() if pipes is None else pipes
    return np.array([phi_T(net, [e]) for e in pipes])
