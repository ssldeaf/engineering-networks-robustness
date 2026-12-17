"""Фильтрация сети по диаметру труб (толстые раньше тонких).

Граф — одномерный комплекс: β0(w) − β1(w) = n − m(≥w). Циклы рождаются при добавлении ребра,
замыкающего путь, и не умирают (двумерных клеток нет). Профиль резерва b1(w) — число
независимых колец в подграфе труб диаметром не меньше w. Насосы и клапаны входят с w = ∞.
"""
from __future__ import annotations

import numpy as np


def b1_profile(net):
    act = np.where(net.active & (net.u != net.v))[0]
    w = np.where(net.link_type == 'pipe', net.diameter, np.inf)
    w = np.where(np.isnan(w), np.inf, w)
    order = act[np.argsort(-w[act], kind='stable')]
    par = np.arange(net.n)

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    beta0 = net.n
    births = []           # диаметры, при которых рождаются кольца (H1)
    merges = []           # диаметры слияния компонент (H0, дерево слияний)
    for k in order:
        a, b = find(net.u[k]), find(net.v[k])
        if a == b:
            births.append(w[k])
        else:
            par[a] = b; beta0 -= 1; merges.append(w[k])
    births = np.array(births); merges = np.array(merges)
    levels = np.unique(w[act][np.isfinite(w[act])])[::-1]
    b1 = np.array([(births >= lv).sum() for lv in levels])
    return dict(levels=levels, b1=b1, births=births, merges=merges,
                b1_total=int(len(births)), beta0_final=int(beta0))
