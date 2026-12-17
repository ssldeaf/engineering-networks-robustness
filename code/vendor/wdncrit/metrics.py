"""Меры согласия ранжирования показателя с гидравлической критичностью c.

Правила (после независимой проверки, замечания B5, B6):
- в мерах потери используется c⁺ = max(c, 0): улучшение подачи не «покрывает» потерю;
- recall@k считается, только если положительных c⁺ не меньше k; иначе — NaN (истинные первые k
  пополнялись бы нулями, и сравнение со случайным выбором теряет смысл);
- R-precision: k = числу положительных c⁺ (работает и при малом их числе);
- AP (средняя точность) для бинарной метки «критичная труба» c ≥ τ, τ задаётся заранее;
- совпадения значений показателя разрешаются случайно, берётся точное ожидание — и в мерах top-k,
  и в AP (раунд 2, C1/C3). Случайный порядок = показатель, у которого все значения совпадают,
  поэтому ожидание AP при случайном порядке считается той же функцией:
  E[AP] = H_N/N + (R−1)/(N(N−1))·(N − H_N); NaN показателя — одна группа ниже всех значений.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import digamma
from scipy.stats import kendalltau

ZERO = 1e-9          # численный ноль для c
CRIT = 1e-3          # заранее заданный порог «критичной» трубы: потеря ≥ 0,1 % полного спроса


def topk_prob(s, k):
    s = np.asarray(s, float)
    s = np.where(np.isnan(s), -np.inf, s)
    if k <= 0:
        return np.zeros_like(s)
    t = np.sort(s)[::-1][k - 1]
    above = s > t
    at = s == t
    p = above.astype(float)
    p[at] = (k - above.sum()) / at.sum()
    return p


def _harm(x):
    """H(x) = ψ(x+1) + γ, гармоническое число для целого x ≥ 0 (векторно)."""
    return digamma(np.asarray(x, float) + 1.0) + np.euler_gamma


def average_precision(score, label):
    """Ожидание AP при случайном разрешении совпадений значений показателя.

    Группа совпадающих значений: g элементов, p положительных, перед ней a элементов, t положительных.
    Положительный элемент на случайной позиции j группы имеет ожидаемую точность
    (t + 1 + (j−1)(p−1)/(g−1)) / (a + j); сумма по j выражается через гармонические числа.
    NaN считаются одним значением ниже всех остальных.
    """
    score = np.asarray(score, float); label = np.asarray(label, bool)
    P = int(label.sum()); n = len(score)
    if P == 0:
        return np.nan
    s = np.where(np.isnan(score), -np.inf, score)
    order = np.argsort(-s, kind='stable')
    s, y = s[order], label[order]
    new_grp = np.r_[True, s[1:] != s[:-1]]            # сравнение, а не diff: −inf == −inf
    start = np.flatnonzero(new_grp); end = np.r_[start[1:], n]
    g = (end - start).astype(float)
    cy = np.r_[0, np.cumsum(y)]
    p = (cy[end] - cy[start]).astype(float); t = cy[start].astype(float); a = start.astype(float)
    Hs = _harm(a + g) - _harm(a)                        # Σ_{j=1..g} 1/(a+j)
    s1 = (t + 1) * Hs
    s2 = g - (a + 1) * Hs                               # Σ_{j=1..g} (j−1)/(a+j)
    frac = np.divide(p - 1, g - 1, out=np.zeros_like(g), where=g > 1)
    contrib = p * (s1 + frac * s2) / g
    return float(contrib[p > 0].sum() / P)


def expected_ap_random(n, r):
    """E[AP] при равномерно случайной перестановке n элементов с r положительными."""
    if r == 0:
        return np.nan
    H = float(_harm(n))
    return H / n + (r - 1) / (n * (n - 1)) * (n - H) if n > 1 else 1.0


def _finite(score):
    score = np.asarray(score, float)
    fin = score[np.isfinite(score)]
    big = (np.nanmax(fin) if fin.size else 0) * 10 + 1
    return np.where(np.isposinf(score), big, np.where(np.isnan(score), -np.inf, score))


def agreement(score, c, fracs=(0.01, 0.05, 0.10), crit=CRIT):
    score = _finite(score)
    c = np.asarray(c, float)
    cp = np.where(c > ZERO, c, 0.0)
    m = len(c)
    n_pos = int((cp > 0).sum()); n_crit = int((c >= crit).sum())
    res = dict(n_pos=n_pos, n_crit=n_crit, n_neg=int((c < -ZERO).sum()))
    res['tau_b'] = float(kendalltau(score, c, variant='b').statistic)
    for f in fracs:
        k = max(1, math.ceil(f * m))
        tag = int(f * 100)
        ps, pc = topk_prob(score, k), topk_prob(cp, k)
        top_loss = float((pc * cp).sum())
        ok = n_pos >= k
        res[f'recall@{tag}'] = float((ps * pc).sum() / k) if ok else np.nan
        res[f'rand_recall@{tag}'] = k / m if ok else np.nan
        res[f'loss@{tag}'] = float((ps * cp).sum() / top_loss) if top_loss > 0 else np.nan
        res[f'rand_loss@{tag}'] = float(k / m * cp.sum() / top_loss) if top_loss > 0 else np.nan
    if n_pos > 0:
        ps, pc = topk_prob(score, n_pos), (cp > 0).astype(float)
        res['rprec'] = float((ps * pc).sum() / n_pos)
        res['rand_rprec'] = n_pos / m
    else:
        res['rprec'] = res['rand_rprec'] = np.nan
    res['ap_pos'] = average_precision(score, cp > 0)
    res['ap_crit'] = average_precision(score, c >= crit)
    res['rand_ap_pos'] = expected_ap_random(m, n_pos)
    res['rand_ap_crit'] = expected_ap_random(m, n_crit)
    return res
