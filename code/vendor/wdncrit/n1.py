"""Расчёт N−1: для каждой активной трубы — закрыть, решить PDD, проверить, записать.

Выход (в out_dir):
  <net>_base.json    — подпись конфигурации, сводка разбора, настройки решателя, проверка исходного решения;
  <net>_n1.csv       — по трубе: φ_T(E∖{e}), подача S, статус допустимости, невязки, диагностика;
  <net>_proxies.csv  — показатели всех уровней для тех же труб.
Готовые файлы переиспользуются, только если их подпись конфигурации совпадает с текущей
(хеш модели, p_min, p_треб, показатель, точности, допуски, версия кода); иначе — ошибка,
чтобы результаты разных постановок не смешивались молча.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np
import pandas as pd

from . import __version__
from . import hydraulics as Hy
from . import model as M
from . import proxies as P
from . import topo as T
from . import tda

ACCURACIES = (1e-6, 1e-5, 1e-4)
TRIALS = 500
# Раунд 3, D1: решение EPANET для части сценариев не единственно (статусы клапанов и насосов на
# границе переключения). Какая ветвь получится, решают различия на уровне округления: в другой сборке
# EPANET или при возмущении шероховатостей на 1e-14 (относит.) базовый режим ky10 при 40 м переходит
# в другое состояние PRV. Поэтому весь расчёт N−1 повторяется для ENSEMBLE_SEEDS копий модели
# с возмущением шероховатости труб на ENSEMBLE_EPS (относит., равномерно), и для каждого сценария
# сохраняется разброс c_e. Сценарий «неустойчив», если он допустим во всех копиях, а c_e
# различаются больше AMB_TOL, или если допустимость в копиях различается.
ENSEMBLE_SEEDS = (1, 2)
ENSEMBLE_EPS = 1e-12
AMB_TOL = 1e-4
PEXP = 0.5


def engine_info():
    """Всё о гидравлическом движке, что может изменить результат (раунд 2, B8)."""
    import networkx, scipy, wntr
    return dict(wntr=wntr.__version__, epanet=Hy.epanet_version(), trials=TRIALS, init_flag=Hy.INIT_FLAG, units='LPS', duration=0,
                demand_model='PDA', numpy=np.__version__, scipy=scipy.__version__, networkx=networkx.__version__)


def config_signature(net, pmin, preq):
    """Подпись всего, от чего зависят результаты: модель, PDD, точности, допуски, движок, код."""
    env = Hy.environment()
    cfg = dict(model_sha256=net.sha256, pmin=pmin, preq=preq, pexp=PEXP, accuracies=list(ACCURACIES),
               tol=Hy.TOL, engine=engine_info(), ensemble=dict(seeds=list(ENSEMBLE_SEEDS), eps=ENSEMBLE_EPS, amb_tol=AMB_TOL),
               environment={k: env[k] for k in ('python', 'system', 'machine', 'epanet_lib_sha256', 'code_sha256')},
               code_version=__version__)
    blob = json.dumps(cfg, sort_keys=True).encode()
    return cfg, hashlib.sha256(blob).hexdigest()[:16]


def _choose_solver(net, preq=20.0, pmin=0.0):
    """Самая строгая точность EPANET, при которой исходное решение проходит проверки.

    Точность EPANET — критерий сходимости итераций, а не гарантия погрешности подачи;
    погрешность контролируется независимыми проверками (hydraulics.check).
    """
    fed = T.fed_mask(net)
    last = None
    for acc in ACCURACIES:
        sol = Hy.PDDSolver(net, accuracy=acc, preq=preq, pmin=pmin, pexp=PEXP, trials=TRIALS)
        c = Hy.check(net, sol.run(), fed, pmin=pmin, preq=preq, pexp=PEXP)
        if c['valid']:
            return sol, c, acc
        sol.close(); last = c
    raise RuntimeError(f'{net.name}: исходное решение не прошло проверки ни при одной точности: {last}')


def run_network(inp_path, out_dir, name=None, log=print, preq=20.0, pmin=0.0):
    os.makedirs(out_dir, exist_ok=True)
    net = M.load_net(inp_path, name)
    cfg, sig = config_signature(net, pmin, preq)
    f_base, f_n1, f_px = (os.path.join(out_dir, f'{net.name}_{s}') for s in ('base.json', 'n1.csv', 'proxies.csv'))
    if os.path.exists(f_base) and os.path.exists(f_n1) and os.path.exists(f_px):
        old = json.load(open(f_base)).get('config_signature')
        if old == sig:
            log(f'{net.name}: уже посчитано с той же конфигурацией ({sig})'); return
        raise RuntimeError(f'{net.name}: в {out_dir} лежат результаты другой конфигурации '
                           f'({old} ≠ {sig}); укажите другую папку или удалите старые файлы')
    t0 = time.time()
    sol, base, acc = _choose_solver(net, preq=preq, pmin=pmin)
    base_res = sol.run()
    act0 = net.active.copy()
    solver_closed = [net.link_ids[k] for k in np.where(act0 & (base_res['status'] < 0.5))[0]]   # C5
    S0 = base['S']
    s0 = base['s_node']                      # базовая подача по узлам (B4)
    fed0 = T.fed_mask(net)
    pipes = net.failable_pipes()
    d = np.where(net.demand > 0, net.demand, 0.0)
    rows = []
    for e in pipes:
        fed = T.fed_mask(net, [e])
        phiT = float(d[fed].sum() / d.sum())
        cut_base = float(s0[fed0 & ~fed].sum() / net.D_tot)   # базовая подача отрезаемых узлов
        c = Hy.check(net, sol.run([e]), fed, pmin=pmin, preq=preq, pexp=PEXP)
        S = c.get('S', np.nan)
        rows.append(dict(
            link=net.link_ids[e], idx=int(e), phiT_minus=phiT, cut_base=cut_base,
            valid=bool(c['valid']), reason=c['reason'], warning=c.get('warning'), S=S,
            cont_ratio=c.get('cont_ratio'), energy_ratio=c.get('energy_ratio'), pdd_ratio=c.get('pdd_ratio'),
            cut_flow=c.get('cut_flow'), cut_ratio=c.get('cut_ratio'),
            energy_max_m=c.get('energy_max_m'), pdd_max=c.get('pdd_max'), unfed_supply=c.get('unfed_supply'),
            over_delivery=c.get('over_delivery'), sink_inflow=c.get('sink_inflow'),
            bound_violation=bool(np.isfinite(S) and S / net.D_tot > phiT + 1e-6),
        ))
    sol.close()
    n1 = pd.DataFrame(rows)
    n1 = n1[['link', 'idx'] + [c for c in n1.columns if c not in ('link', 'idx')]]
    phiH0 = S0 / net.D_tot
    n1['cD'] = (S0 - n1['S']) / net.D_tot            # потеря подачи, доля полного спроса
    n1['cS'] = (S0 - n1['S']) / S0                   # потеря подачи, доля исходной подачи
    # границы для недопустимых сценариев: 0 ≤ S₋ₑ ≤ D·φ_T(E∖{e})  ⇒  φ_H0 − φ_T₋ₑ ≤ c ≤ φ_H0
    # нижняя граница может быть отрицательной (подача могла вырасти) — без обрезки нулём (B3)
    # D1: ансамбль копий с возмущением шероховатости на уровне округления
    ens_meta = []
    cols_c, cols_v = [], []
    for seed in ENSEMBLE_SEEDS:
        sp = Hy.PDDSolver(net, accuracy=acc, preq=preq, pmin=pmin, pexp=PEXP, trials=TRIALS)
        sp.perturb_roughness(ENSEMBLE_EPS, seed)
        rb = sp.run(); cb = Hy.check(net, rb, fed0, pmin=pmin, preq=preq, pexp=PEXP)
        S0p = cb.get('S', np.nan); okb = bool(cb['valid']) and rb['warning'] not in (1, 2)
        cp, vp = [], []
        for e in pipes:
            if net.link_type[e] == 'pipe' and net.directed[e]:       # отдельный .inp без возмущения
                cp.append(np.nan); vp.append(np.nan); continue
            rr = sp.run([e]); ch = Hy.check(net, rr, T.fed_mask(net, [e]), pmin=pmin, preq=preq, pexp=PEXP)
            cp.append((S0p - ch.get('S', np.nan)) / net.D_tot if okb else np.nan)
            vp.append(float(bool(ch['valid']) and rr['warning'] not in (1, 2) and okb))
        sp.close()
        n1[f'cD_p{seed}'] = cp; n1[f'valid_p{seed}'] = vp
        cols_c.append(f'cD_p{seed}'); cols_v.append(f'valid_p{seed}')
        act = (net.link_type != 'pipe') | net.directed
        ens_meta.append(dict(seed=seed, base_valid=okb, dS0_over_D=float((S0p - S0) / net.D_tot),
                             base_status_changes=[net.link_ids[k] for k in np.where(act & (np.abs(rb['status'] - base_res['status']) > 0.5))[0]]))
    checked = n1[cols_v].notna().all(axis=1)
    allv = checked & n1.valid & (n1[cols_v].fillna(0) > 0.5).all(axis=1)
    spread = pd.concat([n1.cD] + [n1[c] for c in cols_c], axis=1).max(axis=1) - pd.concat([n1.cD] + [n1[c] for c in cols_c], axis=1).min(axis=1)
    n1['cD_spread'] = np.where(allv, spread, np.nan)
    n1['unstable'] = allv & (n1.cD_spread > AMB_TOL)
    n1['validity_unstable'] = checked & n1[cols_v].ne(n1.valid.astype(float), axis=0).any(axis=1)
    n1['cD_lo'] = np.where(n1.valid, n1.cD, phiH0 - n1.phiT_minus)
    n1['cD_hi'] = np.where(n1.valid, n1.cD, phiH0)
    t1 = time.time()
    px = pd.DataFrame(P.all_proxies(net, n1.phiT_minus.values, base_res['Q']))
    px.insert(0, 'link', [net.link_ids[e] for e in pipes])
    prof = tda.b1_profile(net)
    base_json = {k: v for k, v in base.items() if k != 's_node'}
    meta = dict(net=net.name, inp=os.path.basename(inp_path), sha256=net.sha256, config=cfg, config_signature=sig,
                summary=net.notes, solver=sol.settings, accuracy_chosen=acc, base_check=base_json, S0=S0, phi_H0=phiH0,
                phi_T0=T.phi_T(net), n_failable=int(len(pipes)), n_valid=int(n1.valid.sum()),
                base_pressure_demand_nodes=dict(zip(['min', 'p10', 'p50', 'p90'], np.percentile(base_res['P'][net.demand > 0], [0, 10, 50, 90]).round(2).tolist())),
                solver_closed_links=solver_closed, environment=Hy.environment(),
                ensemble=dict(seeds=list(ENSEMBLE_SEEDS), eps=ENSEMBLE_EPS, amb_tol=AMB_TOL, replicas=ens_meta,
                              unstable=int(n1.unstable.sum()), validity_unstable=int(n1.validity_unstable.sum()),
                              spread_max=float(np.nanmax(n1.cD_spread)) if n1.cD_spread.notna().any() else None,
                              spread_gt_1e6=int((n1.cD_spread > 1e-6).sum())),
                tol=Hy.TOL, seconds_n1=round(t1 - t0, 1), seconds_proxies=round(time.time() - t1, 1),
                b1_total=prof['b1_total'], b1_levels=prof['levels'].tolist(), b1=prof['b1'].tolist())
    n1.to_csv(f_n1 + '.tmp', index=False); os.replace(f_n1 + '.tmp', f_n1)
    px.to_csv(f_px + '.tmp', index=False); os.replace(f_px + '.tmp', f_px)
    np.save(os.path.join(out_dir, f'{net.name}_base_node_supply.npy'), s0)
    with open(f_base + '.tmp', 'w') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1, default=float)
    os.replace(f_base + '.tmp', f_base)
    log(f'{net.name}: {len(pipes)} труб, допустимых {meta["n_valid"]}, точность {acc}, '
        f'{meta["seconds_n1"]} с N-1, {meta["seconds_proxies"]} с показатели')
