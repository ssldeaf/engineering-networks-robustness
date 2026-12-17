"""Сводки и рисунок по результатам N−1 (воспроизводит все числа отчёта).

python -m wdncrit.analyse <папка p20> <папка p40> <папка сводок> [<папка .inp>]

С папкой .inp дополнительно пишется solver_mask_sensitivity.csv (маска по статусам решателя, C5).
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

from . import metrics as Mt
from . import proxies as P

PROXIES = ['bridge', 'ebc', 'topo_loss', 'ebcq_hop', 'ebcq_hop_split', 'rho_inv', 'tda_db1_area', 'rho_inv_pipes',
           'reff_ratio', 'reff_ratio_pipes', 'ebcq_r', 'flow_share', 'flow_x_rho']
TOL_MULT = (0.5, 1.0, 2.0, 10.0)


def valid_at(n1, mult):
    """Допустимость при умножении всех порогов проверок на mult (по сохранённым отношениям невязок)."""
    ok = ~n1.warning.isin([1, 2]) & n1.reason.fillna('').str.startswith('epanet_error').eq(False)
    for col in ('cont_ratio', 'energy_ratio', 'pdd_ratio', 'cut_ratio'):
        ok &= n1[col].fillna(np.inf) <= mult
    return ok.values


def load(out):
    for f in sorted(glob.glob(os.path.join(out, '*_base.json'))):
        b = json.load(open(f)); nm = b['net']
        n1 = pd.read_csv(os.path.join(out, f'{nm}_n1.csv'))
        px = pd.read_csv(os.path.join(out, f'{nm}_proxies.csv'))
        assert (n1.link.values == px.link.values).all()
        for c in px.columns[1:]:
            px[c] = pd.to_numeric(px[c], errors='coerce')
        yield nm, b, n1, px


def network_table(out, preq):
    rows = []
    for nm, b, n1, px in load(out):
        v = n1[n1.valid]
        cpos = v.cD.clip(lower=0)
        disc_old = b['phi_T0'] - v.phiT_minus                    # прежняя формула (по полному спросу)
        exc_new = (v.cD - v.cut_base).clip(lower=0)              # B4: по базовой подаче отрезаемых узлов
        neg = v[v.cD < -1e-6]
        gain = -neg.cD * b['summary']['D_tot_m3s']
        sink_drop = b['base_check']['sink_inflow'] - neg.sink_inflow
        rows.append(dict(
            preq=preq, net=nm, pipes=len(n1), valid=int(n1.valid.sum()), invalid_share=round(1 - n1.valid.mean(), 4),
            accuracy=b['accuracy_chosen'], phi_H0=round(b['phi_H0'], 4),
            p_min=b['base_pressure_demand_nodes']['min'], p10=b['base_pressure_demand_nodes']['p10'],
            p50=b['base_pressure_demand_nodes']['p50'],
            pipes_with_loss=int((v.cD > Mt.ZERO).sum()), pipes_crit=int((v.cD >= Mt.CRIT).sum()),
            hydraulic_share_old=float((v.cD - disc_old).clip(lower=0).sum() / cpos.sum()) if cpos.sum() > 0 else np.nan,
            hydraulic_share=float(exc_new.sum() / cpos.sum()) if cpos.sum() > 0 else np.nan,
            neg_cD=int(len(neg)), neg_cD_min=float(v.cD.min()),
            neg_with_sink_drop=int((sink_drop >= 0.999 * gain).sum()),
            accepted_unfed_supply=int((v.unfed_supply > 0).sum()), unfed_supply_max=float(v.unfed_supply.max()),
            accepted_cut_ratio_max=float(v.cut_ratio.max()), rejected_cut_flow=int(n1.reason.fillna('').str.contains('cut_flow').sum()),
            bound_viol=int(n1.bound_violation.sum()), bridges=int(px.bridge.sum()), b1=b['b1_total'],
            **({} if 'ensemble' not in b else dict(
                ens_unstable=b['ensemble']['unstable'], ens_validity_unstable=b['ensemble']['validity_unstable'],
                ens_spread_max=b['ensemble']['spread_max'], ens_spread_gt_1e6=b['ensemble']['spread_gt_1e6'],
                ens_base_dS0_max=max(abs(r['dS0_over_D']) for r in b['ensemble']['replicas']),
                ens_base_status_changes=';'.join(sorted({x for r in b['ensemble']['replicas'] for x in r['base_status_changes']})))),
        ))
    return pd.DataFrame(rows)


def agreement_table(out, preq):
    rows = []
    for nm, b, n1, px in load(out):
        nonbr = n1.valid.values & (px.topo_loss.values == 0)        # отказ никого не отрезает: φ_T(E∖e) = φ_T0
        tr = {f'tol×{m:g}': (valid_at(n1, m), n1.cD.values) for m in TOL_MULT}
        tr['valid'] = (n1.valid.values, n1.cD.values)
        tr['lo'] = (np.ones(len(n1), bool), n1.cD_lo.values)
        tr['hi'] = (np.ones(len(n1), bool), n1.cD_hi.values)
        tr['nonbridge'] = (nonbr, n1.cD.values)
        if 'unstable' in n1:                                         # раунд 3, D1: ансамбль копий
            uns = (n1.unstable.fillna(False) | n1.validity_unstable.fillna(False)).values.astype(bool)
            tr['stable'] = (n1.valid.values & ~uns, n1.cD.values)
            tr['nonbridge_stable'] = (nonbr & ~uns, n1.cD.values)
            for c in [c for c in n1.columns if c.startswith('cD_p')]:
                seed = c[4:]
                vp = n1[f'valid_p{seed}'].fillna(n1.valid.astype(float)).values > 0.5
                cp = np.where(n1[c].isna(), n1.cD, n1[c]).astype(float)
                tr[f'rep{seed}'] = (vp, cp)
                tr[f'nonbridge_rep{seed}'] = (vp & (px.topo_loss.values == 0), cp)
        for t, (mask, c) in tr.items():
            if mask.sum() < 20:
                continue
            c = np.where(np.abs(c) < Mt.ZERO, 0.0, c)
            for p in PROXIES:
                r = Mt.agreement(px[p].values[mask], c[mask])
                r.update(preq=preq, net=nm, proxy=p, tier=P.TIERS[p], treatment=t, m=int(mask.sum()))
                rows.append(r)
    return pd.DataFrame(rows)


def summarise(res, nets, treat, col):
    d = res[(res.treatment == treat) & res.net.isin(nets)]
    g = d.groupby(['preq', 'proxy'])[col]
    s = pd.DataFrame({'median': g.median(), 'min': g.min(), 'max': g.max(), 'n_nets': g.count()}).reset_index()
    s['tier'] = s.proxy.map(P.TIERS)
    return s


def lift_table(res, nets, treat):
    """Прирост над случайным порядком: медиана по сетям и число сетей с приростом > 0."""
    d = res[(res.treatment == treat) & res.net.isin(nets)]
    rows = []
    for (pq, p), g in d.groupby(['preq', 'proxy']):
        r = dict(preq=pq, proxy=p, tier=P.TIERS[p])
        for col, rc in [('recall@10', 'rand_recall@10'), ('rprec', 'rand_rprec'), ('ap_crit', 'rand_ap_crit'), ('loss@10', 'rand_loss@10')]:
            x = (g[col] - g[rc]).dropna()
            r[f'd_{col}_median'] = x.median() if len(x) else np.nan
            r[f'd_{col}_pos'] = int((x > 0).sum()); r[f'd_{col}_n'] = int(len(x))
        rows.append(r)
    return pd.DataFrame(rows)


def main(argv=None):
    a = argv or sys.argv[1:]
    p20, p40, out = a[:3]
    inp_dir = a[3] if len(a) > 3 else None
    os.makedirs(out, exist_ok=True)
    net = pd.concat([network_table(p20, 20), network_table(p40, 40)])
    res = pd.concat([agreement_table(p20, 20), agreement_table(p40, 40)])
    net.to_csv(os.path.join(out, 'networks.csv'), index=False)
    res.to_csv(os.path.join(out, 'agreement_all.csv'), index=False)
    ky = [n for n in net.net.unique() if n.startswith('ky')]
    for t in res.treatment.unique():
        parts = [summarise(res, ky, t, col).rename(columns={'median': f'{col}_median', 'min': f'{col}_min',
                                                             'max': f'{col}_max', 'n_nets': f'{col}_n'})
                 for col in ('recall@10', 'loss@10', 'rprec', 'ap_crit', 'tau_b')]
        s = parts[0]
        for p_ in parts[1:]:
            s = s.merge(p_.drop(columns='tier'), on=['preq', 'proxy'])
        s.to_csv(os.path.join(out, f'summary_{t.replace("×", "x")}.csv'), index=False)
        lift_table(res, ky, t).to_csv(os.path.join(out, f'lift_{t.replace("×", "x")}.csv'), index=False)
    app = [d for d in (p20.replace('_p20', '_appendix_p20'), p40.replace('_p40', '_appendix_p40')) if d not in (p20, p40) and os.path.isdir(d)]
    sources_table([p20, p40] + app).to_csv(os.path.join(out, 'SOURCES_sha256.csv'), index=False)
    if app:
        appendix_table(app).to_csv(os.path.join(out, 'appendix_Net2_Net6.csv'), index=False)
    if inp_dir:
        sm = pd.concat([solver_mask_sensitivity(p20, 20, inp_dir), solver_mask_sensitivity(p40, 40, inp_dir)])
        sm.to_csv(os.path.join(out, 'solver_mask_sensitivity.csv'), index=False)


if __name__ == '__main__':
    main()


def solver_mask_sensitivity(out, preq, inp_dir):
    """Раунд 2, C5. Основная маска fed — достижимость по связям, открытым в .inp (потенциальная
    связность заданной конфигурации). Здесь — альтернатива: связи, закрытые решателем EPANET в
    исходном режиме t = 0 (например, PRV), считаются неактивными. Пересчитываются φ_T, topo_loss,
    подвыборка «без отключения» и согласие topo_loss с c_e на допустимых сценариях."""
    import copy
    from . import model as M, topo as T
    rows = []
    for nm, b, n1, px in load(out):
        closed = b.get('solver_closed_links', [])
        if not closed:
            rows.append(dict(preq=preq, net=nm, solver_closed=0)); continue
        net = M.load_net(os.path.join(inp_dir, b['inp']), nm)
        alt = copy.copy(net); alt.active = net.active.copy()
        for lid in closed:
            alt.active[net.link_ids.index(lid)] = False
        d = np.where(net.demand > 0, net.demand, 0.0)
        fed0, fed0a = T.fed_mask(net), T.fed_mask(alt)
        s0 = np.load(os.path.join(out, f'{nm}_base_node_supply.npy'))
        idx = n1.idx.values
        phiT_alt = np.array([d[T.fed_mask(alt, [e])].sum() / d.sum() for e in idx])
        topo_alt = 1.0 - phiT_alt / (d[fed0a].sum() / d.sum())
        v = n1.valid.values
        c = np.where(np.abs(n1.cD.values) < Mt.ZERO, 0.0, n1.cD.values)
        r0 = Mt.agreement(px.topo_loss.values[v], c[v]); r1 = Mt.agreement(topo_alt[v], c[v])
        nb0 = v & (px.topo_loss.values == 0); nb1 = v & (topo_alt == 0)
        rows.append(dict(preq=preq, net=nm, solver_closed=len(closed), closed_ids=';'.join(closed),
                         nodes_diff=int((fed0 != fed0a).sum()), demand_nodes_diff=int(((fed0 != fed0a) & (d > 0)).sum()),
                         demand_share_diff=float(d[fed0 != fed0a].sum() / d.sum()),
                         base_supply_diff_m3s=float(s0[fed0 != fed0a].sum()),
                         pipes_topo_changed=int((np.abs(topo_alt - px.topo_loss.values) > 1e-12).sum()),
                         recall10_inp=r0['recall@10'], recall10_solver=r1['recall@10'],
                         ap_crit_inp=r0['ap_crit'], ap_crit_solver=r1['ap_crit'],
                         nonbridge_inp=int(nb0.sum()), nonbridge_solver=int(nb1.sum()), nonbridge_sym_diff=int((nb0 != nb1).sum())))
    return pd.DataFrame(rows)


def negative_cd_census(out, inp_dir, ztol=1e-6):
    """Отрицательные c_e (подача выросла после закрытия трубы), допустимые сценарии сетей ky*.

    Знаковый баланс по узлам с заданным напором (резервуары, баки) и состояние активных
    элементов. Класс A: падение притока в узлы с заданным напором покрывает прирост подачи
    (бак или резервуар перестал принимать воду). Класс B: иначе, но в сценарии изменился статус
    насоса, клапана или трубы с обратным клапаном, или вырос расход насосов. Класс C: остальное.
    Сценарии пересчитываются тем же решателем и с той же точностью, что в base.json."""
    from . import model as M, hydraulics as Hy, n1 as N1
    rows = []
    for nm, b, n1, px in load(out):
        if not nm.startswith('ky'):
            continue
        v = n1[n1.valid & (n1.cD < -ztol)]
        if v.empty:
            continue
        net = M.load_net(os.path.join(inp_dir, b['inp']), nm)
        sol = Hy.PDDSolver(net, accuracy=b['accuracy_chosen'], preq=b['config']['preq'], pmin=b['config']['pmin'],
                           pexp=b['config']['pexp'], trials=N1.TRIALS)
        fixed = np.where(net.node_type != 'J')[0]
        pump = net.link_type == 'pump'; act_el = pump | (net.link_type == 'valve') | ((net.link_type == 'pipe') & net.directed)

        def balance(r):
            inflow = np.zeros(net.n)
            np.add.at(inflow, net.v, r['Q']); np.add.at(inflow, net.u, -r['Q'])
            o = -inflow[fixed]                                   # >0 — отдаёт воду, <0 — принимает
            return float(np.maximum(o, 0).sum()), float(np.maximum(-o, 0).sum())
        r0 = sol.run(); src0, sink0 = balance(r0)
        from . import topo as T
        S0 = Hy.check(net, r0, T.fed_mask(net), pmin=b['config']['pmin'], preq=b['config']['preq'], pexp=b['config']['pexp'])['S']
        for _, row in v.iterrows():
            e = int(row.idx); r = sol.run([e])
            src, sink = balance(r)
            c_re = (S0 - Hy.check(net, r, T.fed_mask(net, [e]), pmin=b['config']['pmin'], preq=b['config']['preq'],
                                  pexp=b['config']['pexp'])['S']) / net.D_tot
            gain = -row.cD * net.D_tot
            # класс A — по сохранённым величинам (как в networks.csv), чтобы перепись совпадала со сводкой
            sink_drop = b['base_check']['sink_inflow'] - row.sink_inflow
            st_change = act_el & (np.abs(r['status'] - r0['status']) > 0.5)
            st_change[e] = False
            dpump = float(np.abs(r['Q'][pump]).sum() - np.abs(r0['Q'][pump]).sum())
            cls = 'A' if sink_drop >= 0.999 * gain else ('B' if st_change.any() or dpump > 0.5 * gain else 'C')
            rows.append(dict(net=nm, link=row.link, cD=row.cD, cD_resolved=c_re, gain_m3s=gain, sink_drop_stored=sink_drop, d_source_out=src - src0, d_sink_in=sink - sink0,
                             d_pump_flow=dpump, active_status_changes=int(st_change.sum()),
                             changed=';'.join(net.link_ids[k] for k in np.where(st_change)[0][:5]), cls=cls))
        sol.close()
    return pd.DataFrame(rows)


def sources_table(dirs):
    """Модели, подписи конфигурации и среда расчёта для каждой папки результатов."""
    rows = []
    for out in dirs:
        for f in sorted(glob.glob(os.path.join(out, '*_base.json'))):
            b = json.load(open(f)); env = b.get('environment', {})
            rows.append(dict(folder=os.path.basename(os.path.normpath(out)), net=b['net'], preq=b['config']['preq'],
                             model_sha256=b['config']['model_sha256'], config_signature=b['config_signature'],
                             code_version=b['config']['code_version'], accuracy=b['accuracy_chosen'],
                             python=env.get('python'), platform=env.get('platform'), epanet_lib_sha256=env.get('epanet_lib_sha256'),
                             code_sha256=env.get('code_sha256'), solver_closed_links=';'.join(b.get('solver_closed_links', []))))
    return pd.DataFrame(rows)


def appendix_table(dirs, proxies=('topo_loss', 'bridge', 'rho_inv', 'flow_share', 'flow_x_rho')):
    """Net2 и Net6: допустимость, неустойчивость и AP основных показателей (в медианы не входят)."""
    rows = []
    for out in dirs:
        for nm, b, n1, px in load(out):
            v = n1.valid.values; c = np.where(np.abs(n1.cD.values) < Mt.ZERO, 0, n1.cD.values)
            r = {p: Mt.agreement(px[p].values[v], c[v]) for p in proxies}
            rows.append(dict(preq=b['config']['preq'], net=nm, pipes=len(n1), valid=int(v.sum()), phi_H0=round(b['phi_H0'], 4),
                             n_crit=r[proxies[0]]['n_crit'], rand_ap=r[proxies[0]]['rand_ap_crit'],
                             **{f'ap_{p}': r[p]['ap_crit'] for p in proxies},
                             unstable=int(n1.get('unstable', pd.Series(False)).sum()),
                             validity_unstable=int(n1.get('validity_unstable', pd.Series(False)).sum()),
                             reasons=n1.reason.fillna('').str.split(';').explode().replace('', np.nan).dropna().value_counts().to_dict()))
    return pd.DataFrame(rows)
