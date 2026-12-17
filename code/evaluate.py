"""Rebuild the article's finite-collection comparisons from saved scenario results.

No EPANET runs or learned models are involved. Missing single-pipe contributions
in the adapted Diao score keep the affected box; missing values are not zeros.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAUS = (0.01, 0.05, 0.10)
TOL = 1e-12
KY = {f'ky{i}' for i in (1, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18)}


def masks(z, box, iso, loss, tau):
    pipes, u, v = z['pipes'], z['u'], z['v']
    a, b = box[u[pipes]], box[v[pipes]]
    inter = z['active'][pipes] & (a != b)
    source_box = np.zeros(int(box.max()) + 1, bool)
    source_box[box[z['source']]] = True
    drop = np.isfinite(iso) & (iso < tau - TOL) & ~source_box
    inner_source = (~inter) & (z['res_tank'][u[pipes]] | z['res_tank'][v[pipes]])
    score = np.zeros(len(source_box))
    incomplete = np.zeros(len(source_box), bool)
    for use, parent in ((inter, a), (inter, b), (inner_source, a)):
        np.add.at(score, parent[use], np.where(np.isfinite(loss[use]), loss[use], 0))
        incomplete[parent[use & ~np.isfinite(loss)]] = True
    score = np.minimum(score, 1)
    evaluate = {
        'basic': inter | (~inter & ~drop[a]),
        'boundary': (inter & ~(drop[a] | drop[b])) | (~inter & ~drop[a]),
        'diao_adapted': inter | inner_source | (~inter & ((score[a] >= tau - TOL) | incomplete[a])),
    }
    costs = {'basic': int((~source_box).sum()), 'boundary': int((~source_box).sum()), 'diao_adapted': 0}
    return evaluate, costs, source_box


def record(net, preq, r, tau, target, values, evaluate, niso, rule, iso, **extra):
    known = np.isfinite(values)
    critical = known & (values >= tau - TOL)
    m = len(values)
    return dict(net=net, group='KY' if net in KY else 'other', preq=preq,
                r=r, tau=tau, target=target, rule=rule, pipes=m,
                n_valid=int(known.sum()), n_critical=int(critical.sum()),
                missed=int((critical & ~evaluate).sum()),
                unknown_skipped=int((~known & ~evaluate).sum()),
                isolations=niso, evaluated=int(evaluate.sum()),
                invalid_isolations=int((~np.isfinite(iso)).sum()),
                saving=1 - (niso + int(evaluate.sum())) / m,
                # This diagnostic uses oracle invalidity from the complete N-1.
                saving_unknown_retained=1 - (niso + int((evaluate | ~known).sum())) / m,
                **extra)


def main(output):
    data = ROOT / 'data'
    output.mkdir(parents=True, exist_ok=True)
    structural = []
    inequalities = 0
    for path in sorted((data / 'struct_dir').glob('*.npz')):
        z = np.load(path, allow_pickle=False)
        for r in (1, 2, 4, 8):
            box, iso = z[f'box_r{r}'], z[f'iso_r{r}']
            sb = np.zeros(int(box.max()) + 1, bool); sb[box[z['source']]] = True
            pa, pb = box[z['u'][z['pipes']]], box[z['v'][z['pipes']]]
            for side, parent in enumerate((pa, pb)):
                clean = ~sb[parent] & ((pa != pb) if side else np.ones(len(pa),bool))
                assert np.all(z['phi'][clean] <= iso[parent[clean]] + TOL), path.name
                inequalities += int(clean.sum())
            for tau in TAUS:
                ev, costs, _ = masks(z, box, iso, z['phi'], tau)
                for rule, e in ev.items():
                    rec = record(path.stem, 0, r, tau, 'structural', z['phi'], e, costs[rule], rule, iso)
                    structural.append(rec)
                    if rule != 'diao_adapted': assert rec['missed'] == 0
    structural = pd.DataFrame(structural)
    structural.to_csv(output / 'structural.csv', index=False)

    base = pd.read_csv(data/'n1/n1_base_summary.csv').set_index(['net', 'preq'])
    hydraulic, risk_rows = [], []
    unique = {}
    for path in sorted((data / 'hyd').glob('*.npz')):
        net, p, rr = path.stem.rsplit('_', 2); preq, r = int(p[1:]), int(rr[1:])
        z = np.load(path, allow_pickle=False)
        n1 = pd.read_csv(data/f'n1/{net}_p{preq}_n1.csv').set_index('idx').reindex(z['pipes'])
        valid = n1.valid.to_numpy(bool)
        c = np.where(valid, n1.cD.to_numpy(float), np.nan)
        phi = n1.cut_base.to_numpy(float)
        d0 = max(0., 1 - float(base.loc[(net, preq), 'S0']/base.loc[(net, preq), 'D_tot']))
        box, iso = z['box'], z['iso']
        for tau in TAUS:
            for target, values, isolation in [('incremental', c, iso), ('absolute', c+d0, iso+d0)]:
                ev, costs, sb = masks(z, box, isolation, values, tau)
                for rule, e in ev.items():
                    hydraulic.append(record(net, preq, r, tau, target, values, e, costs[rule], rule, isolation, delta0=d0))
            ev, _, sb = masks(z, box, iso, c, tau)
            critical = np.isfinite(c) & (c >= tau-TOL)
            unc = critical & (phi < tau + d0 - TOL)
            a, b = box[z['u'][z['pipes']]], box[z['v'][z['pipes']]]
            clean_adjacent = ~sb[a] | ~sb[b]
            risk = unc & clean_adjacent
            touched = set(a[risk & ~sb[a]]) | set(b[risk & ~sb[b]])
            margins = [float(iso[k]-tau) for k in touched if np.isfinite(iso[k])]
            group = 'KY' if net in KY else 'other'
            pool = unique.setdefault((group, preq), {k:set() for k in ['critical', 'uncertified', 'at_risk', 'invalid', 'invalid_skipped']})
            for key, mask in [('critical',critical),('uncertified',unc),('at_risk',risk)]:
                pool[key] |= {(net, tau, int(i)) for i in z['pipes'][mask]}
            for key, mask in [('invalid',~np.isfinite(c)),('invalid_skipped',~np.isfinite(c) & ~ev['boundary'])]:
                pool[key] |= {(net, int(i)) for i in z['pipes'][mask]}
            risk_rows.append(dict(net=net,group=group,preq=preq,r=r,tau=tau,
                                  min_margin=min(margins) if margins else np.nan))
    hydraulic = pd.DataFrame(hydraulic)
    hydraulic.to_csv(output/'hydraulic.csv', index=False)
    risk_frame = pd.DataFrame(risk_rows)
    risks = []
    for (group, preq), pool in unique.items():
        margins = risk_frame[(risk_frame.group==group)&(risk_frame.preq==preq)].min_margin
        risks.append(dict(group=group, preq=preq, **{k:len(v) for k,v in pool.items()},
                          min_margin_pp=100*float(margins.min())))
    pd.DataFrame(risks).to_csv(output/'effective_validation.csv', index=False)

    # One radius per network/threshold. The rule was developed before this reanalysis.
    structural['chosen_radius'] = np.where(structural.pipes*structural.tau < 20, 1, 2)
    hydraulic['chosen_radius'] = np.where(hydraulic.pipes*hydraulic.tau < 100, 2, 4)
    summaries = []
    for cohort, frame in [('structural',structural),('hydraulic',hydraulic)]:
        selected = frame[frame.r==frame.chosen_radius].copy()
        for (group, preq, tau, target, rule), block in selected.groupby(['group','preq','tau','target','rule']):
            summaries.append(dict(cohort=cohort,group=group,preq=preq,tau=tau,target=target,rule=rule,
                                  networks=block.net.nunique(),saving_median_percent=100*block.saving.median(),
                                  retrospective_median_percent=100*block.saving_unknown_retained.median(),
                                  critical=int(block.n_critical.sum()),missed=int(block.missed.sum()),
                                  invalid_skipped=int(block.unknown_skipped.sum())))
        selected.to_csv(output/f'{cohort}_fixed.csv',index=False)
    pd.DataFrame(summaries).to_csv(output/'summary.csv',index=False)
    # Matched changes in savings across networks, reported descriptively.
    paired=[]
    for cohort,frame in [('structural',structural),('hydraulic',hydraulic)]:
        selected=frame[frame.r==frame.chosen_radius]
        p=selected.pivot(index=['net','group','preq','tau','target'],columns='rule',values='saving')
        p['delta']=100*(p['boundary']-p['basic'])
        for key,b in p.reset_index().groupby(['group','preq','tau','target']):
            paired.append(dict(cohort=cohort,group=key[0],preq=key[1],tau=key[2],target=key[3],
                               networks=len(b),median_paired_gain_pp=b.delta.median(),
                               improved=int((b.delta>0).sum()),tied=int((b.delta==0).sum())))
    pd.DataFrame(paired).to_csv(output/'paired_changes.csv',index=False)
    checks=dict(structural_networks=int(structural.net.nunique()),
                hydraulic_networks=int(hydraulic.net.nunique()),
                structural_box_pipe_inequalities=inequalities,
                structural_rule_misses=int(structural[structural.rule!='diao_adapted'].missed.sum()),
                hydraulic_incremental_misses=int(hydraulic[(hydraulic.target=='incremental') & (hydraulic.rule!='diao_adapted')].missed.sum()),
                structural_rows=len(structural),hydraulic_rows=len(hydraulic),
                unknown_diao_policy='retain boxes with any unknown required score contribution',
                new_hydraulic_simulations=0)
    (output/'CHECKS.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(data.rglob('*')) if p.is_file()}
    (output/'INPUT_SHA256.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
    print(json.dumps(checks,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'reproduce/results')
    main(parser.parse_args().output)
