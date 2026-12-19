"""Locked confirmation comparisons, full-refit diagnostics and secondary transfer."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from data import HERE,RESULTS,INPUT
from fit_models_v2 import PRIMARY

def load_predictions():
    paths=list((RESULTS/'predictions').glob('*_development.csv'))
    frames=[pd.read_csv(x) for x in paths]
    for label in ('confirmation','large','external'):
        d=pd.read_csv(RESULTS/f'{label}_predictions.csv');d['mode']=label.upper();d['repeat']=0;frames.append(d)
    p=pd.concat(frames,ignore_index=True);p['ae']=abs(p.y-p.prediction)
    return p

def main():
    p=load_predictions();lock=json.loads((RESULTS/'MODEL_LOCK.json').read_text())
    errors=p.groupby(['mode','model','features','graph','family'],as_index=False).ae.mean()
    errors.to_csv(RESULTS/'errors_by_graph.csv',index=False)
    summary=errors.groupby(['mode','model','features'],as_index=False).ae.mean().rename(columns={'ae':'MAE'})
    summary.to_csv(RESULTS/'model_summary.csv',index=False)
    errors.groupby(['mode','model','features','family']).ae.mean().to_csv(RESULTS/'family_errors.csv')
    p.groupby(['mode','model','features','q']).ae.mean().to_csv(RESULTS/'depth_errors.csv')
    p[p['mode']=='CV'].groupby(['model','features','repeat']).ae.mean().to_csv(RESULTS/'repeat_errors.csv')
    ref=pd.read_csv(RESULTS/'confirmation_rows.csv')
    graph=ref[['graph','family']].drop_duplicates().sort_values('graph').reset_index(drop=True)
    gerr=errors[errors['mode']=='CONFIRMATION'].set_index(['model','features','graph']).ae
    keys=[(a,b,c) for a in ('Ridge','HGB') for b,c in PRIMARY]
    delta=np.array([[gerr.loc[(a,b,g)]-gerr.loc[(a,c,g)] for g in graph.graph] for a,b,c in keys])
    point=delta.mean(axis=1);rng=np.random.default_rng(202612051)
    boot=np.zeros((10000,8))
    for family,g in graph.groupby('family'):
        indices=rng.choice(g.index,(10000,len(g)),replace=True)
        boot+=delta[:,indices].mean(axis=2).T/8
    fixed=np.quantile(boot,[.025,.975,.025/8,1-.025/8],axis=0)
    # Load every predeclared refit. Never silently report a partial bootstrap.
    refits=[]
    for i in range(200):
        file=RESULTS/f'bootstrap/{i:03d}.npz'
        if not file.exists():raise RuntimeError(f'Full bootstrap incomplete: missing {i}')
        with np.load(file) as data:
            pred=data['prediction'];take=data['test_graph_sample']
            assert pred.shape==(2,8,len(ref))
            mae=abs(pred-ref.y.to_numpy()[None,None,:]).reshape(2,8,len(graph),6).mean(axis=-1)
            mae=mae[:,:,take].mean(axis=-1)
            refits.append(np.array([mae[ai,2*j]-mae[ai,2*j+1] for ai in range(2) for j in range(4)]))
    refits=np.array(refits);np.save(RESULTS/'refit_effects.npy',refits)
    sd=refits.std(axis=0,ddof=1)
    maximum=np.max(abs(refits-point)/np.maximum(sd,1e-15),axis=1)
    critical=float(np.quantile(maximum,.95,method='higher'))
    lo,hi=point-critical*sd,point+critical*sd
    percentile=np.quantile(refits,[.025,.975],axis=0)
    rows=[]
    for i,(algo,b,c) in enumerate(keys):
        margin=lock['operational_margin'][algo]
        lower=min(fixed[2,i],lo[i]);upper=max(fixed[3,i],hi[i])
        status='uncertain'
        if lower>margin:status='gain_exceeds_operational_margin'
        elif upper<margin:status='gain_of_operational_size_not_supported'
        rows.append(dict(model=algo,baseline=b,addition=c,delta=point[i],fixed95_low=fixed[0,i],fixed95_high=fixed[1,i],
          fixed_simultaneous_low=fixed[2,i],fixed_simultaneous_high=fixed[3,i],refit95_low=percentile[0,i],refit95_high=percentile[1,i],
          refit_max_low=lo[i],refit_max_high=hi[i],refit_bias=refits[:,i].mean()-point[i],refit_SD=sd[i],
          margin=margin,joint_positive=lower>0,operational_status=status))
    contrasts=pd.DataFrame(rows);contrasts.to_csv(RESULTS/'confirmation_contrasts.csv',index=False)
    (RESULTS/'bootstrap_diagnostics.json').write_text(json.dumps(dict(replicates=200,critical_max=critical,
        max_quantile_odd=float(np.quantile(maximum[::2],.95)),max_quantile_even=float(np.quantile(maximum[1::2],.95)),
        conditional_fixed_families=True,finite_sample_coverage_guaranteed=False),indent=2))
    baselines=[]
    for label in ('development','confirmation','large','external'):
        d=pd.read_csv(RESULTS/f'{label}_rows.csv')
        mf=pd.read_csv(RESULTS/f'{label}_meanfield.csv')
        d=d.merge(mf[['graph','trajectory','q','meanfield','meanfield_bounded']],on=['graph','trajectory','q'])
        d['bound_midpoint']=(d.lower+d.upper)/2
        for m in ('mc1','mc8','mc32'):d[m+'_bounded']=np.clip(d[m],d.lower,d.upper)
        for method in ('current_s','bound_midpoint','meanfield','meanfield_bounded','mc1','mc8','mc32','mc1_bounded','mc8_bounded','mc32_bounded'):
            z=d[['graph','family']].copy();z['ae']=abs(d.y-d[method])
            for name,g in z.groupby('family'):
                baselines.append(dict(cohort=label,method=method,family=name,MAE=g.groupby('graph').ae.mean().mean()))
    pd.DataFrame(baselines).to_csv(RESULTS/'baseline_by_family.csv',index=False)
    b=pd.DataFrame(baselines).groupby(['cohort','method'],as_index=False).MAE.mean();b.to_csv(RESULTS/'baseline_summary.csv',index=False)
    numeric=pd.read_csv(RESULTS/'confirmation_numerical_audit.csv').merge(ref[['graph','trajectory','q','y','label_se']],on=['graph','trajectory','q'])
    audited=p[p['mode']=='CONFIRMATION'].merge(numeric[['graph','trajectory','q','y16384']],on=['graph','trajectory','q'])
    audited['ae']=abs(audited.y16384-audited.prediction)
    audited.groupby(['model','features']).ae.mean().to_csv(RESULTS/'numeric_audit_MAE.csv')
    sensitivity=pd.read_csv(RESULTS/'priority_sensitivity_predictions.csv');sensitivity['ae']=abs(sensitivity.y-sensitivity.prediction)
    sensitivity.groupby(['model','features','encoding']).ae.mean().to_csv(RESULTS/'priority_sensitivity_MAE.csv')
    stats=dict(development_graphs=480,confirmation_graphs=192,large_graphs=72,external_graphs=36,
        development_rows=2880,confirmation_rows=len(ref),development_mean_label_SE=float(pd.read_csv(RESULTS/'development_rows.csv').label_se.mean()),
        confirmation_mean_label_SE=float(ref.label_se.mean()),numerical_audit_MAE=float(abs(numeric.y-numeric.y16384).mean()),
        development_max_n=max(x['n'] for x in json.loads((INPUT/'development_graphs.json').read_text())),
        large_min_n=min(x['n'] for x in json.loads((INPUT/'large_graphs.json').read_text())),
        large_max_n=max(x['n'] for x in json.loads((INPUT/'large_graphs.json').read_text())),
        margins=lock['operational_margin'],joint_positive_contrasts=int(contrasts.joint_positive.sum()),
        operational_status=contrasts.operational_status.value_counts().to_dict())
    (RESULTS/'paper_numbers.json').write_text(json.dumps(stats,indent=2))
    print(summary.pivot(index=['model','features'],columns='mode',values='MAE').round(6).to_string())
    print(contrasts.round(7).to_string(index=False));print(b.round(6).to_string(index=False))

if __name__=='__main__':main()
