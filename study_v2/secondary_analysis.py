"""Explicitly secondary, locked-model diagnostics; no refitting or selection."""
import json
import numpy as np
import pandas as pd
from data import RESULTS
from fit_models_v2 import PRIMARY


def paired_intervals(delta, families, seed, multiplicity):
    """Rows are contrasts, columns are G0; whole families retain their weights."""
    repetitions=100000 if multiplicity>=32 else 10000
    rng=np.random.default_rng(seed);boot=np.zeros((repetitions,len(delta)))
    for family in sorted(set(families)):
        idx=np.flatnonzero(np.asarray(families)==family)
        for start in range(0,repetitions,2500):
            sample=rng.choice(idx,(min(2500,repetitions-start),len(idx)),replace=True)
            boot[start:start+len(sample)]+=delta[:,sample].mean(axis=2).T*len(idx)/len(families)
    return np.quantile(boot,[.025,.975,.025/multiplicity,1-.025/multiplicity],axis=0)


def main():
    p=pd.read_csv(RESULTS/'confirmation_predictions.csv');ref=pd.read_csv(RESULTS/'confirmation_rows.csv')
    graphs=ref[['graph','family']].drop_duplicates().sort_values('graph')
    p['ae']=abs(p.y-p.prediction)
    e=p.groupby(['model','features','graph']).ae.mean()
    pairs=sorted(set(zip(p.model,p.features)))
    contrasts=[];keys=[]
    for method in ('mc8','mc32'):
        b=ref.assign(ae=abs(ref.y-ref[method])).groupby('graph').ae.mean()
        for algo,s in pairs:
            contrasts.append([e.loc[algo,s,g]-b.loc[g] for g in graphs.graph]);keys.append((method,algo,s))
    delta=np.asarray(contrasts);ci=paired_intervals(delta,graphs.family,212056,len(keys));rows=[]
    for i,(method,algo,s) in enumerate(keys):
        rows.append(dict(method=method,model=algo,features=s,delta_ML_minus_MC=delta[i].mean(),
          low95=ci[0,i],high95=ci[1,i],simultaneous_low=ci[2,i],simultaneous_high=ci[3,i],
          multiplicity=len(keys),bootstrap_replicates=100000,fixed_models_only=True))
    pd.DataFrame(rows).to_csv(RESULTS/'secondary_MC_contrasts.csv',index=False)
    # Compare both numerical references on exactly the same audited G0 rows.
    numeric=pd.read_csv(RESULTS/'confirmation_numerical_audit.csv')
    a=p.merge(numeric[['graph','trajectory','q','y16384']],on=['graph','trajectory','q'],validate='many_to_one')
    out=[]
    for truth in ('y','y16384'):
        z=a.assign(error=abs(a[truth]-a.prediction)).groupby(['model','features']).error.mean()
        for algo in ('Ridge','HGB'):
            for b,c in PRIMARY:
                out.append(dict(reference=truth,model=algo,baseline=b,addition=c,delta=z.loc[algo,b]-z.loc[algo,c]))
    pd.DataFrame(out).to_csv(RESULTS/'numeric_audit_contrasts.csv',index=False)
    sensitivity=pd.read_csv(RESULTS/'priority_sensitivity_predictions.csv')
    original=p[p.graph.isin(sensitivity.graph.unique())].copy();original['encoding']=-1
    allp=pd.concat([original,sensitivity],ignore_index=True);allp['error']=abs(allp.y-allp.prediction)
    z=allp.groupby(['encoding','model','features']).error.mean();rows=[]
    for encoding in sorted(allp.encoding.unique()):
        for algo in ('Ridge','HGB'):
            for b,c in PRIMARY:
                rows.append(dict(encoding=int(encoding),model=algo,baseline=b,addition=c,
                                 delta=z.loc[encoding,algo,b]-z.loc[encoding,algo,c]))
    pd.DataFrame(rows).to_csv(RESULTS/'priority_sensitivity_contrasts.csv',index=False)
    # A joint-history comparison is exploratory, outside the eight primary tests.
    extra=np.array([[e.loc[algo,'J0',g]-e.loc[algo,'J1',g] for g in graphs.graph] for algo in ('Ridge','HGB')])
    ci=paired_intervals(extra,graphs.family,212057,2)
    pd.DataFrame([dict(model=algo,delta=extra[i].mean(),low95=ci[0,i],high95=ci[1,i],
                      simultaneous_low=ci[2,i],simultaneous_high=ci[3,i]) for i,algo in enumerate(('Ridge','HGB'))]).to_csv(RESULTS/'secondary_joint_history.csv',index=False)
    mc_results=pd.read_csv(RESULTS/'secondary_MC_contrasts.csv')
    result=dict(MC_adjusted_comparisons=len(keys),MC8_positive=int((mc_results.query("method=='mc8'").simultaneous_low>0).sum()),
                numerical_reference_comparisons=len(out),priority_encodings=4,interpretation='Secondary fixed-model diagnostics; not training-uncertainty intervals.')
    (RESULTS/'SECONDARY_DIAGNOSTICS.json').write_text(json.dumps(result,indent=2))
    availability=[]
    for cohort in ('development','confirmation','large','external'):
        df=pd.read_csv(RESULTS/f'{cohort}_rows.csv')
        for prefix in ('i_','c_','h0_','h1_'):
            for family,z in df.groupby('family'):
                # Initial repeated states are first collapsed to G0; all other
                # stages retain six states then equal G0 weights.
                for method,valid in [('color','color_valid'),('ball','db_valid')]:
                    rate=float(z.groupby('graph')[prefix+valid].mean().mean())
                    availability.append(dict(cohort=cohort,stage=prefix,method=method,family=family,valid_fraction=rate))
    pd.DataFrame(availability).to_csv(RESULTS/'cover_availability.csv',index=False)
    # Inspect the actual utility of broad analytic bounds, keeping predictions fixed.
    import joblib
    from fit_models_v2 import bounded_predict
    bound_rows=[]
    for cohort in ('confirmation','large','external'):
        df=pd.read_csv(RESULTS/f'{cohort}_rows.csv')
        for path in sorted((RESULTS/'predictions').glob('*.joblib')):
            algo,s=path.stem.split('_',1);saved=joblib.load(path);x=df[saved['columns']]
            raw=saved['model'].predict(x);bounded=bounded_predict(saved['model'],x)
            bound_rows.append(dict(cohort=cohort,model=algo,features=s,projection_fraction=float(np.mean(abs(raw-bounded)>1e-12)),
              raw_MAE=float(np.mean(abs(raw-df.y))),bounded_MAE=float(np.mean(abs(bounded-df.y))),
              median_bound_width=float((df.upper-df.lower).median()),mean_bound_width=float((df.upper-df.lower).mean())))
    pd.DataFrame(bound_rows).to_csv(RESULTS/'bound_projection_diagnostics.csv',index=False)
    print(result,flush=True)


if __name__=='__main__':main()
