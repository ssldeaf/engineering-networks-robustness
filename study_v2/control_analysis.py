"""Secondary control-variate diagnostics on the fixed 44-case cohort."""
import json
import numpy as np
import pandas as pd
from data import RESULTS


def main():
    d=pd.read_csv(RESULTS/'control_estimates.csv');meta=pd.read_csv(RESULTS/'control_metadata.csv')
    assert len(meta)==44 and len(d)==44*100*4
    d['squared_error']=(d.estimate-d.reference)**2
    s=d.groupby(['graph','family','method']).agg(MSE=('squared_error','mean'),variance=('estimate','var'),
          mean=('estimate','mean'),reference=('reference','first'),mean_beta=('beta','mean')).reset_index()
    s['bias_vs_reference']=s['mean']-s.reference
    s.to_csv(RESULTS/'control_by_graph.csv',index=False)
    s.groupby(['family','method'])[['MSE','variance','bias_vs_reference']].mean().to_csv(RESULTS/'control_by_family.csv')
    rows=[];rng=np.random.default_rng(202612058)
    for (graph,family),z in d.groupby(['graph','family']):
        z=z.pivot(index='rep',columns='method',values='squared_error')
        item=meta[meta.graph==graph].iloc[0];deterministic=item.raw_variance<1e-28
        for baseline in ('MC16','MC32','MC64'):
            delta=(z[baseline]-z['CV16+32']).to_numpy();boot=delta[rng.choice(100,(5000,100),replace=True)].mean(axis=1)
            lo,hi=np.quantile(boot,[.025,.975])
            # Ratios against floating-point residue in deterministic cases are meaningless.
            ratio=np.nan if deterministic else z['CV16+32'].mean()/z[baseline].mean()
            rows.append(dict(graph=graph,family=family,baseline=baseline,delta_MSE=delta.mean(),low95=lo,high95=hi,
              MSE_ratio=ratio,deterministic_case=bool(deterministic),rho=item.rho,conditional_on_case_and_reference=True))
    pd.DataFrame(rows).to_csv(RESULTS/'control_conditional_contrasts.csv',index=False)
    note=dict(cases=44,general_family_graphs=32,explicit_tree_controls=12,repetitions=100,
      reference_orders=65536,reference_SE_max=float(meta.reference_SE.max()),
      exploratory=True,zero_variance_cases=int((meta.raw_variance<1e-28).sum()),
      timing_note='Per-call process_time has insufficient resolution on this Windows host; these raw CPU times must not be used for speed comparisons. Quiet perf_counter batch timings are separate.',
      uncertainty_note='Per-case intervals resample paired simulation repetitions, conditional on the fixed graph and the shared finite reference. They are descriptive and unadjusted, not population-level evidence.')
    (RESULTS/'CONTROL_DIAGNOSTICS.json').write_text(json.dumps(note,indent=2))
    print(note,flush=True)


if __name__=='__main__':main()
