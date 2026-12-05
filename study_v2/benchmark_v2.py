"""Quiet end-to-end stage accounting, with initial features cached explicitly."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,time,platform
import numpy as np
import pandas as pd
import joblib
from data import HERE,INPUT,RESULTS
from features import state_features
from core import mc_values,stream_seed
from meanfield_v2 import estimate
from fit_models_v2 import bounded_predict,feature_sets

def main():
    assert len(list((RESULTS/'bootstrap').glob('*.npz')))==200
    assert len(list((RESULTS/'bootstrap').glob('*.json')))==200
    for label in ('development','confirmation','large','external'):assert (RESULTS/f'{label}_meanfield.csv').exists()
    assert (RESULTS/'priority_sensitivity_predictions.csv').exists()
    ref=pd.read_csv(RESULTS/'confirmation_rows.csv')
    graphs=[g for g in json.loads((INPUT/'confirmation_graphs.json').read_text()) if int(g['graph'].split('_')[-1])<4]
    stages=[];queries=[]
    for g in graphs:
        n=g['n'];e=np.array(g['edges'],dtype=np.int64);m=len(e);k=int(.2*m)
        order=np.random.default_rng(stream_seed(g['seed'],'prefix',0)).permutation(m)
        priority=np.random.default_rng(stream_seed(g['seed'],'priorities')).random(n)
        cover_seed=stream_seed(g['seed'],'covering');scale=ref[ref.graph==g['graph']].i_diameter.iloc[0]
        for prefix,step in [('h0_',k//3),('h1_',2*k//3),('c_',k)]:
            remaining=e[order[step:]]
            state_features(n,remaining,priority,scale,cover_seed=cover_seed)
            samples=[]
            for rep in range(3):samples.append(state_features(n,remaining,priority,scale,cover_seed=cover_seed)[3])
            for block in ('c','f','t'):
                stages.append(dict(graph=g['graph'],family=g['family'],prefix=prefix,stage=block,budget=0,
                                   seconds=np.median([s[block] for s in samples])))
        remaining=e[order[k:]]
        for budget in (1,8,32,1024,4096):
            mc_values(n,remaining,budget,stream_seed(g['seed'],'benchmark_warm',budget));seconds=[]
            for rep in range(7):
                start=time.perf_counter();mc_values(n,remaining,budget,stream_seed(g['seed'],'benchmark',budget,rep));seconds.append(time.perf_counter()-start)
            stages.append(dict(graph=g['graph'],family=g['family'],prefix='c_',stage='MC',budget=budget,seconds=np.median(seconds)))
        estimate(n,remaining);seconds=[]
        for rep in range(3):
            start=time.perf_counter();estimate(n,remaining);seconds.append(time.perf_counter()-start)
        stages.append(dict(graph=g['graph'],family=g['family'],prefix='c_',stage='MF',budget=129,seconds=np.median(seconds)))
        print('quiet benchmark',g['graph'],flush=True)
    table=pd.DataFrame(stages);table.to_csv(RESULTS/'sequential_benchmark.csv',index=False)
    timings=table[table.stage.isin(['c','f','t'])].set_index(['graph','prefix','stage']).seconds
    sets=feature_sets(ref)
    for path in (RESULTS/'predictions').glob('*.joblib'):
        algo,s=path.stem.split('_',1);d=joblib.load(path);cols=d['columns']
        bounded_predict(d['model'],ref[cols]);batch=[]
        for rep in range(5):
            started=time.perf_counter();bounded_predict(d['model'],ref[cols]);batch.append((time.perf_counter()-started)/len(ref))
        for g in graphs:
            x=ref[(ref.graph==g['graph'])&(ref.trajectory==0)&(ref.q==.2)][cols]
            bounded_predict(d['model'],x);single=[]
            for rep in range(5):
                start=time.perf_counter();bounded_predict(d['model'],x);single.append(time.perf_counter()-start)
            required=[]
            for prefix in ('c_','h0_','h1_'):
                names=[z[len(prefix):] for z in cols if z.startswith(prefix)]
                if not names:continue
                required.append((prefix,'c'))
                if any(z.startswith(('ball','color')) or z in ('db','db_valid') for z in names):required.append((prefix,'f'))
                if any(z.startswith('root') or (z.startswith('ecc') and z!='ecc_constant') for z in names):required.append((prefix,'t'))
            cold=sum(timings.loc[(g['graph'],p,b)] for p,b in set(required))
            marginal=sum(timings.loc[(g['graph'],p,b)] for p,b in set(required) if p=='c_')
            queries.append(dict(graph=g['graph'],model=algo,features=s,cold_history_seconds=cold+np.median(single),
                                cached_history_seconds=marginal+np.median(single),predict_single_seconds=np.median(single),predict_batch_per_row_seconds=np.median(batch)))
    pd.DataFrame(queries).to_csv(RESULTS/'query_cost.csv',index=False)
    (RESULTS/'benchmark_environment.json').write_text(json.dumps(dict(processor=platform.processor(),platform=platform.platform(),graphs=32,
        q=.2,trajectory=0,threads=1,initial_features_cached=True,IO_JIT_excluded=True,
        history_modes=['raw_history_recomputed','history_features_already_cached'],
        accounting='Sums measured required extraction stages plus observed prediction call; this favors a selectively optimized ML implementation. The generic state_features function itself extracts all blocks.',
        subset_PH_cost='Conservative complete two-filtration extraction; ROOT/ECC not separately optimized'),indent=2))

if __name__=='__main__':main()
