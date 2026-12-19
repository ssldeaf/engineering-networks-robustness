"""Four independent priority encodings on 32 confirmation graphs; no model refit."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
import joblib
from data import HERE,INPUT,RESULTS
from features import state_features
from core import stream_seed
from fit_models_v2 import bounded_predict

def one(g):
    n=g['n'];e=np.array(g['edges'],dtype=np.int64);rows=[]
    for rep in range(4):
        priority=np.random.default_rng(stream_seed(g['seed'],'priority_replication',rep)).random(n)
        cs=stream_seed(g['seed'],'covering');initial=state_features(n,e,priority,cover_seed=cs)
        c0,f0,t0,_,scale=initial
        def flat(c,f,t,prefix):return {prefix+k:v for block in (c,f,t) for k,v in block.items()}
        for tr in range(2):
            order=np.random.default_rng(stream_seed(g['seed'],'prefix',tr)).permutation(len(e));cache={0:initial}
            for q in (.1,.2,.3):
                k=int(q*len(e));steps=(k//3,2*k//3,k)
                for step in steps:
                    if step not in cache:cache[step]=state_features(n,e[order[step:]],priority,scale,cover_seed=cs)
                ck,fk,tk,_,_=cache[k]
                r=dict(graph=g['graph'],family=g['family'],trajectory=tr,q=q,q_actual=k/len(e),encoding=rep,n0=n)
                r.update(flat(c0,f0,t0,'i_'));r.update(flat(ck,fk,tk,'c_'))
                for h,step in enumerate(steps[:2]):
                    c,f,t,_,_=cache[step];r.update(flat(c,f,t,f'h{h}_'))
                rows.append(r)
    return rows

def main():
    assert (RESULTS/'confirmation_rows.csv').exists()
    graphs=[g for g in json.loads((INPUT/'confirmation_graphs.json').read_text()) if int(g['graph'].split('_')[-1])<4]
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for f in as_completed([pool.submit(one,g) for g in graphs]):rows.extend(f.result())
    df=pd.DataFrame(rows);ref=pd.read_csv(RESULTS/'confirmation_rows.csv')
    df=df.merge(ref[['graph','trajectory','q','y']],on=['graph','trajectory','q'])
    records=[]
    for file in (RESULTS/'predictions').glob('*.joblib'):
        data=joblib.load(file);algo,s=file.stem.split('_',1)
        r=df[['graph','family','trajectory','q','encoding','y']].copy()
        r['prediction']=bounded_predict(data['model'],df[data['columns']]);r['model']=algo;r['features']=s
        records.extend(r.to_dict('records'))
    pd.DataFrame(records).to_csv(RESULTS/'priority_sensitivity_predictions.csv',index=False)
    print('Priority sensitivity',len(graphs),'graphs;',len(df),'encoded states')

if __name__=='__main__':main()
