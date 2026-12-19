"""Paired two-sample graph bootstrap with inner re-tuning, never across G0 copies."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from threadpoolctl import threadpool_limits
from fit_models_v2 import RESULTS,feature_sets,group_splits,learner,bounded_predict,bounded_score
from core import stream_seed
SETS=('F1','F2','F3','F4','T1','T2','T3','T4')

def bootstrap_task(rep):
    threadpool_limits(1);start=time.perf_counter()
    train=pd.read_csv(RESULTS/'development_rows.csv');test=pd.read_csv(RESULTS/'confirmation_rows.csv')
    rng=np.random.default_rng(stream_seed(80800000,'training_bootstrap',rep))
    groups=train[['graph','family']].drop_duplicates();sample=[]
    for family,g in groups.groupby('family'):sample.extend(rng.choice(g.graph,len(g),replace=True))
    # Each duplicate retains its ORIGINAL group id for inner CV.
    train=pd.concat([train[train.graph==g] for g in sample],ignore_index=True)
    tg=test[['graph','family']].drop_duplicates().reset_index(drop=True);take=[]
    for family,g in tg.groupby('family'):take.extend(rng.choice(g.index,len(g),replace=True))
    columns=feature_sets(train);inner=list(group_splits(train,3,20000+rep))
    prediction=np.empty((2,8,len(test)));parameters=[]
    for ai,algo in enumerate(('Ridge','HGB')):
        for si,s in enumerate(SETS):
            est,grid=learner(algo)
            fit=GridSearchCV(est,grid,cv=inner,scoring=bounded_score,n_jobs=1).fit(train[columns[s]],train.y)
            prediction[ai,si]=bounded_predict(fit.best_estimator_,test[columns[s]])
            parameters.append(dict(model=algo,features=s,parameters=fit.best_params_))
    return rep,prediction,np.asarray(take,dtype=np.int64),parameters,time.perf_counter()-start

def main():
    assert (RESULTS/'MODEL_LOCK.json').exists()
    dest=RESULTS/'bootstrap';dest.mkdir(exist_ok=True)
    tasks=[i for i in range(200) if not (dest/f'{i:03d}.npz').exists()]
    if 0 in tasks:
        rep,pred,take,params,elapsed=bootstrap_task(0)
        np.savez_compressed(dest/'000.npz',prediction=pred,test_graph_sample=take)
        (dest/'000.json').write_text(json.dumps(dict(parameters=params,seconds=elapsed),indent=2))
        print('bootstrap pilot 0 seconds',round(elapsed,2),flush=True);tasks.remove(0)
    with ProcessPoolExecutor(max_workers=8) as pool:
        for f in as_completed([pool.submit(bootstrap_task,i) for i in tasks]):
            rep,pred,take,params,elapsed=f.result()
            np.savez_compressed(dest/f'{rep:03d}.npz',prediction=pred,test_graph_sample=take)
            (dest/f'{rep:03d}.json').write_text(json.dumps(dict(parameters=params,seconds=elapsed),indent=2))
            print('bootstrap',rep,'seconds',round(elapsed,2),flush=True)

if __name__=='__main__':main()
