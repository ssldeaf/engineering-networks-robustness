"""Development-only nested fits and immutable lock before confirmation access."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import re,json,time,hashlib
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GridSearchCV,StratifiedKFold,LeaveOneGroupOut
from threadpoolctl import threadpool_limits
from data import HERE,RESULTS,INPUT
PRIMARY=(('F1','F2'),('F3','F4'),('T1','T2'),('T3','T4'))

def feature_sets(df):
    keys=[x[2:] for x in df if x.startswith('c_')]
    t=[x for x in keys if re.fullmatch(r'(?:root|ecc)\d+',x)]
    f=[x for x in keys if x.startswith(('ball','color')) or x in ('db','db_valid')]
    c=[x for x in keys if x not in t and x not in f]
    def names(kind,prefixes):return [p+x for p in prefixes for x in kind]
    base=['q_actual']+names(c,['i_','c_']);hc=names(c,['h0_','h1_'])
    fi,fc,fh=names(f,['i_']),names(f,['c_']),names(f,['h0_','h1_'])
    ti,tc,th=names(t,['i_']),names(t,['c_']),names(t,['h0_','h1_'])
    scalar=[x for x in f if x in ('db','db_valid','color_db','color_valid')]
    profile=[x for x in f if x not in scalar]
    return dict(A0=base,C_H=base+hc,F1=base+fi,F2=base+fi+fc,F3=base+fi+fc+hc,F4=base+fi+fc+hc+fh,
                T1=base+ti,T2=base+ti+tc,T3=base+ti+tc+hc,T4=base+ti+tc+hc+th,
                J0=base+fi+fc+ti+tc+hc,J1=base+fi+fc+ti+tc+hc+fh+th,
                D2=base+names(scalar,['i_','c_']),B2=base+names(profile,['i_','c_']),
                ROOT=base+names([x for x in t if x.startswith('root')],['i_','c_']),
                ECC=base+names([x for x in t if x.startswith('ecc')],['i_','c_']))

def learner(algo):
    if algo=='Ridge':return make_pipeline(SimpleImputer(keep_empty_features=True),StandardScaler(),Ridge()),{'ridge__alpha':[.1,10,1000,100000]}
    return make_pipeline(SimpleImputer(keep_empty_features=True),HistGradientBoostingRegressor(max_iter=100,learning_rate=.05,
            min_samples_leaf=20,l2_regularization=1,early_stopping=False,random_state=151)),{'histgradientboostingregressor__max_leaf_nodes':[7,15,31]}

def bounded_predict(estimator,X):return np.clip(estimator.predict(X),X.c_bound_low.to_numpy(),X.c_bound_high.to_numpy())
def bounded_score(estimator,X,y):return -float(np.mean(abs(np.asarray(y)-bounded_predict(estimator,X))))

def group_splits(df,n_splits,seed):
    graph=df[['graph','family']].drop_duplicates().sort_values('graph')
    for a,b in StratifiedKFold(n_splits,shuffle=True,random_state=seed).split(graph.graph,graph.family):
        ga=set(graph.graph.iloc[a]);gb=set(graph.graph.iloc[b])
        train=np.flatnonzero(df.graph.isin(ga));test=np.flatnonzero(df.graph.isin(gb))
        assert not set(df.graph.iloc[train])&set(df.graph.iloc[test])
        yield train,test

def outer_splits(df):
    for repeat in range(3):
        for fold,(a,b) in enumerate(group_splits(df,5,9010+repeat)):yield 'CV',repeat,fold,a,b
    for fold,family in enumerate(sorted(df.family.unique())):
        yield 'LFO',0,fold,np.flatnonzero(df.family!=family),np.flatnonzero(df.family==family)

def fit_task(task):
    threadpool_limits(1);algo,features=task
    df=pd.read_csv(RESULTS/'development_rows.csv');columns=feature_sets(df)[features]
    X=df[columns];y=df.y.to_numpy();records=[];tuning=[];started=time.perf_counter()
    for mode,repeat,fold,tr,te in outer_splits(df):
        sub=df.iloc[tr].reset_index(drop=True)
        inner=list(LeaveOneGroupOut().split(sub,groups=sub.family)) if mode=='LFO' else list(group_splits(sub,3,9450+repeat*10+fold))
        estimator,param=learner(algo)
        search=GridSearchCV(estimator,param,cv=inner,scoring=bounded_score,n_jobs=1).fit(X.iloc[tr],y[tr])
        prediction=bounded_predict(search.best_estimator_,X.iloc[te])
        r=df.iloc[te][['graph','family','trajectory','q','y','n0']].copy()
        r['row']=te;r['mode']=mode;r['repeat']=repeat;r['fold']=fold;r['model']=algo;r['features']=features;r['prediction']=prediction
        records.extend(r.to_dict('records'))
        tuning.append(dict(mode=mode,repeat=repeat,fold=fold,parameters=search.best_params_,inner_MAE=-search.best_score_))
    estimator,param=learner(algo)
    search=GridSearchCV(estimator,param,cv=list(group_splits(df,5,9750)),scoring=bounded_score,n_jobs=1).fit(X,y)
    dest=RESULTS/'predictions';dest.mkdir(exist_ok=True)
    pd.DataFrame(records).to_csv(dest/f'{algo}_{features}_development.csv',index=False)
    tuning.append(dict(mode='FINAL',parameters=search.best_params_,inner_MAE=-search.best_score_))
    (dest/f'{algo}_{features}_tuning.json').write_text(json.dumps(tuning,indent=2),encoding='utf-8')
    joblib.dump(dict(model=search.best_estimator_,columns=columns),dest/f'{algo}_{features}.joblib')
    return dict(model=algo,features=features,n_features=len(columns),seconds=time.perf_counter()-started)

def freeze():
    paths=list(HERE.glob('*.py'))+[HERE/'PROTOCOL.txt']+list(INPUT.glob('*_graphs.json'))
    record=dict(sha256={str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    (RESULTS/'PRE_FIT_FREEZE.json').write_text(json.dumps(record,indent=2))

def lock():
    paths=list((RESULTS/'predictions').glob('*.joblib'))
    assert len(paths)==32
    margins={}
    for algo in ('Ridge','HGB'):
        p=pd.read_csv(RESULTS/f'predictions/{algo}_A0_development.csv');p=p[p['mode']=='CV'];p['ae']=abs(p.y-p.prediction)
        margins[algo]=.1*float(p.groupby('graph').ae.mean().mean())
    record=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),operational_margin=margins,
        models={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in INPUT.glob('*_graphs.json')})
    (RESULTS/'MODEL_LOCK.json').write_text(json.dumps(record,indent=2))

def main():
    assert not (RESULTS/'confirmation_rows.csv').exists(),'Do not fit after opening confirmation'
    df=pd.read_csv(RESULTS/'development_rows.csv')
    (RESULTS/'FEATURE_SETS.json').write_text(json.dumps(feature_sets(df),indent=2))
    freeze();done=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(fit_task,(a,s)) for a in ('Ridge','HGB') for s in feature_sets(df)]
        for f in as_completed(futures):
            row=f.result();done.append(row);pd.DataFrame(done).to_csv(RESULTS/'model_cost.csv',index=False);print(row,flush=True)
    lock();print('MODELS LOCKED. Confirmation may now be opened.',flush=True)

if __name__=='__main__':main()
