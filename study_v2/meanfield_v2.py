"""Secondary degree-PGF baseline; assumes locally tree-like configuration-model structure."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
import networkx as nx
from scipy.optimize import brentq
from data import HERE,INPUT,RESULTS
from core import stream_seed,simple_graph

def giant(degrees,p):
    degrees=np.asarray(degrees,dtype=int)
    pk=np.bincount(degrees)/len(degrees);k=np.arange(len(pk));mean=float(np.dot(k,pk))
    if mean==0:return 0.
    excess=float(np.dot(k*(k-1),pk)/mean)
    if p*excess<=1:return 0.
    c1=(k[1:]*pk[1:])/mean
    # Deflate the known trivial root u=1 analytically. This avoids cancellation
    # when p is close to the percolation threshold; no failed solve becomes zero.
    tail=np.cumsum(c1[::-1])[::-1][1:]
    def fun(u):return 1-p*np.polynomial.polynomial.polyval(u,tail)
    if abs(fun(0))<1e-15:u=0.
    else:u=brentq(fun,0,1,xtol=1e-12)
    return max(0.,1-float(np.polynomial.polynomial.polyval(u,pk)))

def estimate(n,e,grid=129):
    m=len(e);g=simple_graph(n,e);physical=np.bincount(np.asarray(e).ravel(),minlength=n)
    probability=np.linspace(0,(m-1)/m,min(grid,m));pred=np.full(len(probability),1/n)
    for comp in nx.connected_components(g):
        if len(comp)<3:continue
        degrees=physical[list(comp)]
        if np.max(degrees)<2:continue
        fraction=np.array([giant(degrees,p) for p in probability])*len(comp)/n
        pred=np.maximum(pred,fraction)
    return float(np.interp(np.arange(m)/m,probability,pred).mean())

def one(g,label):
    n=g['n'];e=np.array(g['edges'],dtype=np.int64);out=[]
    for tr in range(2):
        order=np.random.default_rng(stream_seed(g['seed'],'prefix',tr)).permutation(len(e))
        for q in (.1,.2,.3):
            remaining=e[order[int(q*len(e)):]];start=time.perf_counter();v=estimate(n,remaining)
            out.append(dict(graph=g['graph'],trajectory=tr,q=q,meanfield=v,seconds=time.perf_counter()-start))
    return out

def main(label):
    if label!='development':assert (RESULTS/'MODEL_LOCK.json').exists()
    graphs=json.loads((INPUT/f'{label}_graphs.json').read_text());rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for f in as_completed([pool.submit(one,g,label) for g in graphs]):rows.extend(f.result())
    df=pd.DataFrame(rows);ref=pd.read_csv(RESULTS/f'{label}_rows.csv')
    df=df.merge(ref[['graph','trajectory','q','lower','upper']],on=['graph','trajectory','q'])
    df['meanfield_bounded']=np.clip(df.meanfield,df.lower,df.upper)
    df.to_csv(RESULTS/f'{label}_meanfield.csv',index=False);print('Mean-field',label,len(rows),flush=True)

if __name__=='__main__':
    import sys
    main(sys.argv[1])
