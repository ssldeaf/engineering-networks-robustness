"""Fresh secondary cohort for the exact-expectation control-variate estimator."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,time,hashlib
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
import networkx as nx
from generators import generate,FAMILIES
from control_variate import prepare_control,joint_draws,cv_estimate
from core import mc_values,stream_seed
from bounds import graph_bounds
from data import HERE,RESULTS,INPUT

def plan():
    graphs=[]
    for fi,family in enumerate(FAMILIES):
        for i in range(4):
            seed=91000000+fi*10000+i*10;g=generate(family,i,stream_seed(seed,'graph_attempt',0))
            graphs.append(dict(graph=f'cv_{family}_{i:03d}',family=family,n=len(g),edges=list(g.edges()),seed=seed))
    for fi,family in enumerate(('PATH','STAR','TREE')):
        for i,n in enumerate((128,256,400,576)):
            seed=92000000+fi*10000+i*10
            g=nx.path_graph(n) if family=='PATH' else nx.star_graph(n-1) if family=='STAR' else nx.random_labeled_tree(n,seed=stream_seed(seed,'topology'))
            graphs.append(dict(graph=f'cv_{family}_{i:03d}',family=family,n=len(g),edges=list(g.edges()),seed=seed))
    path=INPUT/'control_graphs.json';path.write_text(json.dumps(graphs),encoding='utf-8')
    (RESULTS/'CONTROL_FREEZE.json').write_text(json.dumps(dict(graphs=len(graphs),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        protocol_sha256=hashlib.sha256((HERE/'CV_PROTOCOL.txt').read_bytes()).hexdigest(),
        code_sha256=hashlib.sha256((HERE/'control_variate.py').read_bytes()).hexdigest(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())),indent=2))
    return graphs

def one(g):
    n=g['n'];seed=g['seed'];e=np.asarray(g['edges'],dtype=np.int64)
    order=np.random.default_rng(stream_seed(seed,'prefix',0)).permutation(len(e));e=e[order[int(.2*len(e)):]]
    prepare_control(2,np.array([[0,1]],dtype=np.int64))
    start=time.process_time();chosen,known=prepare_control(n,e);setup=time.process_time()-start
    joint_draws(n,e,chosen,1,1);mc_values(n,e,1,1)
    reference=mc_values(n,e,65536,stream_seed(seed,'reference65536'));truth=float(reference.mean())
    correlation=joint_draws(n,e,chosen,2000,stream_seed(seed,'control_correlation'))
    variance=correlation[:,0].var(ddof=1)
    rho=float(np.corrcoef(correlation.T)[0,1]) if correlation[:,1].std()>1e-14 and correlation[:,0].std()>1e-14 else np.nan
    boundlo,boundhi,_=graph_bounds(n,e);rows=[]
    for rep in range(100):
        estimate_seed=stream_seed(seed,'estimation',rep)
        for budget in (16,32,64):
            start=time.process_time();point=float(mc_values(n,e,budget,estimate_seed).mean());cpu=time.process_time()-start
            rows.append(dict(graph=g['graph'],family=g['family'],rep=rep,method=f'MC{budget}',estimate=point,reference=truth,
                             cpu=cpu,setup_cpu=0.,beta=np.nan))
        start=time.process_time();point,beta=cv_estimate(n,e,chosen,known,16,32,stream_seed(seed,'pilot',rep),estimate_seed);cpu=time.process_time()-start
        rows.append(dict(graph=g['graph'],family=g['family'],rep=rep,method='CV16+32',estimate=point,reference=truth,
                         cpu=cpu,setup_cpu=setup,beta=beta))
    meta=dict(graph=g['graph'],family=g['family'],n=n,m=len(e),forest=bool(chosen.all()),known_control=known,
              reference=truth,reference_SE=reference.std(ddof=1)/np.sqrt(len(reference)),rho=rho,raw_variance=variance,
              control_empirical_mean=correlation[:,1].mean(),control_SE=correlation[:,1].std(ddof=1)/np.sqrt(len(correlation)),setup_cpu=setup,
              bound_low=boundlo,bound_high=boundhi)
    return rows,meta

def main():
    graphs=plan();records=[];meta=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for f in as_completed([pool.submit(one,g) for g in graphs]):
            a,b=f.result();records.extend(a);meta.append(b);print('control experiment',len(meta),'/',len(graphs),b['graph'],flush=True)
    pd.DataFrame(records).to_csv(RESULTS/'control_estimates.csv',index=False)
    pd.DataFrame(meta).to_csv(RESULTS/'control_metadata.csv',index=False)

if __name__=='__main__':main()
