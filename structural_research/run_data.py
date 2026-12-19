"""Seeded cohort, observed prefixes, independent MC labels and feature tables."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse,json,time,hashlib,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
import networkx as nx
from core import generate,state_features,mc_values,stream_seed
HERE=Path(__file__).resolve().parent
RESULTS=HERE/'results'
INPUT=HERE/'inputs'
FAMILIES=('ER','RGG','WS','GRID')
DEPTHS=(.1,.2,.3)
SEED=202612050

def features_flat(c,f,t,prefix):
    return {prefix+name:value for dic in (c,f,t) for name,value in dic.items()}

def process_graph(item):
    gid,family,n,edge_list,seed,trajectories,reps=item[:7]
    encoding_offset=item[7] if len(item)>7 else 0
    begin=time.perf_counter()
    edges=np.asarray(edge_list,dtype=np.int64)
    m=len(edges)
    rng=np.random.default_rng(stream_seed(seed,'priorities',encoding_offset))
    marks=rng.random((2,n))
    covering_seed=stream_seed(seed,'covering',encoding_offset)
    initial=state_features(n,edges,marks,seed=covering_seed)
    c0,f0,t0,tt0,scale=initial
    rows=[];states=[]
    for tr in range(trajectories):
        order=np.random.default_rng(stream_seed(seed,'prefix',tr)).permutation(m)
        cache={0:initial}
        for qi,q in enumerate(DEPTHS):
            k=int(np.floor(q*m))
            steps=(k//3,2*k//3,k)
            for step in steps:
                if step not in cache:
                    cache[step]=state_features(n,edges[order[step:]],marks,scale,covering_seed)
            ck,fk,tk,timing,_=cache[k]
            remaining=edges[order[k:]]
            label_seed=stream_seed(seed,'label512',tr,qi)
            start=time.perf_counter()
            draws=mc_values(n,remaining,reps,label_seed)
            label_seconds=time.perf_counter()-start
            direct=mc_values(n,remaining,32,stream_seed(seed,'direct32',tr,qi))
            row=dict(graph=gid,family=family,trajectory=tr,q=q,q_actual=k/m,n0=n,m0=m,k=k,
                     y=draws.mean(),label_se=draws.std(ddof=1)/np.sqrt(reps),label_seconds=label_seconds,
                     mc1=direct[:1].mean(),mc8=direct[:8].mean(),mc32=direct.mean(),current_s=ck['s1'])
            row.update(features_flat(c0,f0,t0,'i_'));row.update(features_flat(ck,fk,tk,'c_'))
            for h,step in enumerate(steps[:2]):
                c,f,t,_,_=cache[step]
                row.update(features_flat(c,f,t,f'h{h}_'))
            rows.append(row)
        for step,(_,f,t,timing,_) in cache.items():
            states.append(dict(graph=gid,family=family,trajectory=tr,step=step,q=step/m,**timing,
                               db=f['db'],db_valid=f['db_valid'],ph_sum=sum(t.values())))
    return rows,states,dict(graph=gid,family=family,n=n,m=m,seconds=time.perf_counter()-begin,
                             fingerprint=nx.weisfeiler_lehman_graph_hash(nx.Graph(nx.from_edgelist(edges.tolist())),iterations=4))

def synthetic(count=60,pilot=False):
    jobs=[];graphs=[]
    for fi,family in enumerate(FAMILIES):
        for index in range(count):
            seed=(9000000 if pilot else SEED)+fi*10000+index*10
            g=generate(family,index,seed)
            gid=f'{family}_{index:03d}'
            edge_list=list(g.edges())
            graphs.append(dict(graph=gid,family=family,n=len(g),edges=edge_list,seed=seed))
            jobs.append((gid,family,len(g),edge_list,seed,1 if pilot else 2,64 if pilot else 512))
    return jobs,graphs

def run(jobs,label,graphs):
    RESULTS.mkdir(exist_ok=True);INPUT.mkdir(exist_ok=True)
    (INPUT/f'{label}_graphs.json').write_text(json.dumps(graphs),encoding='utf-8')
    rows=[];states=[];metadata=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(process_graph,j):j[0] for j in jobs}
        for f in as_completed(futures):
            a,b,c=f.result();rows.extend(a);states.extend(b);metadata.append(c)
            print(label,len(metadata),'/',len(jobs),c['graph'],round(c['seconds'],2),flush=True)
            if len(metadata)%8==0:
                pd.DataFrame(rows).to_csv(RESULTS/f'{label}_rows_partial.csv',index=False)
    pd.DataFrame(rows).sort_values(['graph','trajectory','q']).to_csv(RESULTS/f'{label}_rows.csv',index=False)
    pd.DataFrame(states).to_csv(RESULTS/f'{label}_states.csv',index=False)
    pd.DataFrame(metadata).sort_values('graph').to_csv(RESULTS/f'{label}_graphs.csv',index=False)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');ap.add_argument('--count',type=int,default=60)
    opt=ap.parse_args();jobs,graphs=synthetic(2 if opt.pilot else opt.count,opt.pilot)
    run(jobs,'pilot' if opt.pilot else 'synthetic',graphs)
