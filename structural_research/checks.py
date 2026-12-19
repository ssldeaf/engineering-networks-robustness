"""Precision, finite-size and stochastic-feature checks, independent of fit results."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import json,hashlib,time,platform,sys,itertools
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from core import state_features,mc_values,covering,distances,stream_seed
from run_data import HERE,RESULTS,INPUT,SEED

def flower(generation):
    g=nx.cycle_graph(4)
    for _ in range(generation-1):
        h=nx.Graph();h.add_nodes_from(g);next_node=len(g)
        for u,v in g.edges:
            a,b=next_node,next_node+1;next_node+=2
            h.add_edges_from([(u,a),(a,v),(u,b),(b,v)])
        g=h
    return g

def dedup():
    allgraphs=[];collisions=[]
    for label in ('synthetic','external'):
        for d in json.loads((INPUT/f'{label}_graphs.json').read_text(encoding='utf-8')):
            g=nx.MultiGraph();g.add_nodes_from(range(d['n']));g.add_edges_from(d['edges'])
            fingerprint=(d['n'],g.number_of_edges(),nx.weisfeiler_lehman_graph_hash(nx.Graph(g),iterations=4))
            for old,oldg,oldfp in allgraphs:
                if fingerprint==oldfp and nx.is_isomorphic(g,oldg):collisions.append((old,d['graph']))
            allgraphs.append((d['graph'],g,fingerprint))
    (RESULTS/'duplicate_check.json').write_text(json.dumps(dict(graphs=len(allgraphs),isomorphic_pairs=collisions),indent=2))
    if collisions:raise RuntimeError(('Isomorphic groups must be merged before fit',collisions))

def precision():
    df=pd.read_csv(RESULTS/'synthetic_rows.csv');rows=[];cost=[]
    graphs=json.loads((INPUT/'synthetic_graphs.json').read_text())
    for d in graphs:
        index=int(d['graph'].split('_')[-1])
        if index>=8:continue
        n=d['n'];e=np.array(d['edges'],dtype=np.int64);seed=d['seed']
        for tr in range(2):
            order=np.random.default_rng(stream_seed(seed,'prefix',tr)).permutation(len(e))
            for q in (.1,.2,.3):
                k=int(q*len(e));start=time.perf_counter()
                values=mc_values(n,e[order[k:]],4096,stream_seed(seed,'precision4096',tr,int(10*q)))
                old=df[(df.graph==d['graph'])&(df.trajectory==tr)&(df.q==q)].iloc[0]
                rows.append(dict(graph=d['graph'],family=d['family'],trajectory=tr,q=q,y512=old.y,
                                 y4096=values.mean(),se4096=values.std(ddof=1)/np.sqrt(len(values)),
                                 se512=old.label_se,seconds=time.perf_counter()-start))
                if tr==0:
                    for budget in (1,8,32,512):
                        measurements=[]
                        for repeat in range(5):
                            start=time.perf_counter()
                            mc_values(n,e[order[k:]],budget,stream_seed(seed,'cost',repeat,budget))
                            measurements.append(time.perf_counter()-start)
                        cost.append(dict(graph=d['graph'],q=q,budget=budget,seconds=np.median(measurements)))
    pd.DataFrame(rows).to_csv(RESULTS/'label_precision.csv',index=False)
    pd.DataFrame(cost).to_csv(RESULTS/'direct_cost.csv',index=False)

def calibration():
    rows=[]
    for family in ('path','cycle','grid','flower','ER'):
        sizes=(64,128,256,512,1024) if family in ('path','cycle','ER') else ((8,12,16,24,32) if family=='grid' else (2,3,4,5))
        for size in sizes:
            if family=='path':g=nx.path_graph(size)
            elif family=='cycle':g=nx.cycle_graph(size)
            elif family=='grid':g=nx.convert_node_labels_to_integers(nx.grid_2d_graph(size,size))
            elif family=='flower':g=flower(size)
            else:
                g=nx.fast_gnp_random_graph(size,6/(size-1),seed=6000+size)
                g=g.subgraph(max(nx.connected_components(g),key=len)).copy()
            d=distances(g,list(g))
            for seed in range(5):
                counts,db,r2=covering(d,seed,orders=32)
                rows.append(dict(family=family,size=size,n=len(g),seed=seed,diameter=d.max(),db=db,r2=r2,
                                 **{f'NB{ell}':v for ell,v in zip((2,3,4,6,8,12),counts)}))
    pd.DataFrame(rows).to_csv(RESULTS/'box_calibration.csv',index=False)
    graphs=json.loads((INPUT/'synthetic_graphs.json').read_text());rows=[]
    for d in graphs:
        if int(d['graph'].split('_')[-1])>=4:continue
        marks=np.random.default_rng(stream_seed(d['seed'],'priorities',0)).random((2,d['n']))
        edges=np.array(d['edges'],dtype=np.int64)
        c0,f0,t0,_,scale=state_features(d['n'],edges,marks,seed=stream_seed(d['seed'],'covering',0))
        for alternative in range(5):
            marks2=np.random.default_rng(stream_seed(d['seed'],'stability',alternative)).random((2,d['n']))
            c,f,t,_,_=state_features(d['n'],edges,marks2,scale,seed=stream_seed(d['seed'],'stability_cover',alternative),orders=32)
            rows.append(dict(graph=d['graph'],family=d['family'],alternative=alternative,db8=f0['db'],db32=f['db'],
                             nb_rmse=float(np.sqrt(np.mean([(f[x]-f0[x])**2 for x in f if x.startswith('nb')]))),
                             ph_rmse=float(np.sqrt(np.mean([(t[x]-t0[x])**2 for x in t])))))
    pd.DataFrame(rows).to_csv(RESULTS/'feature_stability.csv',index=False)

def freeze():
    files=list(HERE.glob('*.py'))+[HERE/'PROTOCOL.txt',INPUT/'EXTERNAL_SOURCES.json']
    record=dict(python=sys.version,platform=platform.platform(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                sha256={str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (RESULTS/'PRE_FIT_MANIFEST.json').write_text(json.dumps(record,indent=2),encoding='utf-8')

def seed_audit():
    seen={};collisions=[]
    for label in ('synthetic','external'):
        for g in json.loads((INPUT/f'{label}_graphs.json').read_text(encoding='utf-8')):
            seed=g['seed']
            keys=[('priorities',0),('covering',0),('priorities',600000),('covering',600000)]
            keys += [('prefix',tr) for tr in range(2)]
            keys += [(purpose,tr,q) for purpose in ('label512','direct32','evaluation4096') for tr in range(2) for q in range(3)]
            for key in keys:
                value=stream_seed(seed,*key);identity=(g['graph'],*key)
                if value in seen:collisions.append((seen[value],identity))
                seen[value]=identity
    (RESULTS/'SEED_STREAM_AUDIT.json').write_text(json.dumps(dict(unique_seeds=len(seen),collisions=collisions),indent=2))
    assert not collisions,collisions

if __name__=='__main__':
    if '--freeze' in sys.argv:dedup();seed_audit();freeze()
    else:precision();calibration()
