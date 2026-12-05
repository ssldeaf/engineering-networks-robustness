"""Development first; sealed confirmation labels are generated only after model lock."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
import networkx as nx
from features import state_features
from generators import generate,FAMILIES
from core import mc_values,stream_seed
HERE=Path(__file__).resolve().parent
RESULTS=HERE/'results';INPUT=HERE/'inputs'
DEPTHS=(.1,.2,.3)

def plan_cohort(label,count,large=False):
    namespace={'development':41000000,'confirmation':51000000,'large':61000000}[label]
    graphs=[]
    for fi,family in enumerate(FAMILIES):
        for i in range(count):
            seed=namespace+fi*10000+i*10
            for attempt in range(100):
                g=generate(family,i,stream_seed(seed,'graph_attempt',attempt),large)
                if not large or len(g)>800:break
            else:raise RuntimeError('strict-size generation failed')
            assert large or len(g)<=800,(family,len(g))
            graphs.append(dict(graph=f'{label}_{family}_{i:03d}',family=family,n=len(g),edges=list(g.edges()),seed=seed,tier=i%3,large=large,attempt=attempt))
    return graphs

def process_graph(d,label):
    start=time.perf_counter();n=d['n'];e=np.array(d['edges'],dtype=np.int64);m=len(e);seed=d['seed']
    priority=np.random.default_rng(stream_seed(seed,'priorities')).random(n)
    covering_seed=stream_seed(seed,'covering')
    initial=state_features(n,e,priority,cover_seed=covering_seed)
    c0,f0,t0,_,scale=initial;rows=[];states=[]
    def flat(c,f,t,prefix):return {prefix+k:v for block in (c,f,t) for k,v in block.items()}
    repetitions=1024 if label=='development' else 4096
    for tr in range(2):
        order=np.random.default_rng(stream_seed(seed,'prefix',tr)).permutation(m);cache={0:initial}
        for qi,q in enumerate(DEPTHS):
            k=int(q*m);steps=(k//3,2*k//3,k)
            for step in steps:
                if step not in cache:cache[step]=state_features(n,e[order[step:]],priority,scale,cover_seed=covering_seed)
            ck,fk,tk,_,_=cache[k];remaining=e[order[k:]]
            y=mc_values(n,remaining,repetitions,stream_seed(seed,'reference',tr,qi))
            direct=mc_values(n,remaining,32,stream_seed(seed,'direct',tr,qi))
            row=dict(graph=d['graph'],family=d['family'],trajectory=tr,q=q,q_actual=k/m,n0=n,m0=m,k=k,tier=d.get('tier',-1),
                     y=y.mean(),label_se=y.std(ddof=1)/np.sqrt(repetitions),mc1=direct[0],mc8=direct[:8].mean(),mc32=direct.mean(),
                     current_s=ck['s1'],lower=ck['bound_low'],upper=ck['bound_high'])
            row.update(flat(c0,f0,t0,'i_'));row.update(flat(ck,fk,tk,'c_'))
            for j,step in enumerate(steps[:2]):
                c,f,t,_,_=cache[step];row.update(flat(c,f,t,f'h{j}_'))
            rows.append(row)
        for step,(_,f,_,timing,_) in cache.items():states.append(dict(graph=d['graph'],family=d['family'],trajectory=tr,step=step,q=step/m,**timing,db_color=f['color_db'],db_ball=f['db']))
    return rows,states,dict(graph=d['graph'],family=d['family'],n=n,m=m,seconds=time.perf_counter()-start)

def run_cohort(label):
    if label in ('confirmation','large') and not (RESULTS/'MODEL_LOCK.json').exists():raise RuntimeError('sealed cohort: lock models first')
    graphs=json.loads((INPUT/f'{label}_graphs.json').read_text(encoding='utf-8'));rows=[];states=[];metadata=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for f in as_completed([pool.submit(process_graph,g,label) for g in graphs]):
            a,b,c=f.result();rows.extend(a);states.extend(b);metadata.append(c)
            print(label,len(metadata),'/',len(graphs),c['graph'],round(c['seconds'],2),flush=True)
    pd.DataFrame(rows).sort_values(['graph','trajectory','q']).to_csv(RESULTS/f'{label}_rows.csv',index=False)
    pd.DataFrame(states).to_csv(RESULTS/f'{label}_states.csv',index=False)
    pd.DataFrame(metadata).to_csv(RESULTS/f'{label}_graphs.csv',index=False)

def plan():
    INPUT.mkdir(exist_ok=True);RESULTS.mkdir(exist_ok=True)
    for label,count,large in [('development',60,False),('confirmation',24,False),('large',9,True)]:
        graphs=plan_cohort(label,count,large)
        p=INPUT/f'{label}_graphs.json';p.write_text(json.dumps(graphs),encoding='utf-8')
        print('planned',label,len(graphs),'n',min(g['n'] for g in graphs),max(g['n'] for g in graphs),'SHA256',hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['plan','development','confirmation','large','external']);opt=ap.parse_args()
    if opt.stage=='plan':plan()
    else:run_cohort(opt.stage)
