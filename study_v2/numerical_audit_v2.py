"""Independent 16384-order reference on 32 prospectively ID-selected confirmation G0."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
from data import HERE,INPUT,RESULTS
from core import mc_values,stream_seed

def one(g):
    n=g['n'];e=np.array(g['edges'],dtype=np.int64);out=[]
    for tr in range(2):
        order=np.random.default_rng(stream_seed(g['seed'],'prefix',tr)).permutation(len(e))
        for qi,q in enumerate((.1,.2,.3)):
            z=mc_values(n,e[order[int(q*len(e)):]],16384,stream_seed(g['seed'],'audit16384',tr,qi))
            out.append(dict(graph=g['graph'],trajectory=tr,q=q,y16384=z.mean(),se16384=z.std(ddof=1)/np.sqrt(len(z))))
    return out

if __name__=='__main__':
    assert (RESULTS/'confirmation_rows.csv').exists()
    graphs=[g for g in json.loads((INPUT/'confirmation_graphs.json').read_text()) if int(g['graph'].split('_')[-1])<4]
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for f in as_completed([pool.submit(one,g) for g in graphs]):rows.extend(f.result())
    out=pd.DataFrame(rows);out.to_csv(RESULTS/'confirmation_numerical_audit.csv',index=False)
    print('Independent reference audit',len(graphs),'graphs',len(out),'states')
