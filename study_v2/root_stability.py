import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import pandas as pd
import numpy as np
import networkx as nx
from generators import FAMILIES,generate
from features import tda_components
from core import distances,stream_seed
HERE=Path(__file__).resolve().parent

def main():
    records=[]
    for fi,family in enumerate(FAMILIES):
        for i in range(2):
            g=generate(family,i+1,29000000+fi*100+i)
            parts=[(np.array(sorted(c)),list(g.subgraph(c).edges()),distances(g.subgraph(c),sorted(c))) for c in nx.connected_components(g)]
            scale=max(parts[0][2].max(),1)
            for rep in range(6):
                priorities=np.random.default_rng(stream_seed(29000000+fi*100+i,'sensitivity',rep)).random(len(g))
                for roots in (2,8,16,32):
                    a,e,ctrl,_=tda_components(parts,len(g),priorities,scale,roots)
                    records.append(dict(graph=f'{family}_{i}',family=family,rep=rep,roots=roots,
                                        **{f'root{j}':v for j,v in enumerate(a)},**{f'ecc{j}':v for j,v in enumerate(e)}))
            print('root stability',family,i,flush=True)
    d=pd.DataFrame(records);d.to_csv(HERE/'results/root_stability.csv',index=False)
    columns=[f'root{j}' for j in range(16)]
    between=d[d.roots==32].groupby('graph')[columns].mean().std();valid=between>1e-10
    table=[]
    for roots,group in d.groupby('roots'):
        sd=group.groupby('graph')[columns].std().mean()
        table.append(dict(roots=roots,normalized_SD_mean=float((sd[valid]/between[valid]).mean()),
                          normalized_SD_median=float((sd[valid]/between[valid]).median())))
    out=pd.DataFrame(table);out.to_csv(HERE/'results/root_stability_summary.csv',index=False);print(out.to_string(index=False))

if __name__=='__main__':main()
