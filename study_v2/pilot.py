import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import time,json
from pathlib import Path
import pandas as pd
import numpy as np
import networkx as nx
from features import state_features,ball_cover,exponent
from core import distances,covering
from generators import generate,FAMILIES,gasket,flower
HERE=Path(__file__).resolve().parent

def main():
    (HERE/'results').mkdir(exist_ok=True)
    costs=[]
    for fi,family in enumerate(FAMILIES):
        g=generate(family,1,19000000+fi)
        priority=np.random.default_rng(90000+fi).random(len(g));e=np.array(g.edges(),dtype=np.int64)
        c,f,t,timing,_=state_features(len(g),e,priority,roots=16)
        costs.append(dict(family=family,n=len(g),m=len(e),**timing,db=f['db']))
        print(costs[-1],flush=True)
    pd.DataFrame(costs).to_csv(HERE/'results/pilot_cost.csv',index=False)
    rows=[]
    for family in ('path','grid','flower','gasket'):
        for size in ([256,1024,4096] if family=='path' else [16,32,64] if family=='grid' else [4,5,6]):
            g=nx.path_graph(size) if family=='path' else nx.convert_node_labels_to_integers(nx.grid_2d_graph(size,size)) if family=='grid' else flower(size) if family=='flower' else gasket(size)
            d=distances(g,list(g));radii=np.array([1,2,3,4,6,8,12,16,24,32]);scales=2*radii+1
            for seed in range(3):
                priority=np.random.default_rng(seed).random(len(g))
                counts=np.array([ball_cover(d,r,priority) for r in radii]);slope,r2=exponent(scales,counts,d.max())
                rows.append(dict(family=family,size=size,n=len(g),seed=seed,db=slope,r2=r2))
            print('calibration',family,size,rows[-1],flush=True)
    pd.DataFrame(rows).to_csv(HERE/'results/pilot_calibration.csv',index=False)

if __name__=='__main__':main()
