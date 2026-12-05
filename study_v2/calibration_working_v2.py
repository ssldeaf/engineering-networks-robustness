"""Exactly the working 8-color-order / 4-ball-tie-order covering settings."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from features import ball_cover,exponent,RADII
from core import covering,distances,stream_seed
from generators import flower,gasket,subdivide
HERE=Path(__file__).resolve().parent

def main():
    rows=[]
    for family in ('path','grid','flower','gasket','flower_subdiv','gasket_subdiv','ER'):
        sizes=[128,512,2048] if family in ('path','ER') else [16,32,64] if family=='grid' else [4,5,6]
        for size in sizes:
            if family=='path':g=nx.path_graph(size)
            elif family=='grid':g=nx.convert_node_labels_to_integers(nx.grid_2d_graph(size,size))
            elif family=='ER':
                g=nx.fast_gnp_random_graph(size,6/(size-1),seed=stream_seed(size,'calibration_ER'));g=g.subgraph(max(nx.connected_components(g),key=len)).copy()
            else:
                g=flower(size) if family.startswith('flower') else gasket(size)
                if family.endswith('_subdiv'):g=subdivide(g,.3,np.random.default_rng(stream_seed(size,'calibration_subdivision')))
            d=distances(g,list(g))
            for seed in range(3):
                counts,db,r2=covering(d,seed,orders=8)
                rng=np.random.default_rng(seed);ties=[rng.random(len(g)) for _ in range(4)]
                balls=np.array([min(ball_cover(d,r,priority) for priority in ties) for r in RADII])
                bd,br2=exponent(2*np.array(RADII)+1,balls,d.max())
                rows.append(dict(family=family,size=size,n=len(g),seed=seed,diameter=d.max(),color_db=db,color_R2=r2,
                                 ball_db=bd,ball_R2=br2,**{f'NB{ell}':v for ell,v in zip((2,3,4,6,8,12),counts)},
                                 **{f'ball{r}':v for r,v in zip(RADII,balls)}))
            print('working-cover calibration',family,size,flush=True)
    pd.DataFrame(rows).to_csv(HERE/'results/working_cover_calibration.csv',index=False)

if __name__=='__main__':main()
