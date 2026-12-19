"""Finite-size/method diagnostics on known deterministic and bounded-subdivision graphs."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import pandas as pd
import numpy as np
import networkx as nx
from features import ball_cover,exponent
from core import distances,covering,stream_seed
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
                counts,db,r2=covering(d,seed,orders=32)
                radii=np.array([1,2,3,4,6,8,12,16,24,32]);scales=2*radii+1
                priority=np.random.default_rng(seed).random(len(g));b=np.array([ball_cover(d,r,priority) for r in radii])
                bd,br2=exponent(scales,b,d.max())
                # Ungated slope records whether a known self-similar control is rejected by R2.
                mask=(scales<=d.max()/3)&(b>=4)
                descriptive=-np.polyfit(np.log(scales[mask]),np.log(b[mask]),1)[0] if mask.sum()>=4 else np.nan
                rows.append(dict(family=family,size=size,n=len(g),seed=seed,diameter=d.max(),color_db=db,color_R2=r2,
                                 ball_db=bd,ball_R2=br2,ball_descriptive=descriptive,
                                 **{f'NB{ell}':v for ell,v in zip((2,3,4,6,8,12),counts)},
                                 **{f'ball{r}':v for r,v in zip(radii,b)}))
            print('multiscale calibration',family,size,len(g),flush=True)
    pd.DataFrame(rows).to_csv(HERE/'results/multiscale_calibration.csv',index=False)

if __name__=='__main__':main()
