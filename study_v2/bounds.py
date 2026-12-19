"""Deterministic finite-horizon bounds, independent of fitted models."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'structural_research'))
import numpy as np
import networkx as nx
from core import distances

def graph_bounds(n,edges,component_distances=None):
    m=len(edges)
    if n<1 or m<1:raise ValueError('Undefined zero-horizon target')
    if component_distances is None:
        g=nx.Graph();g.add_nodes_from(range(n));g.add_edges_from(np.asarray(edges).tolist())
        component_distances=[distances(g.subgraph(c),sorted(c)) for c in nx.connected_components(g)]
    pairs=0.;shifted=0.;largest=1
    for d in component_distances:
        size=len(d);largest=max(largest,size)
        a=d[np.triu_indices(size,1)]
        pairs+=len(a);shifted+=np.sum(1/(a+1))
    lower=1/n+2*((m+1)*shifted-pairs)/(n*n*m)
    a=min(m,largest)
    upper=(a*(a+1)/2+(m-a)*largest)/(m*n)
    return float(lower),float(upper),float(shifted*2/max(n*(n-1),1))

def pair_survival_mean(m,d):return (m-d)/(m*(d+1))
