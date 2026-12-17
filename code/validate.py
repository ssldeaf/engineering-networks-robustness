"""Independent mixed-graph reachability checks and analytic counterexamples."""
from pathlib import Path
import json
import numpy as np
import networkx as nx
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order
from structural_demo import load
import boxscreen

ROOT=Path(__file__).resolve().parents[1]


def independently_lost(edges,directed,demand,sources,removed):
    g=nx.MultiDiGraph();g.add_nodes_from(range(len(demand)))
    for i,(u,v) in enumerate(edges):
        if i not in removed:
            g.add_edge(u,v)
            if not directed[i]:g.add_edge(v,u)
    reachable=set(sources)
    for s in sources:reachable |= nx.descendants(g,s)
    return sum(demand[i] for i in range(len(demand)) if i not in reachable)/sum(demand)


def main():
    snapshot_checks=0;coverings=0
    for path in sorted((ROOT/'data/struct_dir').glob('*.npz')):
        z,net,loss=load(path)
        for e in np.unique(np.linspace(0,len(z['pipes'])-1,min(8,len(z['pipes'])),dtype=int)):
            assert abs(loss([z['pipes'][e]])-z['phi'][e])<1e-10,path.name
            snapshot_checks+=1
        for r in (1,2,4,8):
            actual=boxscreen.memb(boxscreen.undirected_adj(net),r)
            def canonical(a):
                names={};return tuple(names.setdefault(int(x),len(names)) for x in a)
            assert canonical(actual)==canonical(z[f'box_r{r}']),path.name
            coverings+=1
            box=z[f'box_r{r}'];a,b=box[z['u']],box[z['v']]
            clean=np.ones(int(box.max())+1,bool);clean[box[z['source']]]=False
            candidates=np.flatnonzero(clean)
            if len(candidates):
                k=int(candidates[len(candidates)//2])
                closed=np.flatnonzero(z['active']&(a!=b)&((a==k)|(b==k)))
                assert abs(loss(closed)-z[f'iso_r{r}'][k])<1e-10,path.name
                snapshot_checks+=1

    rng=np.random.default_rng(20261217);small_checks=0
    for case in range(120):
        n=int(rng.integers(3,8));edges=[(i,j) for i in range(n) for j in range(i+1,n) if rng.random()<.45]
        if not edges:continue
        directions=rng.integers(0,2,len(edges)).astype(bool)
        demand=rng.integers(1,10,n).astype(float);sources={0};demand[0]=0
        baseline=independently_lost(edges,directions,demand,sources,set())
        for mask in range(1,2**n):
            K={i for i in range(n) if mask>>i&1}
            if K & sources:continue
            boundary={i for i,(u,v) in enumerate(edges) if (u in K)!=(v in K)}
            incident={i for i,(u,v) in enumerate(edges) if u in K or v in K}
            upper=independently_lost(edges,directions,demand,sources,boundary)-baseline
            for e in incident:
                value=independently_lost(edges,directions,demand,sources,{e})-baseline
                assert value<=upper+1e-12
                small_checks+=1
    # A cycle: all boundary single failures harmless, one internal failure critical.
    # Edges 0-1,0-2 are redundant entrances; 1-3 is a demand-bearing bridge.
    edges=[(0,1),(0,2),(1,2),(1,3)]
    d=[0,0,0,1];K={1,2,3};cut={0,1}
    assert independently_lost(edges,[False]*4,d,{0},{0})==0
    assert independently_lost(edges,[False]*4,d,{0},{1})==0
    assert independently_lost(edges,[False]*4,d,{0},{3})==1
    assert independently_lost(edges,[False]*4,d,{0},cut)==1
    # Removing a source-containing box can underestimate an internal failure.
    assert independently_lost([(0,1),(1,2),(2,3)],[False]*3,[0,0,1,1],{0},{1})==1
    assert independently_lost([(0,1),(1,2),(2,3)],[False]*3,[0,0,1,1],{0},{2})==.5
    result=dict(status='PASS',snapshot_reachability_checks=snapshot_checks,
                regenerated_coverings=coverings,mixed_graph_small_checks=small_checks,
                analytic_counterexamples=2,seed=20261217)
    (ROOT/'reproduce/results/INDEPENDENT_CHECKS.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
