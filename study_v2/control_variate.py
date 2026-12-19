"""Independent-pilot control variate using exact spanning-forest pair moment."""
import sys,time
from pathlib import Path
import numpy as np
import networkx as nx
from numba import njit
from bounds import graph_bounds
from core import simple_graph

def prepare_control(n,edges):
    edges=np.asarray(edges,dtype=np.int64);g=simple_graph(n,edges)
    first={}
    for i,(u,v) in enumerate(edges):
        if u!=v:first.setdefault(tuple(sorted((int(u),int(v)))),i)
    selected=np.zeros(len(edges),dtype=np.bool_);forest=[]
    for comp in nx.connected_components(g):
        root=min(comp,key=lambda v:(-g.degree(v),v))
        for u,v in nx.bfs_edges(g.subgraph(comp),root):
            i=first[tuple(sorted((u,v)))];selected[i]=True;forest.append((u,v))
    # m is the count of ALL eligible edges, while distances are in the chosen
    # spanning forest. Nonforest deletions are no-ops for the control process.
    fg=simple_graph(n,np.array(forest,dtype=np.int64).reshape(-1,2))
    from core import distances
    ds=[distances(fg.subgraph(c),sorted(c)) for c in nx.connected_components(fg)]
    known,_,_=graph_bounds(n,edges,ds)
    return selected,known

@njit(cache=True)
def joint_one(n,edges,selected,permutation):
    m=len(edges);p=np.arange(n);s=np.ones(n,dtype=np.int64)
    pf=np.arange(n);sf=np.ones(n,dtype=np.int64);largest=1;square=n
    total_y=1/n;total_z=1/n;all_forest=np.all(selected)
    for j in range(m-1,-1,-1):
        edge=permutation[j];a,b=edges[edge]
        while p[a]!=a:p[a]=p[p[a]];a=p[a]
        while p[b]!=b:p[b]=p[p[b]];b=p[b]
        if a!=b:
            if s[a]<s[b]:a,b=b,a
            if all_forest:square+=2*s[a]*s[b]
            p[b]=a;s[a]+=s[b];largest=max(largest,s[a])
        if not all_forest and selected[edge]:
            a,b=edges[edge]
            while pf[a]!=a:pf[a]=pf[pf[a]];a=pf[a]
            while pf[b]!=b:pf[b]=pf[pf[b]];b=pf[b]
            if a!=b:
                if sf[a]<sf[b]:a,b=b,a
                square+=2*sf[a]*sf[b];pf[b]=a;sf[a]+=sf[b]
        if j>0:total_y+=largest/n;total_z+=square/(n*n)
    return total_y/m,total_z/m

@njit(cache=True)
def joint_draws(n,edges,selected,repetitions,seed):
    np.random.seed(seed);values=np.empty((repetitions,2))
    for i in range(repetitions):values[i]=joint_one(n,edges,selected,np.random.permutation(len(edges)))
    return values

def cv_estimate(n,edges,selected,known,pilot=16,budget=32,seed_pilot=1,seed_estimate=2):
    a=joint_draws(n,edges,selected,pilot,seed_pilot);variance=a[:,1].var(ddof=1)
    beta=0. if variance<1e-14 else float(np.clip(np.cov(a.T,ddof=1)[0,1]/variance,-3,3))
    b=joint_draws(n,edges,selected,budget,seed_estimate)
    return float(b[:,0].mean()-beta*(b[:,1].mean()-known)),beta
