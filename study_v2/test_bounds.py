"""Exhaustive exact expectations over every subgraph on <=5 labelled vertices."""
import itertools,math
from fractions import Fraction
import numpy as np
import networkx as nx
from numba import njit
from bounds import graph_bounds,pair_survival_mean

@njit(cache=True)
def subset_sums(n,edges):
    m=len(edges);sums=np.zeros(m+1,dtype=np.int64);pairs=np.zeros(m+1,dtype=np.int64)
    for mask in range(1<<m):
        parent=np.arange(n);size=np.ones(n,dtype=np.int64);r=0
        for i in range(m):
            if mask&(1<<i):
                r+=1;a,b=edges[i]
                while parent[a]!=a:a=parent[a]
                while parent[b]!=b:b=parent[b]
                if a!=b:parent[b]=a;size[a]+=size[b];size[b]=0
        sums[r]+=np.max(size);pairs[r]+=np.sum(size*size)
    return sums,pairs

def test_finite_horizon_identity_exact():
    for m in range(1,30):
        for d in range(1,m+1):
            exact=sum((Fraction(math.comb(m-d,h),math.comb(m,h)) if h<=m-d else Fraction(0)) for h in range(1,m+1))/m
            assert exact==Fraction(m-d,m*(d+1))

def test_all_simple_graphs_to_five_vertices():
    count=0;forests=0
    for n in range(2,6):
        complete=list(itertools.combinations(range(n),2))
        for mask in range(1,1<<len(complete)):
            e=np.array([edge for i,edge in enumerate(complete) if mask&(1<<i)],dtype=np.int64)
            m=len(e);s,p=subset_sums(n,e)
            y=sum(Fraction(int(s[r]),math.comb(m,r)*n*m) for r in range(m))
            q=sum(Fraction(int(p[r]),math.comb(m,r)*n*n*m) for r in range(m))
            lo,hi,_=graph_bounds(n,e)
            assert lo<=float(y)+1e-12 and hi>=float(y)-1e-12,(n,e,lo,y,hi)
            g=nx.Graph();g.add_nodes_from(range(n));g.add_edges_from(e)
            if nx.is_forest(g):
                assert abs(float(q)-lo)<1e-12
                forests+=1
            count+=1
    print('Exact graph cases',count,'forest equality cases',forests)

def test_parallel_edges_and_disconnected_graphs():
    for e in ([(0,1),(0,1),(1,2)],[(0,1),(2,3)],[(0,1)],[(0,0),(0,1)]):
        e=np.array(e,dtype=np.int64);m=len(e);s,p=subset_sums(5,e)
        y=sum(Fraction(int(s[r]),math.comb(m,r)*5*m) for r in range(m))
        lo,hi,_=graph_bounds(5,e);assert lo<=float(y)+1e-12<=hi+1e-12
