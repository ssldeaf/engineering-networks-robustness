import numpy as np
import networkx as nx
from features import ball_cover,tda_components,spectral
from core import distances
from generators import gasket

def test_gasket_counts():
    for generation in range(5):
        g=gasket(generation)
        assert len(g)==(3**(generation+1)+3)//2
        assert g.number_of_edges()==3**(generation+1)

def test_ball_cover_exact_simple_controls():
    d=np.abs(np.arange(21)[:,None]-np.arange(21)[None,:])
    assert ball_cover(d,1,np.arange(21))==7
    assert ball_cover(d,2,np.arange(21))==5
    assert ball_cover(np.zeros((1,1)),2,np.ones(1))==1

def test_root_and_ecc_relabel_and_small_complete_ensemble():
    g=nx.disjoint_union(nx.cycle_graph(8),nx.path_graph(3));priority=np.random.default_rng(12).random(len(g))
    def parts(graph):return [(np.array(sorted(c)),list(graph.subgraph(c).edges()),distances(graph.subgraph(c),sorted(c))) for c in nx.connected_components(graph)]
    a=tda_components(parts(g),len(g),priority,7,roots=16)
    p=np.random.default_rng(123).permutation(len(g));h=nx.relabel_nodes(g,dict(enumerate(p)));newpriority=np.empty_like(priority);newpriority[p]=priority
    b=tda_components(parts(h),len(h),newpriority,7,roots=16)
    for x,y in zip(a,b):np.testing.assert_allclose(x,y,atol=1e-12)
    # K>=component size is exact averaging and cannot depend on root priorities.
    z=tda_components(parts(g),len(g),np.random.default_rng(91).random(len(g)),7,roots=32)
    for x,y in zip(a,z):np.testing.assert_allclose(x,y,atol=1e-12)

def test_spectral_against_dense_reference():
    for g in (nx.path_graph(15),nx.cycle_graph(16),nx.complete_graph(9)):
        l2,r=spectral(g);a=nx.to_numpy_array(g);deg=a.sum(axis=1);lap=np.eye(len(g))-a/np.sqrt(deg[:,None]*deg[None,:])
        np.testing.assert_allclose(l2,np.linalg.eigvalsh(lap)[1],rtol=1e-5,atol=1e-7)
        np.testing.assert_allclose(r,np.linalg.eigvalsh(a)[-1],rtol=1e-5)
