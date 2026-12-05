import itertools,math
import numpy as np
import networkx as nx
from control_variate import prepare_control,joint_one
from core import curve_reverse

def test_exact_control_expectation_and_unbiased_linear_estimate():
    examples=[nx.path_graph(5),nx.star_graph(4),nx.cycle_graph(4),nx.complete_graph(3),nx.disjoint_union(nx.path_graph(3),nx.path_graph(2))]
    for g in examples:
        n=len(g);e=np.array(g.edges(),dtype=np.int64);selected,known=prepare_control(n,e);values=[]
        for permutation in itertools.permutations(range(len(e))):
            p=np.array(permutation,dtype=np.int64);y,z=joint_one(n,e,selected,p)
            np.testing.assert_allclose(y,curve_reverse(n,e,p)[1:].mean(),atol=1e-14)
            values.append((y,z))
        a=np.array(values);np.testing.assert_allclose(a[:,1].mean(),known,atol=1e-13)
        for beta in (-1.,0.,.5,1.,2.):
            np.testing.assert_allclose((a[:,0]-beta*(a[:,1]-known)).mean(),a[:,0].mean(),atol=1e-13)

def test_parallel_control_edges_are_individual_units():
    e=np.array([[0,1],[0,1],[1,2]],dtype=np.int64);chosen,known=prepare_control(3,e)
    assert chosen.sum()==2
    a=np.array([joint_one(3,e,chosen,np.array(p)) for p in itertools.permutations(range(3))])
    np.testing.assert_allclose(a[:,1].mean(),known,atol=1e-13)
