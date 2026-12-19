import numpy as np
from meanfield_v2 import giant

def test_regular_degree_analytic_solution():
    degrees=np.full(100,3)
    for p in (0.,.25,.5,.50000001,.6,.75,.9,1.):
        expected=0. if p<=.5 else 1-((1-p)/p)**3
        np.testing.assert_allclose(giant(degrees,p),expected,atol=1e-10)

def test_isolates_and_degree_two_subcritical():
    assert giant(np.zeros(20,dtype=int),.9)==0
    assert giant(np.full(20,2),.9)==0
