import pytest
import numpy as np
from assess import assess

def test_rejects_nonintegral_or_nonfinite_endpoints():
    for edges in ([[0,1.2]],[[0,np.nan]],[[0,np.inf]]):
        with pytest.raises(ValueError):assess(3,edges)

def test_one_edge_exact_and_zero_horizon_rejected():
    result=assess(7,[(0,1)],budget=8,seed=3)
    np.testing.assert_allclose(result['confidence_interval'],[1/7,1/7],atol=1e-14)
    np.testing.assert_allclose(result['mc_mean'],1/7)
    assert not result['hydraulic_quantity']
    with pytest.raises(ValueError):assess(7,[],8)

def test_star_exact_curve_and_fixed_confidence():
    result=assess(5,[(0,1),(0,2),(0,3),(0,4)],64,7)
    np.testing.assert_allclose(result['mc_mean'],.5)
    assert result['analytic_lower']<=.5<=result['analytic_upper']+1e-14
    a,b=result['confidence_interval'];assert a<=.5<=b+1e-14
