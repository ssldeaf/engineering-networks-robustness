"""Controls for unknown contributions and distinctions used by the article."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluate import masks,record
from validate import independently_lost


def cycle():
    z=dict(pipes=np.arange(4),u=np.array([0,0,1,1]),v=np.array([1,2,2,3]),
           active=np.ones(4,bool),source=np.array([True,False,False,False]),
           res_tank=np.array([True,False,False,False]))
    return z,np.array([0,1,1,1])


def test_boundary_single_losses_do_not_bound_internal_bridge():
    z,box=cycle();ev,_,_=masks(z,box,np.array([0.,1.]),np.array([0.,0.,0.,1.]),.1)
    assert not ev['diao_adapted'][3]
    assert ev['basic'][3] and ev['boundary'][3]


def test_unknown_required_diao_contribution_keeps_box():
    z,box=cycle();ev,_,_=masks(z,box,np.array([0.,1.]),np.array([np.nan,0.,0.,1.]),.1)
    assert ev['diao_adapted'].all()


def test_unknown_excluded_scenario_is_not_a_zero_loss():
    rec=record('test',20,2,.05,'incremental',np.array([np.nan,.2]),
               np.array([False,True]),1,'boundary',np.array([.01]))
    assert rec['n_valid']==1 and rec['n_critical']==1 and rec['missed']==0
    assert rec['unknown_skipped']==1
    assert rec['saving_unknown_retained']<rec['saving']


def test_absolute_shortage_can_be_small_after_improved_supply():
    delta0=.01083586144;c=-.01036702562
    assert delta0>=.01 and c+delta0<.01


def test_directed_cycle_can_lose_demand_without_undirected_bridge():
    edges=[(0,1),(1,2),(0,2)]
    assert independently_lost(edges,[True]*3,[0,1,0],{0},{0})==1
    assert independently_lost(edges,[False]*3,[0,1,0],{0},{0})==0


def test_initial_unreachable_demand_is_subtracted():
    edges=[(0,1),(1,2),(3,4)];directions=[False]*3;d=[0,2,3,2,3]
    base=independently_lost(edges,directions,d,{0},set())
    assert base==.5
    assert independently_lost(edges,directions,d,{0},{0})-base==.5
    assert abs(independently_lost(edges,directions,d,{0},{1})-base-.3)<1e-12
