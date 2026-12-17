"""Run the actual screening kernel on a saved mixed-graph snapshot, without EPANET."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order
import boxscreen


class ReachLoss:
    kind='structural'
    delta0=0.

    def __init__(self,z):
        self.z=z;self.n=len(z['source']);self.base=self.share([])

    def share(self,removed):
        z=self.z;ks=np.flatnonzero(z['active'] & ~np.isin(np.arange(len(z['u'])),removed))
        both=ks[~z['directed'][ks]]
        source=np.flatnonzero(z['source'])
        a=np.r_[z['u'][ks],z['v'][both],np.full(len(source),self.n)]
        b=np.r_[z['v'][ks],z['u'][both],source]
        g=csr_matrix((np.ones(len(a)),(a,b)),shape=(self.n+1,self.n+1))
        fed=breadth_first_order(g,self.n,directed=True,return_predecessors=False)
        demand=np.maximum(z['demand'],0)
        return demand[fed[fed<self.n]].sum()/demand.sum()

    def __call__(self,removed):
        return float(self.base-self.share(removed))


def load(path):
    z=np.load(path,allow_pickle=False)
    net=SimpleNamespace(n=len(z['source']),m=len(z['u']),u=z['u'],v=z['v'],
                        active=z['active'],source=z['source'],
                        link_ids=[str(i) for i in range(len(z['u']))],
                        failable_pipes=lambda:z['pipes'])
    return z,net,ReachLoss(z)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('input',type=Path);ap.add_argument('--tau',type=float,default=.05)
    ap.add_argument('--r',type=int,default=2);ap.add_argument('--rule',choices=['basic','bnd'],default='bnd')
    a=ap.parse_args();boxscreen.check_params(a.tau,0.,a.rule,a.r)
    z,net,loss=load(a.input)
    box=boxscreen.memb(boxscreen.undirected_adj(net),a.r)
    # Full structural losses are inexpensive relative to hydraulic simulations,
    # but their cost is outside the nominal count of screened scenario calls.
    phi={int(e):loss([e]) for e in z['pipes']}
    summary,rows=boxscreen.screen(net,loss,loss,box,a.tau,0.,a.rule,phi)
    summary.update(target='structural_incremental_disconnected_demand',
                   structural_precomputation='all single-pipe losses computed before screening',
                   guarantee=boxscreen.guarantee('structural',a.rule,0.))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
