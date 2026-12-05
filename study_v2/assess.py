"""Standalone structural assessment: exact bounds, MC point and fixed-budget CI."""
import argparse,json,math,sys
from pathlib import Path
import numpy as np
import networkx as nx
from bounds import graph_bounds
from core import mc_values

def assess(n,edges,budget=32,seed=1,alpha=.05):
    raw=np.asarray(edges)
    if raw.dtype.kind not in 'iuf' or not np.isfinite(raw).all() or not np.equal(raw,np.floor(raw)).all():
        raise ValueError('Endpoints must be finite integers')
    if not isinstance(n,(int,np.integer)):raise ValueError('Vertex count must be an integer')
    edges=np.asarray(raw,dtype=np.int64).reshape(-1,2)
    if n<1 or len(edges)<1:raise ValueError('Undefined target: need n>=1 and at least one eligible edge')
    if edges.min()<0 or edges.max()>=n:raise ValueError('Endpoint outside fixed vertex set')
    if budget<2 or not 0<alpha<1:raise ValueError('Need budget>=2 and 0<alpha<1')
    low,high,_=graph_bounds(n,edges)
    draws=mc_values(n,edges,budget,seed);point=float(draws.mean())
    # Each complete continuation area lies in [1/n, B_up]. Hoeffding is fixed
    # budget; no adaptive stopping or repeated-look coverage is claimed.
    radius=(high-1/n)*math.sqrt(math.log(2/alpha)/(2*budget))
    a=max(low,point-radius);b=min(high,point+radius)
    return dict(vertices=n,remaining_failure_units=len(edges),failure_law='uniform_edge_deletion_without_replacement',
        target='mean_future_largest_component_fraction_fixed_n',continuations=budget,seed=seed,
        analytic_lower=low,analytic_upper=high,mc_mean=point,projected_estimate=float(np.clip(point,low,high)),
        mc_standard_error=float(draws.std(ddof=1)/math.sqrt(budget)),
        fixed_budget_confidence=1-alpha,confidence_method='Hoeffding intersected with analytic bounds',
        confidence_interval=[a,b] if a<=b else None,interval_conflict=bool(a>b),hydraulic_quantity=False)

def read_graph(path):
    if path.suffix.lower()=='.inp':
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'structural_research'))
        from fetch_external import parse_inp
        n,e,loops=parse_inp(path);return n,e,dict(self_loops_removed=loops)
    if path.suffix.lower()=='.json':
        d=json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(d['n'],int) or isinstance(d['n'],bool):raise ValueError('JSON n must be an integer')
        return d['n'],d['edges'],{}
    if path.suffix.lower()=='.graphml':
        g=nx.read_graphml(path);g=nx.convert_node_labels_to_integers(nx.MultiGraph(g))
        return len(g),[(u,v) for u,v in g.edges()],{}
    raise ValueError('Supported inputs: INP, GraphML, JSON with n/edges')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('input',type=Path);ap.add_argument('--budget',type=int,default=32)
    ap.add_argument('--seed',type=int,default=1);ap.add_argument('--alpha',type=float,default=.05);ap.add_argument('--output',type=Path)
    opt=ap.parse_args();n,e,metadata=read_graph(opt.input)
    result=assess(n,e,opt.budget,opt.seed,opt.alpha);result['input']=str(opt.input);result.update(metadata)
    output=json.dumps(result,ensure_ascii=False,indent=2)
    if opt.output:opt.output.write_text(output,encoding='utf-8')
    print(output)

if __name__=='__main__':main()
