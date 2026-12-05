"""Relabel-invariant fingerprints with exact isomorphism on collisions."""
import json,hashlib,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import networkx as nx
from features import simple_graph
from core import distances,stream_seed
from data import HERE,INPUT,RESULTS

def fingerprint(d):
    n=d['n'];e=np.asarray(d['edges'],dtype=np.int64);g=simple_graph(n,e)
    physical_degree=np.bincount(e.ravel(),minlength=n)
    attrs={}
    for comp in nx.connected_components(g):
        nodes=sorted(comp);dist=distances(g.subgraph(comp),nodes)
        for i,v in enumerate(nodes):
            histogram=np.bincount(dist[i].astype(np.int64))
            attrs[v]=str((int(physical_degree[v]),tuple(histogram.tolist())))
    nx.set_node_attributes(g,attrs,'distance_profile')
    return (n,len(e),nx.weisfeiler_lehman_graph_hash(g,node_attr='distance_profile',iterations=4))

def main():
    seen={};collisions=[];isomorphic=[];record=[];seeds={};seed_duplicates=[]
    for label in ('development','confirmation','large','external'):
        if label!='development' and not (RESULTS/'MODEL_LOCK.json').exists():continue
        path=INPUT/f'{label}_graphs.json'
        if not path.exists():continue
        for d in json.loads(path.read_text(encoding='utf-8')):
            fp=fingerprint(d)
            if fp in seen:
                old=seen[fp];a=nx.MultiGraph();a.add_nodes_from(range(old['n']));a.add_edges_from(old['edges'])
                b=nx.MultiGraph();b.add_nodes_from(range(d['n']));b.add_edges_from(d['edges'])
                collisions.append((old['graph'],d['graph']))
                if nx.is_isomorphic(a,b):isomorphic.append((old['graph'],d['graph']))
            else:seen[fp]=d
            record.append(dict(graph=d['graph'],label=label,fingerprint=fp))
            for purpose,indices in [('priorities',()),('covering',())]+[(p,(tr,qi)) for p in ('reference','direct') for tr in range(2) for qi in range(3)]+[('prefix',(tr,)) for tr in range(2)]:
                seed=stream_seed(d['seed'],purpose,*indices);key=(d['graph'],purpose,*indices)
                if seed in seeds:seed_duplicates.append((seeds[seed],key))
                seeds[seed]=key
    result=dict(graphs=len(record),fingerprint_collisions=collisions,isomorphic_pairs=isomorphic,
                distinct_seeds=len(seeds),seed_collisions=seed_duplicates,fingerprints=record)
    dest=RESULTS/('INTEGRITY_ALL.json' if (RESULTS/'MODEL_LOCK.json').exists() else 'INTEGRITY_DEVELOPMENT.json')
    dest.write_text(json.dumps(result,indent=2),encoding='utf-8')
    assert not isomorphic,isomorphic
    assert not seed_duplicates,seed_duplicates
    print('Integrity',len(record),'graphs;',len(collisions),'fingerprint collisions;',len(isomorphic),'duplicates;',len(seeds),'distinct seeds',flush=True)

if __name__=='__main__':main()
