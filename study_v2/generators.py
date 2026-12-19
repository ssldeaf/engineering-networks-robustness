import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'structural_research'))
import numpy as np
import networkx as nx
from core import stream_seed,generate as legacy_generate
from checks import flower
FAMILIES=('ER','RGG','WS','GRID','RR','BA','FLOWER','GASKET')

def gasket(generation):
    nodes={(0,0),(1,0),(0,1)};edges={((0,0),(1,0)),((0,0),(0,1)),((0,1),(1,0))};length=1
    for _ in range(generation):
        newnodes=set();newedges=set()
        for dx,dy in ((0,0),(length,0),(0,length)):
            newnodes.update((x+dx,y+dy) for x,y in nodes)
            newedges.update(tuple(sorted(((a[0]+dx,a[1]+dy),(b[0]+dx,b[1]+dy)))) for a,b in edges)
        nodes,edges=newnodes,newedges;length*=2
    g=nx.Graph();g.add_nodes_from(sorted(nodes));g.add_edges_from(sorted(edges))
    return nx.convert_node_labels_to_integers(g)

def subdivide(g,p,rng):
    h=nx.Graph();h.add_nodes_from(g);new=len(g)
    for u,v in sorted(g.edges()):
        if rng.random()<p:h.add_edges_from([(u,new),(new,v)]);new+=1
        else:h.add_edge(u,v)
    return h

def generate(family,index,seed,large=False):
    rng=np.random.default_rng(stream_seed(seed,'generator_parameters'));tier=index%3
    side=(32,36,40)[tier] if large else (16,20,24)[tier];n=side*side
    topology_seed=stream_seed(seed,'topology')
    if family in ('ER','RGG'):
        if family=='ER':g=nx.fast_gnp_random_graph(n,rng.uniform(3,6.5)/(n-1),seed=topology_seed)
        else:g=nx.random_geometric_graph(n,np.sqrt(rng.uniform(4.5,8)/(np.pi*n)),seed=topology_seed)
    elif family=='WS':g=nx.connected_watts_strogatz_graph(n,int(rng.choice([4,6])),float(10**rng.uniform(-2,-.25)),seed=topology_seed)
    elif family=='GRID':
        grid=nx.convert_node_labels_to_integers(nx.grid_2d_graph(side,side));weights=np.random.default_rng(topology_seed)
        for u,v in grid.edges:grid[u][v]['weight']=weights.random()
        g=nx.minimum_spanning_tree(grid);prob=rng.uniform(.25,1)
        for u,v in grid.edges:
            if weights.random()<prob:g.add_edge(u,v)
    elif family=='RR':g=nx.random_regular_graph(int(rng.choice([3,4,6])),n,seed=topology_seed)
    elif family=='BA':g=nx.barabasi_albert_graph(n,int(rng.choice([1,2,3])),seed=topology_seed)
    elif family=='FLOWER':
        generation=6 if large else (5 if tier==2 else 4)
        p=rng.uniform(.08,.18) if large else (rng.uniform(.1,.3) if tier==0 else rng.uniform(.45,.65) if tier==1 else rng.uniform(.03,.07))
        g=subdivide(flower(generation),p,np.random.default_rng(topology_seed))
    elif family=='GASKET':
        generation=6 if large else (4 if tier==0 else 5)
        p=rng.uniform(.1,.3) if large else (rng.uniform(.2,.4) if tier==0 else rng.uniform(.05,.15) if tier==1 else rng.uniform(.25,.35))
        g=subdivide(gasket(generation),p,np.random.default_rng(topology_seed))
    else:raise ValueError(family)
    g=nx.convert_node_labels_to_integers(g.subgraph(max(nx.connected_components(g),key=len)).copy())
    return g
