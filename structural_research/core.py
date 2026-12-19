"""Structural experiment kernels. No hydraulic quantities enter this study."""
import time,hashlib
import numpy as np
import networkx as nx
import gudhi
from scipy.sparse.csgraph import shortest_path
from numba import njit

SCALES = (2, 3, 4, 6, 8, 12)

def stream_seed(seed, purpose, *indices):
    """Domain-separated seeds; collision checks are part of the frozen run audit."""
    key=':'.join(map(str,(seed,purpose,*indices))).encode('ascii')
    return int.from_bytes(hashlib.sha256(key).digest()[:4],'little')

@njit(cache=True)
def curve_reverse(n, edges, permutation):
    """S after j deletions, j=0..m. Reverse union-find, parallel edges allowed."""
    m = len(edges)
    parent = np.arange(n)
    size = np.ones(n, dtype=np.int64)
    ans = np.empty(m + 1)
    largest = 1
    ans[m] = 1.0 / n
    for j in range(m - 1, -1, -1):
        a, b = edges[permutation[j]]
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        if a != b:
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a
            size[a] += size[b]
            largest = max(largest, size[a])
        ans[j] = largest / n
    return ans

@njit(cache=True)
def mc_values(n, edges, repetitions, seed):
    """Fresh independent continuation permutations. Excludes current state."""
    np.random.seed(seed)
    m = len(edges)
    if n < 1 or m < 1:
        raise ValueError('zero continuation horizon')
    ans = np.empty(repetitions)
    for r in range(repetitions):
        c = curve_reverse(n, edges, np.random.permutation(m))
        ans[r] = np.mean(c[1:])
    return ans

@njit(cache=True)
def greedy_cover(distance, ell, order):
    n = len(order)
    colors = np.full(n, -1, dtype=np.int64)
    used = np.zeros(n, dtype=np.int64)
    nc = 0
    for i in range(n):
        v = order[i]
        used[:] = 0
        for j in range(i):
            u = order[j]
            if distance[v, u] >= ell:
                used[colors[u]] = 1
        color = 0
        while used[color]:
            color += 1
        colors[v] = color
        nc = max(nc, color + 1)
    return nc

def simple_graph(n, edges):
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(np.asarray(edges).tolist())
    return g

def distances(g, nodes):
    if len(nodes) == 1:
        return np.zeros((1, 1))
    a = nx.to_scipy_sparse_array(g, nodelist=nodes, dtype=float, format='csr')
    # scipy shortest_path expects int32 sparse index buffers on Windows.
    a.indices = a.indices.astype(np.int32)
    a.indptr = a.indptr.astype(np.int32)
    return shortest_path(a, directed=False, unweighted=True)

def covering(distance, seed=7, orders=8):
    rng = np.random.default_rng(seed)
    n = len(distance)
    perms = [rng.permutation(n) for _ in range(orders)]
    counts = np.array([min(greedy_cover(distance, ell, p) for p in perms) for ell in SCALES])
    diam = float(distance.max())
    mask = (np.array(SCALES) <= diam / 2) & (counts >= 2)
    slope = np.nan
    r2 = np.nan
    if mask.sum() >= 4 and max(np.array(SCALES)[mask]) / min(np.array(SCALES)[mask]) >= 3:
        x, y = np.log(np.array(SCALES)[mask]), np.log(counts[mask])
        fit = np.polyfit(x, y, 1)
        residual = ((y - np.polyval(fit, x)) ** 2).sum()
        total = ((y - y.mean()) ** 2).sum()
        r2 = 1 - residual / total if total else 0
        if r2 >= .95:
            slope = -float(fit[0])
    return counts, slope, r2

def extended_features(g, marks, scale):
    """Two frozen random-priority roots per component; exact graph extended PH.

    Components use finite intrinsic distances. Extended intervals are oriented;
    lengths below are absolute death-birth. No clique/Rips interpretation.
    Ordinary scalar summaries of precisely the same functions are controls.
    """
    values = np.zeros((2, 4, 4))
    controls = np.zeros((2, 4))
    n = len(g)
    for comp in nx.connected_components(g):
        nodes = sorted(comp)
        h = g.subgraph(nodes)
        for r in range(2):
            root = min(nodes, key=lambda v: marks[r, v])
            ds = nx.single_source_shortest_path_length(h, root)
            f = {v: ds[v] / scale for v in nodes}
            a = np.array(list(f.values()))
            controls[r] += np.array([a.sum(), (a*a).sum(), a.max()*len(a), np.count_nonzero(a)*1.0]) / n
            st = gudhi.SimplexTree()
            for v in nodes:
                st.insert([v], filtration=f[v])
            for u, v in h.edges:
                st.insert([u, v], filtration=max(f[u], f[v]))
            st.extend_filtration()
            diags = st.extended_persistence(min_persistence=0)
            # Ordinary H0; Relative H1; Extended+ H0; Extended- H1.
            for t, dim in enumerate((0, 1, 0, 1)):
                lengths = np.array([abs(d-b) for dimension, (b,d) in diags[t] if dimension == dim])
                if len(lengths):
                    values[r,t] += [len(lengths)/n, lengths.sum()/n, (lengths**2).sum()/n, 0]
                    values[r,t,3] = max(values[r,t,3], lengths.max())
    return values.mean(axis=0).ravel(), controls.mean(axis=0)

def state_features(n, edges, marks, scale=None, seed=7, orders=8):
    g = simple_graph(n, edges)
    parts = sorted(nx.connected_components(g), key=lambda x: (-len(x), min(x)))
    nodes = sorted(parts[0])
    h = g.subgraph(nodes)
    t0 = time.perf_counter()
    d = distances(h, nodes)
    diam = d.max()
    if scale is None:
        scale = max(diam, 1)
    deg = np.array([z for _, z in g.degree()])
    ns = len(nodes)
    sizes = np.array([len(c) for c in parts])
    c = dict(n=float(n), m=float(len(edges)), simple_m=float(g.number_of_edges()),
             k=deg.mean(), kstd=deg.std(), k2=np.mean(deg**2), leaves=np.mean(deg==1), isolated=np.mean(deg==0),
             components=len(parts)/n, s1=ns/n, s2=(sizes[1]/n if len(parts)>1 else 0),
             susceptibility=float(np.sum(sizes[1:]**2)/n),
             bridges=sum(1 for _ in nx.bridges(g))/max(g.number_of_edges(),1),
             articulation=sum(1 for _ in nx.articulation_points(g))/n,
             cycles=(g.number_of_edges()-n+len(parts))/n,
             clustering=nx.average_clustering(g), apl=d.sum()/max(ns*(ns-1),1), diameter=diam,
             efficiency=float(np.sum(1/np.maximum(d,1))-ns)/max(ns*(ns-1),1),
             multiedge=(len(edges)-g.number_of_edges())/max(len(edges),1))
    tc = time.perf_counter()-t0
    t0 = time.perf_counter()
    counts, db, r2 = covering(d, seed, orders)
    f = {f'nb{ell}':count/ns for ell,count in zip(SCALES,counts)}
    f.update(db=db, db_valid=float(np.isfinite(db)))
    tf = time.perf_counter()-t0
    t0 = time.perf_counter()
    tda, ctrl = extended_features(g, marks, scale)
    c.update({f'distance_control{j}':v for j,v in enumerate(ctrl)})
    tt = time.perf_counter()-t0
    return c, f, {f'ph{j}':v for j,v in enumerate(tda)}, dict(c=tc,f=tf,t=tt,db_r2=r2), scale

def generate(family, index, seed):
    rng = np.random.default_rng(seed)
    side = (16,20,24)[index % 3]
    n = side**2
    if family == 'ER':
        degree = rng.uniform(3.0,6.5)
        g = nx.fast_gnp_random_graph(n, degree/(n-1), seed=seed)
    elif family == 'RGG':
        degree = rng.uniform(4.0,8.0)
        g = nx.random_geometric_graph(n, np.sqrt(degree/(np.pi*n)), seed=seed)
    elif family == 'WS':
        g = nx.connected_watts_strogatz_graph(n, int(rng.choice([4,6])), float(10**rng.uniform(-2,-.25)), seed=seed)
    elif family == 'GRID':
        grid = nx.convert_node_labels_to_integers(nx.grid_2d_graph(side,side))
        for u,v in grid.edges:
            grid[u][v]['weight'] = rng.random()
        tree = nx.minimum_spanning_tree(grid)
        probability = rng.uniform(.25,1)
        g = tree.copy()
        for u,v in grid.edges:
            if rng.random() < probability:
                g.add_edge(u,v)
    else:
        raise ValueError(family)
    # Synthetic population is explicitly conditioned on its largest connected component.
    g = nx.convert_node_labels_to_integers(g.subgraph(max(nx.connected_components(g), key=len)).copy())
    return g
