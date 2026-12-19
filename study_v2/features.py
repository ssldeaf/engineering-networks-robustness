"""Stronger controls, graph-ball covering, root ensembles and exact eccentricity PH."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'structural_research'))
import numpy as np
import networkx as nx
import gudhi
from numba import njit
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import eigsh,ArpackNoConvergence
from core import distances,covering,stream_seed,simple_graph
from bounds import graph_bounds
RADII=(1,2,3,4,6,8)

@njit(cache=True)
def ball_cover(d,r,priority):
    n=len(d);active=np.ones(n,dtype=np.bool_);mass=np.zeros(n,dtype=np.int64)
    for i in range(n):
        for j in range(n):
            if d[i,j]<=r:mass[i]+=1
    count=0;left=n
    while left:
        c=0
        for v in range(1,n):
            if mass[v]>mass[c] or (mass[v]==mass[c] and priority[v]<priority[c]):c=v
        count+=1
        for v in range(n):
            if active[v] and d[c,v]<=r:
                active[v]=False;left-=1
                for u in range(n):
                    if d[u,v]<=r:mass[u]-=1
    return count

def exponent(scales,counts,diam):
    scales=np.array(scales);counts=np.array(counts)
    mask=(scales<=diam/3)&(counts>=4)
    if mask.sum()<5 or scales[mask].max()/scales[mask].min()<4:return np.nan,np.nan
    x=np.log(scales[mask]);y=np.log(counts[mask]);p=np.polyfit(x,y,1)
    r2=1-((y-np.polyval(p,x))**2).sum()/max(((y-y.mean())**2).sum(),1e-15)
    return (-float(p[0]) if r2>=.98 else np.nan),float(r2)

def ph_statistics(nodes,edges,values,n):
    st=gudhi.SimplexTree()
    for i,v in enumerate(nodes):st.insert([int(v)],filtration=float(values[i]))
    val=dict(zip(nodes,values))
    for u,v in edges:st.insert([int(u),int(v)],filtration=float(max(val[u],val[v])))
    st.extend_filtration();diags=st.extended_persistence(homology_coeff_field=2,min_persistence=0)
    out=np.zeros((4,4))
    for t,dim in enumerate((0,1,0,1)):
        z=np.array([abs(b-a) for dimension,(a,b) in diags[t] if dimension==dim])
        if len(z):out[t]=[len(z)/n,z.sum()/n,(z*z).sum()/n,z.max()]
    return out

def scalar_controls(a,n):
    return np.array([a.sum()/n,np.sum(a*a)/n,a.max()*len(a)/n,np.count_nonzero(a)/n])

def tda_components(parts,n,priority,scale,roots=16,with_timing=False):
    phi=np.zeros((4,4));ecc=np.zeros((4,4));ctrl=np.zeros(8)
    ecc_constant=0;control_seconds=0.
    for nodes,edges,d in parts:
        started=time.perf_counter();selected=np.argsort(priority[nodes],kind='stable')[:min(roots,len(nodes))]
        control_seconds+=time.perf_counter()-started
        allstats=[];controls=[]
        for root in selected:
            started=time.perf_counter();f=d[root]/scale;controls.append(scalar_controls(f,n));control_seconds+=time.perf_counter()-started
            allstats.append(ph_statistics(nodes,edges,f,n))
        mean=np.mean(allstats,axis=0);phi[:,:3]+=mean[:,:3];phi[:,3]=np.maximum(phi[:,3],mean[:,3])
        ctrl[:4]+=np.mean(controls,axis=0)
        started=time.perf_counter();f=d.max(axis=1)/scale;ecc_ctrl=scalar_controls(f,n);control_seconds+=time.perf_counter()-started
        e=ph_statistics(nodes,edges,f,n);ecc[:,:3]+=e[:,:3];ecc[:,3]=np.maximum(ecc[:,3],e[:,3])
        ctrl[4:]+=ecc_ctrl
        if np.ptp(f)==0:ecc_constant+=len(nodes)/n
    result=(phi.ravel(),ecc.ravel(),ctrl,ecc_constant)
    return result+(control_seconds,) if with_timing else result

def spectral(h):
    ns=len(h)
    if ns<2:return 0.,0.
    a=nx.to_scipy_sparse_array(h,nodelist=sorted(h),dtype=float,format='csr')
    if ns<5:
        ev=np.linalg.eigvalsh(a.toarray());lap=laplacian(a,normed=True).toarray()
        return float(np.linalg.eigvalsh(lap)[1]),float(ev[-1])
    lap=laplacian(a,normed=True).tocsr();v0=np.linspace(1,2,ns)
    try:
        eig=np.sort(eigsh(lap,k=2,which='SM',tol=1e-6,maxiter=ns*15,v0=v0,return_eigenvectors=False))
        l2=max(float(eig[1]),0.)
    except ArpackNoConvergence:l2=np.nan
    try:radius=float(eigsh(a,k=1,which='LA',tol=1e-6,maxiter=ns*10,v0=v0,return_eigenvectors=False)[0])
    except ArpackNoConvergence:radius=np.nan
    return l2,radius

def state_features(n,edges,priority,scale=None,roots=16,orders=4,cover_seed=719):
    start=time.perf_counter();g=simple_graph(n,edges)
    components=sorted(nx.connected_components(g),key=lambda c:(-len(c),min(c)))
    parts=[]
    for comp in components:
        nodes=np.array(sorted(comp));h=g.subgraph(nodes);d=distances(h,nodes.tolist())
        parts.append((nodes,list(h.edges()),d))
    nodes,links,d=parts[0];h=g.subgraph(nodes);ns=len(nodes);diam=d.max()
    if scale is None:scale=max(diam,1)
    sizes=np.array([len(c) for c in components]);degrees=np.array([k for _,k in g.degree()]);m=len(edges)
    lo,hi,shifted=graph_bounds(n,edges,[x[2] for x in parts])
    l2,radius=spectral(h)
    prob=np.bincount(degrees)/n;prob=prob[prob>0]
    c=dict(n=float(n),m=float(m),simple_m=g.number_of_edges(),k=degrees.mean(),kstd=degrees.std(),k2=np.mean(degrees**2),
           leaves=np.mean(degrees==1),isolated=np.mean(degrees==0),components=len(components)/n,s1=ns/n,
           s2=(sizes[1]/n if len(sizes)>1 else 0),susceptibility=np.sum(sizes[1:]**2)/n,
           bridges=sum(1 for _ in nx.bridges(g))/max(g.number_of_edges(),1),
           articulation=sum(1 for _ in nx.articulation_points(g))/n,cycles=(g.number_of_edges()-n+len(components))/n,
           clustering=nx.average_clustering(g),transitivity=nx.transitivity(g),apl=d.sum()/max(ns*(ns-1),1),diameter=diam,
           efficiency=(np.sum(1/np.maximum(d,1))-ns)/max(ns*(ns-1),1),shifted_efficiency=shifted,
           multiedge=(m-g.number_of_edges())/max(m,1),lambda2=l2,lambda2_valid=float(np.isfinite(l2)),
           spectral_radius=radius,spectral_valid=float(np.isfinite(radius)),max_core=max(nx.core_number(g).values(),default=0),
           degree_entropy=-np.sum(prob*np.log(prob)),bound_low=lo,bound_high=hi)
    cseconds=time.perf_counter()-start;start=time.perf_counter()
    rng=np.random.default_rng(cover_seed)
    priorities=[rng.random(ns) for _ in range(orders)]
    counts=np.array([min(ball_cover(d,r,p) for p in priorities) for r in RADII])
    slope,r2=exponent(2*np.array(RADII)+1,counts,diam)
    f={f'ball{r}':v/ns for r,v in zip(RADII,counts)};f.update(db=slope,db_valid=float(np.isfinite(slope)))
    colorcounts,color_db,color_r2=covering(d,cover_seed,orders=8)
    f.update({f'color{ell}':v/ns for ell,v in zip((2,3,4,6,8,12),colorcounts)})
    f.update(color_db=color_db,color_valid=float(np.isfinite(color_db)))
    fseconds=time.perf_counter()-start;start=time.perf_counter()
    root,ecc,controls,constant,ctrl_seconds=tda_components(parts,n,priority,scale,roots,with_timing=True)
    c.update({f'scalar_control{j}':v for j,v in enumerate(controls)});c['ecc_constant']=constant
    t={**{f'root{j}':v for j,v in enumerate(root)},**{f'ecc{j}':v for j,v in enumerate(ecc)}}
    return c,f,t,dict(c=cseconds+ctrl_seconds,f=fseconds,t=time.perf_counter()-start-ctrl_seconds,db_r2=r2),scale
