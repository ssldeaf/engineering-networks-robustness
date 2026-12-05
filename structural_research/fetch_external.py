"""Download only public original INPs linked by the DiTEC-WDN dataset card."""
import urllib.request,json,hashlib,time
from pathlib import Path
from urllib.parse import quote
import numpy as np
import networkx as nx
from run_data import HERE,INPUT,run
BASE='https://api.github.com/repos/DiTEC-project/DiTEC_WDN_dataset'

def get(url):
    req=urllib.request.Request(url,headers={'User-Agent':'structural-research-reproducible-audit'})
    with urllib.request.urlopen(req,timeout=60) as f:return f.read()

def parse_inp(path):
    text=path.read_bytes().decode('utf-8-sig',errors='replace')
    nodes=[];links=[];section=''
    for line in text.splitlines():
        line=line.split(';',1)[0].strip()
        if not line:continue
        if line.startswith('['):section=line.upper();continue
        fields=line.split()
        if section in ('[JUNCTIONS]','[RESERVOIRS]','[TANKS]'):nodes.append(fields[0])
        if section in ('[PIPES]','[PUMPS]','[VALVES]') and len(fields)>=3:links.append((fields[0],fields[1],fields[2],section))
    assert len(set(nodes))==len(nodes)
    idx={v:i for i,v in enumerate(nodes)}
    edges=[];loops=[]
    for name,u,v,kind in links:
        if u not in idx or v not in idx:raise ValueError((path,name,u,v))
        if u==v:loops.append(name)
        else:edges.append((idx[u],idx[v]))
    return len(nodes),edges,loops

def main():
    dest=INPUT/'inp';dest.mkdir(parents=True,exist_ok=True)
    commit=json.loads(get(BASE+'/commits/main'))['sha']
    listing=json.loads(get(BASE+'/contents/ditec_wdn_dataset/inputs/public?ref='+commit))
    manifest=[];graphs=[];jobs=[]
    known={'ky1','ky3','ky4','ky5','ky6','ky7','ky9','ky10','ky11','ky12','ky13','ky14','ky15','ky16','ky17','ky18','EPANET Net 3','Net6'}
    for i,item in enumerate(sorted(listing,key=lambda x:x['name'])):
        record=dict(name=item['name'],commit=commit,path=item['path'])
        if not item['name'].lower().endswith('.inp'):
            record['excluded']='not a directly listed INP (including archive entries)';manifest.append(record);continue
        url='https://raw.githubusercontent.com/DiTEC-project/DiTEC_WDN_dataset/'+commit+'/'+quote(item['path'])
        path=dest/item['name']
        data=get(url);path.write_bytes(data)
        n,edges,loops=parse_inp(path)
        g=nx.MultiGraph();g.add_nodes_from(range(n));g.add_edges_from(edges)
        record.update(url=url,sha256=hashlib.sha256(data).hexdigest(),n=n,m=len(edges),self_loops_excluded=loops,
                      components=nx.number_connected_components(g),previously_explored=path.stem in known)
        if n>1000:record['excluded']='n > 1000, prespecified resource limit'
        elif not edges:record['excluded']='no continuation horizon'
        else:
            seed=302612050+i*1000
            graphs.append(dict(graph=path.stem,family='WDN',n=n,edges=edges,seed=seed,previously_explored=path.stem in known))
            jobs.append((path.stem,'WDN',n,edges,seed,2,512))
        manifest.append(record)
        print(item['name'],n,len(edges),record.get('excluded','included'),flush=True)
    (INPUT/'EXTERNAL_SOURCES.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    run(jobs,'external',graphs)

if __name__=='__main__':main()
