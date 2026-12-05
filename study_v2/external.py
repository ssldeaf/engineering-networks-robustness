"""Expand to the entire pinned public input catalogue, including L-TOWN ZIP."""
import sys,json,hashlib,shutil,zipfile,io,urllib.request
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'structural_research'))
from fetch_external import parse_inp
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'structural_research/inputs'

def main():
    dest=HERE/'inputs/inp';dest.mkdir(parents=True,exist_ok=True)
    sources=json.loads((OLD/'EXTERNAL_SOURCES.json').read_text(encoding='utf-8'));records=[]
    for r in sources:
        if r['name'].lower().endswith('.inp'):
            path=dest/r['name'];shutil.copyfile(OLD/'inp'/r['name'],path)
            x=dict(r);x.pop('excluded',None);x['was_in_v1']=r.get('excluded') is None
            records.append(x)
        elif r['name'].lower().endswith('.zip'):
            from urllib.parse import quote
            url='https://raw.githubusercontent.com/DiTEC-project/DiTEC_WDN_dataset/'+r['commit']+'/'+quote(r['path'])
            request=urllib.request.Request(url,headers={'User-Agent':'structural-research-v2'})
            with urllib.request.urlopen(request,timeout=60) as f:raw=f.read()
            (HERE/'inputs'/r['name']).write_bytes(raw)
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                names=[x for x in z.namelist() if x.lower().endswith('.inp')]
                print('ZIP INP members:',names,flush=True)
                if len(names)!=1:raise RuntimeError('Must explicitly resolve multiple ZIP models')
                data=z.read(names[0]);name=Path(names[0]).name;(dest/name).write_bytes(data)
                records.append(dict(name=name,url=url,commit=r['commit'],archive_member=names[0],
                    archive_sha256=hashlib.sha256(raw).hexdigest(),sha256=hashlib.sha256(data).hexdigest(),was_in_v1=False))
    graphs=[]
    for i,r in enumerate(sorted(records,key=lambda x:x['name'])):
        n,e,loops=parse_inp(dest/r['name']);r.update(n=n,m=len(e),self_loops_excluded=loops)
        graphs.append(dict(graph='external_'+Path(r['name']).stem,family='WDN',n=n,edges=e,seed=71000000+i*10,tier=-1))
    (HERE/'inputs/external_graphs.json').write_text(json.dumps(graphs),encoding='utf-8')
    (HERE/'inputs/EXTERNAL_SOURCES.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    print('External graphs',len(graphs),'n',min(x['n'] for x in graphs),max(x['n'] for x in graphs))

if __name__=='__main__':main()
