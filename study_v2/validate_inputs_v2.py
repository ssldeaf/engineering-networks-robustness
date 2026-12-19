"""Independent WNTR topology check; run in an environment with WNTR installed."""
from pathlib import Path
from collections import Counter
import json,sys
import wntr
HERE=Path(__file__).resolve().parent
graphs=json.loads((HERE/'inputs/external_graphs.json').read_text(encoding='utf-8'))
sources=json.loads((HERE/'inputs/EXTERNAL_SOURCES.json').read_text(encoding='utf-8'))
checked=[]
for g in graphs:
    r=next(x for x in sources if 'external_'+Path(x['name']).stem==g['graph'])
    path=HERE/'inputs/inp'/r['name'];wn=wntr.network.WaterNetworkModel(str(path));section='';names=[]
    for line in path.read_bytes().decode('utf-8-sig',errors='replace').splitlines():
        line=line.split(';',1)[0].strip()
        if not line:continue
        if line.startswith('['):section=line.upper();continue
        if section in ('[JUNCTIONS]','[RESERVOIRS]','[TANKS]'):names.append(line.split()[0])
    assert set(names)==set(wn.node_name_list)
    ours=Counter(tuple(sorted((names[u],names[v]))) for u,v in g['edges'])
    wanted=Counter(tuple(sorted((link.start_node_name,link.end_node_name))) for _,link in wn.links() if link.start_node_name!=link.end_node_name)
    assert ours==wanted,g['graph']
    checked.append(dict(graph=g['graph'],nodes=len(names),edges=sum(ours.values()),exact_match=True))
(HERE/'results/INDEPENDENT_INP_CHECK.json').write_text(json.dumps(dict(python=sys.version,wntr=wntr.__version__,networks=checked),indent=2))
print('Independent INP checks',len(checked),'exact matches')
