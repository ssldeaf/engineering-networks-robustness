"""Resolution sensitivity of the secondary degree-PGF baseline, fixed first32 G0."""
import json
import numpy as np
import pandas as pd
from data import INPUT,RESULTS
from core import stream_seed
from meanfield_v2 import estimate


def main():
    ref=pd.read_csv(RESULTS/'confirmation_meanfield.csv');rows=[]
    graphs=[g for g in json.loads((INPUT/'confirmation_graphs.json').read_text()) if int(g['graph'].split('_')[-1])<4]
    for g in graphs:
        e=np.asarray(g['edges'],dtype=np.int64)
        for tr in (0,1):
            order=np.random.default_rng(stream_seed(g['seed'],'prefix',tr)).permutation(len(e))
            for q in (.1,.2,.3):
                high=estimate(g['n'],e[order[int(q*len(e)):]],grid=513)
                low=float(ref[(ref.graph==g['graph'])&(ref.trajectory==tr)&(ref.q==q)].meanfield.iloc[0])
                rows.append(dict(graph=g['graph'],trajectory=tr,q=q,grid129=low,grid513=high,difference=high-low))
    pd.DataFrame(rows).to_csv(RESULTS/'meanfield_grid_audit.csv',index=False)
    print('Grid sensitivity',len(rows),'max absolute difference',max(abs(r['difference']) for r in rows),flush=True)


if __name__=='__main__':main()
