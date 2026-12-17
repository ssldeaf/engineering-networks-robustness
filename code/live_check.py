"""Optional fresh EPANET N-1 check against one included saved network.

Requires an exact input INP supplied separately and optional hydraulic dependencies.
Does not modify the primary saved data or use this one network to retune parameters.
"""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor'))
import boxscreen as B
from wdncrit import model as M,hydraulics as H

ROOT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('input',type=Path)
    ap.add_argument('--network',default='Net3');ap.add_argument('--preq',type=int,default=20)
    a=ap.parse_args();manifest=pd.read_csv(ROOT/'data/NETWORK_MANIFEST.csv')
    expected=manifest[manifest.name==a.network].sha256.iloc[0]
    assert hashlib.sha256(a.input.read_bytes()).hexdigest()==expected,'Input bytes differ'
    net=M.load_net(str(a.input),a.network)
    loss=B.Loss(net,'hydraulic',a.preq)
    saved=pd.read_csv(ROOT/f'data/n1/{a.network}_p{a.preq}_n1.csv').set_index('idx')
    actual=[]
    try:
        for e in net.failable_pipes():actual.append((int(e),loss([e])))
    finally:loss.close()
    live=pd.DataFrame(actual,columns=['idx','c_live']).set_index('idx')
    old=saved.reindex(live.index);av=np.isfinite(live.c_live.to_numpy());ov=old.valid.to_numpy(bool)
    both=av & ov;err=np.abs(live.c_live.to_numpy()[both]-old.cD.to_numpy(float)[both])
    flag_mismatches=int((av!=ov).sum());thresholds={}
    for t in [.01,.05,.1]:
        thresholds[str(t)]=int(((live.c_live.to_numpy()[both]>=t-1e-12)!=(old.cD.to_numpy(float)[both]>=t-1e-12)).sum())
    record=dict(network=a.network,preq=a.preq,input_sha256=expected,
                scenarios=len(live),validity_mismatches=flag_mismatches,
                max_absolute_loss_difference=float(err.max(initial=0)),
                critical_flag_mismatches=thresholds,hydraulic_environment=H.environment())
    out=ROOT/'reproduce/results/NET3_LIVE_CHECK.json';out.write_text(json.dumps(record,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    print(json.dumps({k:v for k,v in record.items() if k!='hydraulic_environment'},indent=2),flush=True)
    assert flag_mismatches==0 and not any(thresholds.values()),'Fresh check disagrees'


if __name__=='__main__':main()
