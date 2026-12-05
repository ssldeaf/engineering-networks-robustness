"""Quiet high-resolution batching for the secondary estimator, not CPU tick zeros."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,time
import numpy as np
import pandas as pd
from data import INPUT,RESULTS
from control_variate import prepare_control,joint_draws,cv_estimate
from core import mc_values,stream_seed


def measured(call):
    call();values=[]
    for rep in range(3):
        count=1
        while True:
            start=time.perf_counter()
            for _ in range(count):call()
            elapsed=time.perf_counter()-start
            if elapsed>.06:break
            count*=2
        values.append(elapsed/count)
    return float(np.median(values))


def main():
    assert len(list((RESULTS/'bootstrap').glob('*.npz')))==200,'Wait for quiet timings'
    rows=[]
    for g in json.loads((INPUT/'control_graphs.json').read_text()):
        n=g['n'];e=np.asarray(g['edges'],dtype=np.int64);seed=g['seed']
        order=np.random.default_rng(stream_seed(seed,'prefix',0)).permutation(len(e));e=e[order[int(.2*len(e)):]]
        selected,known=prepare_control(n,e);joint_draws(n,e,selected,1,1);mc_values(n,e,1,1)
        setup=measured(lambda:prepare_control(n,e))
        for budget in (16,32,64):
            elapsed=measured(lambda:mc_values(n,e,budget,131))
            rows.append(dict(graph=g['graph'],family=g['family'],method=f'MC{budget}',seconds=elapsed,setup_seconds=0.,cold_seconds=elapsed))
        elapsed=measured(lambda:cv_estimate(n,e,selected,known,16,32,131,132))
        rows.append(dict(graph=g['graph'],family=g['family'],method='CV16+32',seconds=elapsed,setup_seconds=setup,cold_seconds=elapsed+setup))
        print('control benchmark',g['graph'],flush=True)
    pd.DataFrame(rows).to_csv(RESULTS/'control_benchmark.csv',index=False)


if __name__=='__main__':main()
