import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from fit_models_v2 import RESULTS,bounded_predict

def main():
    lock=json.loads((RESULTS/'MODEL_LOCK.json').read_text())
    for label in ('confirmation','large','external'):
        df=pd.read_csv(RESULTS/f'{label}_rows.csv');records=[]
        for name,expected in lock['models'].items():
            path=RESULTS/'predictions'/name;assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
            data=joblib.load(path);algo,features=path.stem.split('_',1)
            pred=bounded_predict(data['model'],df[data['columns']])
            r=df[['graph','family','trajectory','q','y','n0']].copy();r['model']=algo;r['features']=features;r['prediction']=pred
            records.extend(r.to_dict('records'))
        pd.DataFrame(records).to_csv(RESULTS/f'{label}_predictions.csv',index=False)
        print('evaluated locked models',label,len(df),flush=True)

if __name__=='__main__':main()
