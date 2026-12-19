import time,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
RESULTS=HERE/'results'

def run(name,*args):
    print('Extra audit',name,*args,flush=True)
    subprocess.run([sys.executable,str(HERE/name),*args],check=True)

if __name__=='__main__':
    begin=time.monotonic()
    while not (RESULTS/'confirmation_rows.csv').exists():
        if time.monotonic()-begin>14400:raise RuntimeError('No confirmation dataset')
        time.sleep(3)
    for script,output in [('integrity_v2.py','INTEGRITY_ALL.json'),('numerical_audit_v2.py','confirmation_numerical_audit.csv'),('sensitivity_v2.py','priority_sensitivity_predictions.csv')]:
        if not (RESULTS/output).exists():run(script)
    for label in ('development','confirmation','large','external'):
        while not (RESULTS/f'{label}_rows.csv').exists():
            if time.monotonic()-begin>14400:raise RuntimeError('Missing cohort '+label)
            time.sleep(3)
        if not (RESULTS/f'{label}_meanfield.csv').exists():run('meanfield_v2.py',label)
