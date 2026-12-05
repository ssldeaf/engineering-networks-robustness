"""Wait for the development-only lock, then run permitted dependent stages."""
import time,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
RESULTS=HERE/'results'

def main():
    begin=time.monotonic()
    while not (RESULTS/'MODEL_LOCK.json').exists():
        if time.monotonic()-begin>10800:raise RuntimeError('No model lock after 3 hours')
        time.sleep(3)
    processes=[];logs=[]
    for label in ('confirmation','large'):
        log=(HERE/f'{label}_run.log').open('w',encoding='utf-8');logs.append(log)
        processes.append(subprocess.Popen([sys.executable,str(HERE/'data.py'),label],stdout=log,stderr=subprocess.STDOUT))
    for process in processes:
        if process.wait()!=0:raise RuntimeError('Cohort computation failed')
    for log in logs:log.close()
    while not (RESULTS/'external_rows.csv').exists():
        if time.monotonic()-begin>14400:raise RuntimeError('External cohort missing')
        time.sleep(3)
    subprocess.run([sys.executable,str(HERE/'evaluate_locked.py')],check=True)
    subprocess.run([sys.executable,str(HERE/'bootstrap_v2.py')],check=True)

if __name__=='__main__':main()
