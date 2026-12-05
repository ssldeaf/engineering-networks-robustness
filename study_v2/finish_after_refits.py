"""Wait for all predeclared refits, then run quiet timing and publication stages."""
import sys,subprocess,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
if __name__=='__main__':
    start=time.monotonic()
    while True:
        ready=all((HERE/f'results/bootstrap/{i:03d}.{suffix}').exists() for i in range(200) for suffix in ('npz','json'))
        if ready:break
        if time.monotonic()-start>21600:raise RuntimeError('Refit wait expired; inspect bootstrap logs')
        time.sleep(3)
    time.sleep(3)
    for name in ('summarise_v2.py','secondary_analysis.py','control_analysis.py','benchmark_v2.py','control_benchmark.py','control_report.py','publication_v2.py','verify_v2.py'):
        print('FINISH',name,flush=True)
        subprocess.run([sys.executable,str(HERE/name)],cwd=HERE.parent,check=True)
    print('All saved-result, quiet benchmark and manuscript stages completed.',flush=True)
