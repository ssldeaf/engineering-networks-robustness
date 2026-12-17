"""One-command saved-data replay, independent graph checks, tests and figures."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build',action='store_true',help='Also build article.tex with tectonic')
    a=ap.parse_args()
    data={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
          for p in (ROOT/'data').rglob('*') if p.is_file()}
    env=dict(os.environ,PYTHONUTF8='1',MPLCONFIGDIR=str(ROOT/'build/matplotlib'))
    for args in [['-m','pytest','-q','-p','no:cacheprovider','code/tests'],
                 ['code/evaluate.py'],['code/validate.py'],['code/publication.py']]:
        subprocess.run([sys.executable,'-X','utf8',*args],cwd=ROOT,env=env,check=True)
    assert data=={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in data},'Inputs modified'
    if a.build:
        subprocess.run(['tectonic','-o','build','--keep-logs','article.tex'],cwd=ROOT,check=True)
    print('Saved-data replay PASS; input files unchanged. No new hydraulic simulations.')


if __name__=='__main__':main()
