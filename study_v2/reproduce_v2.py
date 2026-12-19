"""Rebuild saved results, or recompute everything in a NEW isolated directory."""
import argparse,datetime,json,shutil,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
RESULTS=HERE/'results'
LEGACY=('core.py','checks.py','run_data.py','fetch_external.py')


def run(name,*args,cwd=HERE):
    print('RUN',name,*args,flush=True)
    subprocess.run([sys.executable,str(cwd/name),*map(str,args)],cwd=cwd.parent,check=True)


def find_compiler(root,explicit=None):
    compiler=str(explicit.resolve()) if explicit else shutil.which('tectonic')
    if not compiler:
        candidate=root.parent/'audit_2026-12-04/tools/tectonic/tectonic.exe'
        if candidate.exists():compiler=str(candidate)
    if not compiler:raise RuntimeError('Install tectonic or compile article.tex with XeLaTeX twice')
    return compiler


def build(root,explicit=None):
    compiler=find_compiler(root,explicit)
    (root/'build').mkdir(exist_ok=True)
    subprocess.run([compiler,'-o','build','--keep-logs','article.tex'],cwd=root,check=True)


def from_results(benchmark=False,compile_pdf=False,tectonic=None):
    # Saved artifacts supply frozen fits. This stage never reselects methods.
    test=subprocess.run([sys.executable,'-m','pytest',*map(str,sorted(HERE.glob('test_*.py'))),'-q'],capture_output=True,text=True)
    output=test.stdout+test.stderr;(RESULTS/'KERNEL_TESTS.txt').write_text(output,encoding='utf-8');print(output,flush=True)
    test.check_returncode()
    run('summarise_v2.py');run('secondary_analysis.py');run('control_analysis.py')
    if benchmark:
        run('benchmark_v2.py');run('control_benchmark.py')
    run('control_report.py')
    # Keep frozen-result hashes independent of the platform's CSV line endings.
    for path in RESULTS.glob('*.csv'):
        raw = path.read_bytes()
        normalized = raw.replace(b'\r\n', b'\n')
        if raw != normalized:
            path.write_bytes(normalized)
    run('publication_v2.py');run('verify_v2.py')
    if compile_pdf:build(HERE.parent,tectonic)


def full(destination,compile_pdf=False,wntr_python=None,tectonic=None):
    destination=destination.expanduser().resolve()
    if destination.exists():raise ValueError('Full replay requires a new directory; existing results are never overwritten')
    if destination==HERE or HERE in destination.parents and 'reproductions' not in destination.parts:
        raise ValueError('Use a separate directory or study_v2/reproductions/new_run')
    destination.mkdir(parents=True)
    study=destination/'study_v2';study.mkdir();(study/'results').mkdir()
    for path in HERE.glob('*.py'):shutil.copy2(path,study/path.name)
    for suffix in ('*.txt','*.tex'):
        for path in HERE.glob(suffix):shutil.copy2(path,study/path.name)
    shutil.copytree(HERE/'inputs',study/'inputs')
    legacy=destination/'structural_research';legacy.mkdir()
    for name in LEGACY:shutil.copy2(HERE.parent/'structural_research'/name,legacy/name)
    for name in ('misisarticle.cls','LICENSE','README.md','Makefile','.gitignore'):shutil.copy2(HERE.parent/name,destination/name)
    run('data.py','development',cwd=study)
    run('root_stability.py',cwd=study);run('calibration_v2.py',cwd=study);run('calibration_working_v2.py',cwd=study)
    run('fit_models_v2.py',cwd=study)
    for label in ('confirmation','large','external'):run('data.py',label,cwd=study)
    run('evaluate_locked.py',cwd=study);run('extra_audits_v2.py',cwd=study)
    run('bootstrap_v2.py',cwd=study);run('grid_audit.py',cwd=study)
    run('control_experiment.py',cwd=study)
    if wntr_python:
        subprocess.run([str(wntr_python),str(study/'validate_inputs_v2.py')],check=True)
    else:
        # A separate independent parser/runtime is needed for this audit. Preserve
        # its original certificate under the verified identical input hashes.
        source=RESULTS/'INDEPENDENT_INP_CHECK.json'
        shutil.copy2(source,study/'results'/source.name)
        (study/'results/INP_CERTIFICATE_REUSE.txt').write_text('Original WNTR endpoint certificate reused for the unchanged fixed inputs. This full replay did not independently rerun WNTR. Use --wntr-python to do so.\n')
    build_args=['--build','--tectonic',find_compiler(HERE.parent,tectonic)] if compile_pdf else []
    run('reproduce_v2.py','--from-results','--benchmark',*build_args,cwd=study)
    print('Full isolated replay completed:',destination,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--from-results',action='store_true');mode.add_argument('--full',action='store_true')
    ap.add_argument('--destination',type=Path);ap.add_argument('--benchmark',action='store_true');ap.add_argument('--build',action='store_true')
    ap.add_argument('--wntr-python',type=Path);ap.add_argument('--tectonic',type=Path);opt=ap.parse_args()
    if opt.full:
        stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        full(opt.destination or HERE/'reproductions'/stamp,opt.build,opt.wntr_python,opt.tectonic)
    else:from_results(opt.benchmark,opt.build,opt.tectonic)
