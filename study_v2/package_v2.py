"""Self-contained current-study package with a verified per-file SHA256 manifest."""
import argparse,hashlib,json,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent


def selected():
    paths=[ROOT/x for x in ('article.tex','misisarticle.cls','README.md','LICENSE','Makefile','.gitignore')]
    if (ROOT/'article.pdf').exists():paths.append(ROOT/'article.pdf')
    if (ROOT/'build/article.pdf').exists():paths.append(ROOT/'build/article.pdf')
    if (ROOT/'build/article.log').exists():paths.append(ROOT/'build/article.log')
    for name in ('core.py','checks.py','run_data.py','fetch_external.py'):
        paths.append(ROOT/'structural_research'/name)
    for folder in ('code','tools'):
        if (ROOT/folder).exists():
            paths.extend(p for p in (ROOT/folder).rglob('*')
                         if p.is_file() and '__pycache__' not in p.parts)
    ignored={'__pycache__','.pytest_cache','mpl_cache','render','reproductions'}
    for path in HERE.rglob('*'):
        if not path.is_file() or ignored&set(path.relative_to(HERE).parts):continue
        if path.name.startswith('article_v1.') or path.suffix=='.log' or path.name=='MANIFEST.json':continue
        if path.suffix=='.zip' and path.relative_to(HERE).parts[0]=='inputs':continue
        paths.append(path)
    return sorted(set(paths))


def main(output,overleaf=False):
    if overleaf:
        files=[ROOT/x for x in ('article.tex','misisarticle.cls','README.md','LICENSE')]+list((HERE/'results').glob('*.tex'))+list((HERE/'results').glob('*.pdf'))
        output=output.resolve();output.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
            for path in files:z.write(path,str(path.relative_to(ROOT)).replace('\\','/'))
        with zipfile.ZipFile(output) as z:assert z.testzip() is None
        print('Overleaf source package:',output,flush=True);return
    verification=json.loads((HERE/'results/VERIFICATION.json').read_text())
    assert verification['status']=='PASS' and verification['refits']==200,'Finish saved-result verification first'
    if (ROOT/'build/article.pdf').exists():
        qc=json.loads((HERE/'results/PDF_QC.json').read_text())
        assert qc['visual_status']=='PASS' and hashlib.sha256((ROOT/'build/article.pdf').read_bytes()).hexdigest()==qc['pdf_sha256'],'Inspect the current PDF first'
    files=selected();manifest={str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (HERE/'MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    output=output.resolve();output.parent.mkdir(parents=True,exist_ok=True)
    if ROOT==output or HERE in output.parents:raise ValueError('Place ZIP outside study_v2 to avoid self-inclusion')
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for path in files+[HERE/'MANIFEST.json']:z.write(path,str(path.relative_to(ROOT)).replace('\\','/'))
    with zipfile.ZipFile(output) as z:
        assert z.testzip() is None
        for name,value in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==value,name
    result=dict(path=str(output),files=len(files),bytes=output.stat().st_size,sha256=hashlib.sha256(output.read_bytes()).hexdigest(),CRC_and_all_SHA256='PASS')
    output.with_suffix('.sha256.txt').write_text(result['sha256']+'  '+output.name+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=ROOT.parent/'ARTICLE_V2_COMPLETE_2026-12-05.zip');ap.add_argument('--overleaf',action='store_true');opt=ap.parse_args();main(opt.output,opt.overleaf)
