"""Check article sources, citations and saved-input provenance without a PDF parser."""
from pathlib import Path
import hashlib,json,re,csv

ROOT=Path(__file__).resolve().parents[1]


def expand(text):
    return re.sub(r'\\input\{([^}]+)\}',lambda m:expand((ROOT/m[1]).read_text(encoding='utf-8')),text)


def main():
    text=expand((ROOT/'article.tex').read_text(encoding='utf-8'))
    first=list(dict.fromkeys(k.strip() for group in re.findall(r'\\cite\{([^}]+)\}',text) for k in group.split(',')))
    entries=re.findall(r'\\bibitem\{([^}]+)\}',text)
    assert first==entries and len(entries)==12,'Citation order or missing entries'
    labels=re.findall(r'\\label\{([^}]+)\}',text)
    refs=re.findall(r'\\(?:eqref|ref)\{([^}]+)\}',text)
    assert len(labels)==len(set(labels)) and set(refs)<=set(labels),'Label mismatch'
    for label in re.findall(r'\\label\{((?:tab|fig):[^}]+)\}',text):
        assert text.index(r'\ref{'+label+'}')<text.index(r'\label{'+label+'}'),label
    tables=len(re.findall(r'\\begin\{table\*?\}',text))
    figures=len(re.findall(r'\\begin\{figure\*?\}',text))
    assert tables==4 and figures==2
    body=text.split(r'\begin{document}',1)[1].split(r'\begin{thebibliography}',1)[0]
    assert not re.search(r'\b(?:мы|нам|нас|нами|наш|наша|наше|наши|нашим|нашими|наших|нашем|нашей)\b',body,re.I)
    assert '—' not in body and '---' not in body
    assert not re.search(r'\[(?:РИС|ДОПОЛНИТЬ):',text)
    for section in ['Введение','Анализ работ','Постановка задачи','Решение','Заключение']:
        assert r'\section{'+section+'}' in text
    inputs=json.loads((ROOT/'reproduce/results/INPUT_SHA256.json').read_text())
    for name,value in inputs.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==value,name
    with (ROOT/'reproduce/results/summary.csv').open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    main_rows=[r for r in rows if r['cohort']=='hydraulic' and r['group']=='other' and r['target']=='incremental' and r['rule']=='boundary' and float(r['tau'])>=.05]
    values=[float(r['saving_median_percent']) for r in main_rows]
    fmt=lambda x:f'{x:.1f}'.replace('.','{,}')
    literal=fmt(min(values))+'--'+fmt(max(values))
    assert literal in text,'Headline range differs from data'
    output=dict(status='PASS',citations=len(entries),tables=tables,figures=figures,
                input_hashes=len(inputs),headline_range_percent=[min(values),max(values)],
                article_sha256=hashlib.sha256((ROOT/'article.tex').read_bytes()).hexdigest())
    (ROOT/'reproduce/results/ARTICLE_CHECKS.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps(output),flush=True)


if __name__=='__main__':main()
