"""Check the publication source and frozen numeric hashes without ML dependencies."""
import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASS_SHA = 'dc9b8a7607f87c452a11111a72dc8a5cc9177cc1f7298e41f0c6499c10ee384c'


def expand(text):
    def replace(match):
        path = (ROOT/match[1]).resolve()
        assert path.is_relative_to(ROOT)
        return expand(path.read_text(encoding='utf-8'))
    return re.sub(r'\\input\{([^}]+)\}', replace, text)


def check():
    root = (ROOT/'article.tex').read_text(encoding='utf-8')
    text = expand(root)
    first = list(dict.fromkeys(k.strip() for group in re.findall(r'\\cite\{([^}]+)\}', text) for k in group.split(',')))
    entries = re.findall(r'\\bibitem\{([^}]+)\}', text)
    labels = re.findall(r'\\label\{([^}]+)\}', text)
    refs = re.findall(r'\\(?:eqref|ref)\{([^}]+)\}', text)
    objects = [label for label in labels if label.startswith(('tab:', 'fig:'))]
    assert first == entries and len(entries) == 22, 'Citation order or count'
    assert not re.search(r'\\cite\{[^}]*,', text), 'Grouped citations'
    assert not re.search(r'\\(?:to|gets|leftarrow|rightarrow)\b|[←→]', text), 'Arrow labels'
    assert r'\renewcommand{\thetable}{\arabic{table}}' not in root, 'Table numbering must follow the official Roman default'
    assert not re.search(r':\s*\\begin\{(?:equation|align)\}', text), 'Colon before a displayed formula'
    assert len(labels) == len(set(labels)), 'Duplicate labels'
    assert not set(refs)-set(labels), 'Unresolved labels'
    assert all(0 <= text.find(r'\ref{'+label+'}') < text.find(r'\label{'+label+'}') for label in objects), 'Object before first reference'
    assert re.findall(r'\\section\{([^}]+)\}', root)[:4] == ['Введение', 'Анализ работ', 'Постановка задачи', 'Решение']
    assert r'\section{Заключение}' in root
    assert (ROOT/'article.tex').read_bytes() == (ROOT/'study_v2/article_template.tex').read_bytes(), 'Template drift'
    assert hashlib.sha256((ROOT/'misisarticle.cls').read_bytes()).hexdigest() == CLASS_SHA, 'Official class modified'
    body = text.split(r'\begin{document}', 1)[1].split(r'\begin{thebibliography}', 1)[0]
    assert not re.search(r'\b(?:мы|нам|нас|нами|наш|наша|наше|наши|нашим|нашими|наших|нашем|нашей)\b', body, re.I)
    # English is allowed only inside the glosses "(c~англ. ...)" that introduce an abbreviation.
    # The reviewer requires the Latin letter c here (item 6.14).
    plain = re.sub(r'\(c~англ\.[^()]*\)', '', body)
    assert not re.search(r'\b(?:PH|TDA|ML|Ordinary|Relative|Extended|persistent|Histogram)\b', plain), 'Unnecessary English insertions'
    assert '—' not in body and '---' not in body
    assert '10.1109/TCSI.2024.3355091' in root and 'arxiv.org/abs/2306.06913' not in root
    version = json.loads((ROOT/'study_v2/VERSION.json').read_text(encoding='utf-8'))
    assert hashlib.sha256((ROOT/'study_v2/article_template_v241.tex').read_bytes()).hexdigest() == version['reproduction_template_sha256'], 'Editorial baseline drift'
    wrong = []
    for relative, expected in version['unchanged_numeric_sha256'].items():
        path = ROOT/relative.replace('\\', '/')
        # Git and the replay normalise CSV line endings to LF on every OS.
        raw = path.read_bytes()
        if path.suffix == '.csv':
            raw = raw.replace(b'\r\n', b'\n')
        if hashlib.sha256(raw).hexdigest() != expected:
            wrong.append(relative)
    assert not wrong, wrong
    return dict(status='PASS', editorial_version=version['version'], citations=len(entries),
                tables=len(re.findall(r'\\begin\{table\*?\}', text)),
                figures=len(re.findall(r'\\begin\{figure\*?\}', text)),
                official_class_unchanged=True, source_template_identical=True,
                table_numbering='Roman, official class default', grouped_citations=0,
                arrow_labels=0, colon_before_displayed_formula=0,
                unchanged_numeric_files=len(version['unchanged_numeric_sha256']),
                article_sha256=hashlib.sha256((ROOT/'article.tex').read_bytes()).hexdigest(),
                scope='Source, template, references, style safeguards and frozen numeric hashes; not a new independent scientific review')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    result = check()
    encoded = json.dumps(result, ensure_ascii=False, indent=2)+'\n'
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(encoded, encoding='utf-8')
    print(encoded)
