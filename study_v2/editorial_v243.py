"""Final definitions and comparison direction for the submission edition."""
import hashlib
from pathlib import Path


def apply(root):
    root = Path(root)
    path = root/'article.tex'
    text = path.read_text(encoding='utf-8')
    changes = {
        'все вершины, включая изолированные, сохраняются. Определим':
            'все вершины, включая изолированные, сохраняются. Через $\\operatorname{LCC}(G)$ обозначается одна из крупнейших связных компонент графа $G$. Определим',
        'Эталон вычисляется усреднением независимых случайных перестановок оставшихся рёбер:':
            'Численная оценка заданного формулой~\\eqref{eq:target} целевого функционала вычисляется усреднением независимых случайных перестановок оставшихся рёбер:',
        'Обучающая проверка использует пять внешних группированных разбиений':
            'Перекрёстная проверка (CV) на обучающей выборке использует пять внешних группированных разбиений',
        'В~этих парах история обычных метрик уже включена. Индексы':
            'В~этих парах история обычных метрик уже включена. В~каждой паре первый набор служит базовым, второй содержит добавляемые признаки; улучшение означает уменьшение ошибки второго набора относительно первого. Индексы',
    }
    for before, after in changes.items():
        if after not in text:
            assert text.count(before)==1, before
            text = text.replace(before, after)
    path.write_text(text, encoding='utf-8')
    (root/'study_v2/article_template.tex').write_bytes(path.read_bytes())
    (root/'study_v2/results/ARTICLE_SOURCE_SHA256.txt').write_text(
        hashlib.sha256(path.read_bytes()).hexdigest()+'\n', encoding='utf-8')


if __name__ == '__main__':
    apply(Path(__file__).resolve().parents[1])
