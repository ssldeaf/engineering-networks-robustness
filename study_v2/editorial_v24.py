"""Scoped article corrections from the 17 December evidence audit."""
import hashlib
import json


def apply(root):
    results = root / 'study_v2/results'
    path = root / 'article.tex'
    text = path.read_text(encoding='utf-8')
    changes = {
        'Цель исследования: определить,': 'Такая постановка позволяет проверить, оправдано ли обучение регрессора, когда текущее состояние сети известно и~его можно использовать для прямого моделирования продолжений.\n\nЦель исследования: определить,',
        'Используются восемь семейств: ER, RGG, WS, прореженные квадратные решётки GRID, случайные регулярные графы RR, графы Барабаши--Альберт BA,': 'Используются восемь семейств: графы Эрдёша--Реньи (ER), случайные геометрические графы (RGG), графы Уоттса--Строгатца (WS), прореженные квадратные решётки (GRID), случайные регулярные графы (RR), графы Барабаши--Альберт (BA),',
        'В~LFO исключается одно из восьми семейств,': 'При проверке с~исключением семейства (leave-family-out, LFO) исключается одно из восьми семейств,',
        'MAE сначала усредняется': 'Средняя абсолютная ошибка (mean absolute error, MAE) сначала усредняется',
        'Новые графы проверяют перенос внутри фиксированных семейств и~на больший размер.': 'Новые графы проверяют перенос внутри фиксированных семейств и~на больший размер. Случайные подразделения рёбер FLOWER и~GASKET используют общие базовые конструкции; число реализаций не характеризует разнообразие независимых структурных классов.',
        'Направленные атаки и~отказы вершин требуют отдельных целей и~экспериментов.': 'Направленные атаки и~отказы вершин требуют отдельных целей и~экспериментов. Крупнейшая компонента может не содержать источника водоснабжения. Поэтому прогноз её размера не определяет ни долю обеспеченного спроса, ни критичность отдельной трубы. Отсев сценариев отказа труб по коробочным покрытиям требует другой целевой функции и~отдельной проверки; результаты этой статьи такую проверку не заменяют.',
    }
    for before, after in changes.items():
        if after not in text:
            assert text.count(before) == 1, before
            text = text.replace(before, after)
    path.write_text(text, encoding='utf-8')
    (root/'study_v2/article_template.tex').write_text(text, encoding='utf-8')
    path = results/'discussion_text.tex'
    text = path.read_text(encoding='utf-8')
    old = 'В~этом разделе сопоставляются предсказательные свойства представлений графа при двух фиксированных регрессорах. Причинный механизм разрушения не является объектом эксперимента.\n\n'
    text = text.replace(old, '')
    start = 'Таким образом, данные поддерживают условную предсказательную ценность конкретных представлений:'
    if start in text:
        prefix = text[:text.index(start)]
        text = prefix + 'Практическое сравнение учитывает и~ошибку, и~стоимость получения признаков. В~изученной задаче связности прямое моделирование дешевле вычисления текущего обычного блока. Этот результат относится к~указанным размерам графов, бюджету MC и~режиму измерения времени.\n'
    path.write_text(text, encoding='utf-8')
    path = results/'conclusion_text.tex'
    text = path.read_text(encoding='utf-8').replace('Польза признаков в~отдельных сжатых прогнозах и~практическая замена симуляции требуют разных выводов.', 'Таким образом, текущие TDA-признаки полезны для проверенной линейной модели, а~прямой расчёт остаётся предпочтительным для оценки выбранной цели в~проверенном режиме.')
    path.write_text(text, encoding='utf-8')
    # Bind the interpretation to the bytes actually distributed in this edition.
    path = results/'FEATURE_INTERPRETATION.json'
    record = json.loads(path.read_text(encoding='utf-8'))
    record['sources'] = {name: hashlib.sha256((results/name).read_bytes()).hexdigest()
                         for name in record['sources']}
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    (results/'ARTICLE_SOURCE_SHA256.txt').write_text(hashlib.sha256((root/'article.tex').read_bytes()).hexdigest()+'\n')
