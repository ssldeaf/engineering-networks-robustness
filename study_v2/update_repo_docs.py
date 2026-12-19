"""Switch the repository landing page only after final reassessment exists."""
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
if __name__=='__main__':
    current=HERE/'README_PUBLICATION.md'
    if current.exists():
        (HERE.parent/'README.md').write_bytes(current.read_bytes())
        print('Repository README restored from current publication snapshot')
        raise SystemExit(0)
    record=json.loads((HERE/'results/REASSESSMENT.json').read_text(encoding='utf-8'))
    numbers=json.loads((HERE/'results/paper_numbers.json').read_text())
    interpretation=json.loads((HERE/'results/FEATURE_INTERPRETATION.json').read_text())
    root=HERE.parent/'README.md';old=root.read_text(encoding='utf-8')
    marker='Ниже сохранена документация исходного шаблона.'
    tail=old.split(marker,1)[1] if marker in old else ''
    prefix=f'''# Фрактальные и персистентные признаки в прогнозе структурного распада сетей

С. С. Леликов; научный руководитель В. В. Шихеева, НИТУ «МИСиС».

Текущий `article.tex` относится к исследованию V2 от 5 декабря 2026 года.
Прогнозируется средняя будущая доля крупнейшей компоненты при равномерном
удалении оставшихся связей. Статья объясняет структурный смысл покрытий и
персистентных представлений и разбирает, когда их добавление уменьшает ошибку
регрессора. Аналитические границы используются как общие контроли; доказательство
сохранено в приложении.

Выполнены расчёты на 480 обучающих графах восьми семейств, независимом контроле
из 192 новых графов после фиксации моделей, 72 графах строго большего фактического
размера и 36 опубликованных водопроводных топологиях. Проверены все 200 парных
повторений с новым обучением и настройкой моделей основных сравнений.

- [Готовая статья PDF](build/article.pdf) и [исходник](article.tex).
- [Протокол, окружение и воспроизведение](study_v2/README.txt).
- [Аудит и самооценка: {record['overall']}/10](study_v2/AUDIT_AND_SCORES.html).
- [Восемь основных сравнений](study_v2/results/confirmation_contrasts.csv).
- [Отдельный поисковый опыт с контрольной переменной](study_v2/CONTROL_REPORT.html).

Обе интервальные проверки поддерживают положительный эффект в
{numbers['joint_positive_contrasts']} из восьми основных сравнений. Результаты
относятся к конкретным регрессорам, признакам и механизму отказов. Для Ridge
добавление текущего TDA снижает контрольную MAE относительно начального TDA
примерно на {interpretation['current_TDA_Ridge_relative_MAE_reduction_percent']:.1f}%.
В размерном переносе полный блок покрытий даёт меньшую наблюдаемую MAE обоих
регрессоров относительно обычной базы; это описательное сравнение.
Профили, эффективные наклоны и PH-представления обсуждаются раздельно;
причинный механизм улучшения не установлен. MC8 точнее
32 зафиксированных регрессоров в условной вторичной проверке с поправкой
множественности. Общий вывод о бесполезности ML, фрактального анализа или TDA
этими результатами не обоснован. Гидравлическая работоспособность не измеряется.

Быстрый повтор таблиц, интервалов, рисунков и текста:
`python study_v2/reproduce_v2.py --from-results`.
Полный пересчёт в новом каталоге:
`python study_v2/reproduce_v2.py --full --destination reproductions/new_run`.
Сборка PDF: добавьте `--build` к быстрому повтору или выполните
`tectonic -o build --keep-logs article.tex`.
Новая оценка сети: `python study_v2/assess.py study_v2/inputs/inp/Hanoi.inp --budget 32`.

Полный пакет с данными, кодом и SHA256 создаёт `python study_v2/package_v2.py`.
Команда `make dist` создаёт небольшой пакет исходников для Overleaf; он содержит
материалы вёрстки и не заменяет полный исследовательский архив.

V1 сохранена в `structural_research` и `study_v2/article_v1.*`. Предыдущие
гидравлические расчёты находятся в `research`, а их текст и PDF сохранены в
`hydraulic_snapshot_2026-12-05`; `habr_publication` относится к той версии.
Генератор `research/finish_article.py` пишет корневой `article.tex`, поэтому
гидравлическую версию следует воспроизводить в отдельной копии. НИР-6 не изменялся.
Локальная фиксация V2 не является публичной пререгистрацией; результаты V1 были
известны. Полный пересчёт на независимой машине и независимая рецензия не выполнены.

'''
    root.write_text(prefix+marker+tail,encoding='utf-8')
    print('Repository README updated to verified V2')
