# Код исследования

В этой папке находится единая точка запуска `run.py` и небольшой пример графа.
Собственная реализация алгоритмов и экспериментов находится в соседних каталогах:

| Исходники | Назначение |
| --- | --- |
| [structural_research/core.py](../structural_research/core.py) | Прямое моделирование структурного распада |
| [study_v2/bounds.py](../study_v2/bounds.py) | Аналитические границы целевой характеристики |
| [study_v2/features.py](../study_v2/features.py) | Топологические, фрактальные и персистентные признаки |
| [study_v2/fit_models_v2.py](../study_v2/fit_models_v2.py) | Обучение и выбор параметров моделей |
| [study_v2/verify_v2.py](../study_v2/verify_v2.py) | Проверки сохранённых результатов |
| [study_v2/reproduce_v2.py](../study_v2/reproduce_v2.py) | Воспроизведение вычислительного эксперимента |
| [study_v2/assess.py](../study_v2/assess.py) | Оценка новой сети в форматах INP, GraphML и JSON |
| [structural_research](../structural_research) | Вспомогательные алгоритмы и чтение внешних моделей |

`run.py` запускает эти исходники; вычислительная реализация сохраняется в одном
экземпляре. Файлы `test_*.py` в `study_v2` содержат тесты.

## Быстрый запуск

Команды выполняются из корня репозитория в Python 3.12:

```bash
python -m pip install -r study_v2/requirements-lock.txt
python code/run.py assess code/example_graph.json --budget 32 --seed 1
python code/run.py assess --help
```

Результат оценки включает аналитические границы, оценку Монте-Карло и интервал
при фиксированном бюджете. Оценивается связность графа при удалении рёбер.
Описание физической работоспособности и гидравлический расчёт эта команда
не выполняет.

## Проверка и воспроизведение исследования

Для этих команд нужен [полный архив исследования](../reproducibility/ARTICLE_V2_4_3_MISIS.zip):
он содержит исходные сети, признаки, модели и все 200 повторных обучений.
Распакуйте его в отдельный каталог, например `reproductions/paper-v2.4`, затем:

```bash
python code/run.py --study-root reproductions/paper-v2.4 verify
python code/run.py --study-root reproductions/paper-v2.4 reproduce --from-results
```

`verify` проверяет сохранённые результаты. `reproduce --from-results` также
перестраивает таблицы, интервалы, рисунки и текст в распакованной копии.
Для полного нового вычислительного эксперимента и настройки окружения см.
[протокол запуска](../study_v2/README.txt).
