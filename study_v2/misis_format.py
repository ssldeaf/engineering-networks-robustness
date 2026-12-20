"""Editorial formatting for the MISIS checklist; saved numeric results are unchanged."""
import re, hashlib
from pathlib import Path
import pandas as pd
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; R=HERE/'results'


def format_generated():
    p=R/'results_text.tex'; text=p.read_text(encoding='utf-8')
    # Move the first table behind its introductory reference in source order.
    text=text.replace('\\input{study_v2/results/models_table.tex}\n','')
    marker='Ошибки всех основных наборов приведены в~табл.~\\ref{tab:models}.'
    text=text.replace(marker,marker+'\n\n'+r'\input{study_v2/results/models_table.tex}')
    replacements=[
    ('Для Ridge добавление текущего TDA меняет MAE', 'Добавление текущих TDA-признаков снижает контрольную MAE Ridge на 11{,}1\\,\\% относительно $T_1$. Промежуточная история TDA не даёт согласованно подтверждённого улучшения. Для HGB обе интервальные проверки не подтверждают положительный эффект текущего TDA или его истории (табл.~\\ref{tab:models}, \\ref{tab:intervals}).'),
    ('Численные пределы обоих интервалов для всех восьми сравнений', 'Численные пределы обоих интервалов для всех восьми сравнений приведены в~табл.~\\ref{tab:intervals}. Для $T_1\\to T_2$ Ridge оба интервала лежат выше нуля, но пересекают операционный порог: положительный эффект поддержан, превышение порога не подтверждено. В~трёх остальных сравнениях Ridge обе верхние границы ниже порога; у~HGB все четыре сравнения оставляют выигрыш операционного размера неопределённым.'),
    ('В~раздельных TDA-вариантах Ridge даёт', 'В~раздельных TDA-вариантах Ridge совместный набор $T_2$ имеет меньшую наблюдаемую ошибку, чем каждая из~двух фильтраций отдельно. Это вторичное описательное сопоставление; все значения сохранены вместе с~абляциями в~материалах исследования.'),
    ('На одной и~той же подвыборке смена эталона меняет', 'Смена независимого эталона слабо меняет восемь парных разностей MAE на проверенной подвыборке (табл.~\\ref{tab:audit}). Смена случайных приоритетов заметно влияет на небольшой эффект текущего TDA; диапазоны для двух регрессоров приведены там же. Меняются опорные PH-признаки и~связанные скалярные контроли в~$C$; покрытия и~отказы фиксированы. Это описательная проверка без перенастройки и~новых основных тестов.\n\n'+r'\input{study_v2/results/numeric_checks_table.tex}'),
    ('При исключении целого семейства MAE обычной базы', 'При исключении целого семейства минимальная наблюдавшаяся LFO-ошибка получена у~HGB с~обычной базой $A_0$. Сопоставление с~Ridge приведено в~табл.~\\ref{tab:audit}. Оценки усредняются по восьми фиксированным семействам; межсемейная неоднородность сохранена в~отдельной таблице.'),
    ('На 72 больших графах минимальная наблюдавшаяся MAE', 'На больших графах минимальная наблюдавшаяся MAE обученных вариантов получена у~Ridge $F_2$, на инженерных топологиях у~HGB с~эксцентриситетной фильтрацией. Прямые MC8 и~MC32 точнее этих описательных минимумов (табл.~\\ref{tab:baselines}). Инженерные модели не образуют случайную представительную выборку.\n\n'+r'\input{study_v2/results/baselines_table.tex}'),
    ('На независимом контроле MAE прямых MC8 и~MC32 равны', 'На независимом контроле прямые MC8 и~MC32 имеют меньшую MAE, чем степень-зависимое приближение (табл.~\\ref{tab:baselines}). Проекция практически не меняет среднюю ошибку этого приближения. Его конфигурационные предположения ограничивают применимость к~рассмотренным семействам.'),
    ('В~последовательном бенчмарке 32 контрольных графов', 'В~последовательном бенчмарке текущие обычные признаки требуют заметно больше времени, чем прямые продолжения MC8 и~MC32 (табл.~\\ref{tab:audit}). Замеры выполнены на 32 контрольных графах при $q=0{,}2$ и~первой траектории после прогрева. Цена текущих и~промежуточных признаков оценена суммой времён необходимых стадий и~вызова модели для сырой и~накопленной истории. Универсальная функция извлекает все блоки; расчёт цены предполагает выполнение только нужных блоков и~благоприятен для оптимизированной ML-реализации. Начальные признаки считаются заранее вычисленными. Время обучения, чтения файлов и~JIT-компиляции не входит в~цену запроса.')]
    for prefix,new in replacements:
        text=re.sub(re.escape(prefix)+r'[^\n]*(?:\n(?!\n)[^\n]*)*',lambda _:new,text,count=1)
    text=text.replace('находятся в приложении','находятся в материалах для воспроизведения')
    text=re.sub(r'\n{3,}','\n\n',text)
    p.write_text(text,encoding='utf-8')
    p=R/'discussion_text.tex'; text=p.read_text(encoding='utf-8')
    text=text.replace('Интерпретация наблюдаемого выигрыша требует различать свойства представления графа и свойства обученной модели. Причина улучшения прогноза отдельно не устанавливалась.', 'В~этом разделе сопоставляются предсказательные свойства представлений графа при двух фиксированных регрессорах. Причинный механизм разрушения не является объектом эксперимента.')
    text=re.sub(r'Такой результат согласуется с использованием PH-статистик[^\n]+', lambda _: 'Наблюдаемый эффект относится к~сочетанию представления признаков и~регрессора. В~проведённом опыте текущие TDA-признаки улучшают линейный прогноз Ridge; для нелинейного HGB аналогичного согласованного выигрыша нет. Это сравнение предсказательных моделей при фиксированной обычной базе. Утверждение о~наличии в~PH-координатах информации, отсутствующей во всём наборе $C$, из него не следует.', text, count=1)

    text=text.replace('\\input{study_v2/results/cover_parts_table.tex}\n','')
    text=re.sub(r'На графах большего размера полный блок покрытий[^\n]+',lambda _:
        'На графах большего размера полный блок покрытий $F_2$ снижает наблюдаемую MAE относительно обычной базы $A_0$ на 21{,}1\\,\\% для Ridge и~12{,}8\\,\\% для HGB. Сопоставление с~наклонами $D_2$ и~профилями $B_2$ приведено в~табл.~\\ref{tab:cover_parts}. Это описательные сравнения. Они не устанавливают статистическое превосходство каждого варианта и~не позволяют приписать результат одной фрактальной размерности. В~основном контрольном сравнении $F_1\\to F_2$ положительный эффект не получил согласованной интервальной поддержки.\n\n'+r'\input{study_v2/results/cover_parts_table.tex}',text,count=1)
    text=re.sub(r'В основном сравнении Ridge добавление текущего TDA[^\n]+',lambda _:
        'В~основном сравнении добавление текущих TDA-признаков снижает MAE Ridge на 11{,}1\\,\\% относительно $T_1$ (табл.~\\ref{tab:models}). Положительный знак эффекта поддержан обеими интервальными проверками; превышение заданного операционного порога не установлено. В~описательных средних $T_2$ имеет меньшую ошибку для всех восьми семейств. Это средние по 24 графам, без отдельных подтверждающих тестов для семейств.',text,count=1)
    text=re.sub(r'\n{3,}','\n\n',text)
    p.write_text(text,encoding='utf-8')
    # Preserve the full interval endpoints in the existing interval table.
    s=pd.read_csv(R/'model_summary.csv'); b=pd.read_csv(R/'baseline_summary.csv')
    fmt=lambda x:f'{x:.5f}'.replace('.','{,}')
    lines=[r'\begin{table}[!htbp]',r'\centering\footnotesize',r'\caption{MAE прямых способов и лучший наблюдаемый регрессионный вариант в каждой проверке. Минимумы моделей описательные.}',r'\label{tab:baselines}',r'\begin{tabular}{lrrr}',r'\toprule',r'Способ & Контроль & Размер & Инж. \\',r'\midrule']
    for name,label in [('mc8','MC8'),('mc32','MC32'),('meanfield','По степеням')]:
        vals=[float(b[(b.cohort==c)&(b.method==name)].MAE.iloc[0]) for c in ['confirmation','large','external']]
        lines.append(label+' & '+' & '.join(map(fmt,vals))+r' \\')
    vals=[float(s[s['mode']==m].MAE.min()) for m in ['CONFIRMATION','LARGE','EXTERNAL']]
    lines.append('Минимум ML & '+' & '.join(map(fmt,vals))+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (R/'baselines_table.tex').write_text('\n'.join(lines),encoding='utf-8')
    # All constants below are the already published rounded observations.
    lines=[r'\begin{table}[!htbp]',r'\centering\footnotesize',r'\caption{Численные проверки и стоимость прогноза. Интервалы кодировок описательные, измеренное время зависит от машины.}',r'\label{tab:audit}',r'\begin{tabular}{lr}',r'\toprule',r'Характеристика & Значение \\',r'\midrule',r'LFO MAE Ridge $A_0$ & 0{,}03565 \\',r'LFO MAE HGB $A_0$ & 0{,}02700 \\',r'Смена эталона: макс. сдвиг $\Delta$ & 0{,}00005 \\',r'Кодировки: $\Delta$ TDA Ridge & $[0{,}00117;0{,}00160]$ \\',r'Кодировки: $\Delta$ TDA HGB & $[-0{,}00010;0{,}00057]$ \\',r'Медиана MC8, мс & 0{,}153 \\',r'Медиана MC32, мс & 0{,}528 \\',r'Медиана обычного блока, мс & 55{,}07 \\',r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (R/'numeric_checks_table.tex').write_text('\n'.join(lines),encoding='utf-8')
    # Resolve first-citation order through all literal input files.
    def expand(text):
        return re.sub(r'\\input\{([^}]+)\}',lambda m:expand((ROOT/m[1]).read_text(encoding='utf-8')),text)
    root=(ROOT/'article.tex').read_text(encoding='utf-8')
    entries={m[1]:m[2].strip() for m in re.finditer(r'\\bibitem\{([^}]+)\}([^\n]+)',root)}
    order=list(dict.fromkeys(k.strip() for group in re.findall(r'\\cite\{([^}]+)\}',expand(root)) for k in group.split(',')))
    assert set(order)==set(entries),(set(order)-set(entries),set(entries)-set(order))
    root=re.sub(r'\\begin\{thebibliography\}.*?\\end\{thebibliography\}',lambda _:r'\begin{thebibliography}{99}'+'\n'+''.join(r'\bibitem{'+k+'} '+entries[k]+'\n' for k in order)+r'\end{thebibliography}',root,flags=re.S)
    (ROOT/'article.tex').write_text(root,encoding='utf-8');(HERE/'article_template.tex').write_text(root,encoding='utf-8')
    (R/'ARTICLE_SOURCE_SHA256.txt').write_text(hashlib.sha256((ROOT/'article.tex').read_bytes()).hexdigest()+'\n')

    from editorial_v24 import apply
    apply(ROOT)
    from editorial_v241 import apply as apply_final_audit
    apply_final_audit(ROOT)
    from editorial_v242 import apply as apply_review_criteria
    apply_review_criteria(ROOT)
    from editorial_v243 import apply as apply_submission_definitions
    apply_submission_definitions(ROOT)

if __name__=='__main__':format_generated()
