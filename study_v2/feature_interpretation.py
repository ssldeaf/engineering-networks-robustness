"""Editorial interpretation of existing results; no fitting or new statistical tests."""
import json,hashlib
import pandas as pd
from data import RESULTS


def write_interpretation(summary,contrasts,num,label):
    def value(mode,algo,s):
        return float(summary[(summary['mode']==mode)&(summary.model==algo)&(summary.features==s)].MAE.iloc[0])
    family=pd.read_csv(RESULTS/'family_errors.csv')
    family=family[(family['mode']=='CONFIRMATION')&(family.model=='Ridge')]
    family=family.pivot(index='family',columns='features',values='ae')
    positive_families=int((family.T1-family.T2>0).sum())
    t0=value('CONFIRMATION','Ridge','T1');t1=value('CONFIRMATION','Ridge','T2')
    relative_t=100*(t0-t1)/t0
    effect=contrasts[(contrasts.model=='Ridge')&(contrasts.baseline=='T1')].iloc[0]
    lines=[r'\begin{table}[t]',r'\centering\footnotesize',
      r'\caption{Раздельное представление покрытий. R обозначает Ridge, H обозначает HGB. Показаны MAE для $Y_k$; сравнения описательные, интервалы для них не рассчитаны.}',
      r'\label{tab:cover_parts}',r'\begin{tabular}{lrrr}',r'\toprule',
      r'Набор & Контроль R & Размер R & Размер H \\',r'\midrule']
    for s in ('A0','D2','B2','F2'):
        lines.append(label(s)+' & '+' & '.join(num(value(mode,algo,s)) for mode,algo in
            [('CONFIRMATION','Ridge'),('LARGE','Ridge'),('LARGE','HGB')])+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}'])
    (RESULTS/'cover_parts_table.tex').write_text('\n'.join(lines),encoding='utf-8')
    text=r'''Интерпретация наблюдаемого выигрыша требует различать свойства представления графа и свойства обученной модели. Причина улучшения прогноза отдельно не устанавливалась.

\subsection{Профиль покрытия и эффективный наклон}

Покрытие описывает укрупнение групп близких вершин при увеличении допустимого расстояния. Эффективный наклон характеризует общий темп этого изменения на выбранном участке. Полный профиль сохраняет также отклонения от прямой в логарифмических координатах. Поэтому в эксперименте разделены профили, наклоны и индикаторы их доступности; все три части могут по-разному использоваться регрессором.

\input{study_v2/results/cover_parts_table.tex}

'''
    gains={}
    for algo in ('Ridge','HGB'):
        old=value('LARGE',algo,'A0');new=value('LARGE',algo,'F2');gains[algo]=100*(old-new)/old
    text+=('На графах большего размера полный блок покрытий $F_2$ меняет MAE относительно обычной базы $A_0$ '
       'с '+num(value('LARGE','Ridge','A0'))+' до '+num(value('LARGE','Ridge','F2'))+' для Ridge и с '+num(value('LARGE','HGB','A0'))+
       ' до '+num(value('LARGE','HGB','F2'))+' для HGB. Наблюдаемые относительные уменьшения равны '+num(gains['Ridge'],1)+' и '+num(gains['HGB'],1)+'\\,\\% соответственно. ')
    text+=('Сопоставление с наклонами $D_2$ и профилями $B_2$ приведено в табл.~\\ref{tab:cover_parts}. '
      'Эти значения показывают, почему оценку всего блока $F$ следует отделять от оценки одного фрактального показателя. '
      'Они не устанавливают статистическое превосходство каждого варианта абляции. В основном контрольном сравнении '
      '$F_1\\to F_2$ положительный эффект не получил согласованной интервальной поддержки. '+'\n\n')
    text+=r'''\subsection{Что добавляет персистентное представление}

Расстояние до опорной вершины задаёт геодезические слои, а эксцентриситет упорядочивает вершины по расстоянию до наиболее удалённых вершин компоненты. Персистентность учитывает, как связность этих уровневых подграфов и классы гомологий меняются вдоль фильтрации~\cite{extended,gudhi}. В обычной базе есть моменты тех же функций и цикломатическое число; расположение связей относительно уровней функции ими полностью не описывается. При этом относительное $H_1$ может отражать структуру ветвления дерева и не сводится к числу обычных циклов.

'''
    text+=('В основном сравнении Ridge добавление текущего TDA к начальным TDA-признакам и базе $C$ уменьшает MAE с '+num(t0)+' до '+num(t1)+
      ', то есть на '+num(relative_t,1)+'\\,\\% относительно $T_1$. Положительный знак эффекта поддержан обеими интервальными проверками. '
      'Превышение заранее заданного операционного порога при этом не установлено. '
      f'В описательных средних по семействам $T_2$ имеет меньшую ошибку, чем $T_1$, для {positive_families} из {len(family)} семейств. '
      'Это средние по 24 графам каждого семейства, без отдельных подтверждающих тестов для восьми семейств. '+'\n\n')
    text+=r'''Такой результат согласуется с использованием PH-статистик как дополнительных нелинейных функций структуры в линейной регрессии. HGB уже строит нелинейные зависимости от исходных признаков и не показывает аналогичного подтверждённого выигрыша текущего TDA. Это возможное объяснение различия между регрессорами. Оно не доказывает, что PH-координаты содержат информацию, отсутствующую во всём наборе $C$: для этого нужны сопоставленные графы или другие специально поставленные проверки.

\subsection{История наблюдений и цена прогноза}

Полезность текущего описания и полезность промежуточной истории являются разными вопросами. После включения текущих специальных признаков и истории обычных метрик согласованного положительного эффекта специальной истории не получено. Для HGB интервалы остаются слишком широкими, чтобы исключить выигрыш операционного размера во всех сравнениях. Это ограничивает вывод об истории, сохраняя наблюдаемый результат по текущему TDA для Ridge.

Таким образом, данные поддерживают условную предсказательную ценность конкретных представлений: положительный эффект текущего TDA для Ridge и описательный выигрыш покрытий при размерном переносе. Превышение операционного порога для эффекта Ridge не подтверждено: оба интервала пересекают этот порог. Прямой MC проверяет другую практическую сторону того же сравнения: оправдывает ли качество регрессора стоимость получения признаков. В изученной дешёвой задаче связности преимущество остаётся у прямого расчёта. Это совместимо с пользой многомасштабных описаний внутри отдельных регрессионных моделей.
'''
    (RESULTS/'discussion_text.tex').write_text(text,encoding='utf-8')
    record=dict(scope='Editorial interpretation of saved results; no new simulations, fitting or significance tests',
       current_TDA_Ridge_relative_MAE_reduction_percent=relative_t,
       current_TDA_Ridge_effect_joint_positive=bool(effect.joint_positive),
       descriptive_large_cover_relative_MAE_reduction_percent=gains,
       descriptive_Ridge_TDA_family_mean_improvements=positive_families,families=len(family),
       causal_mechanism_established=False,
       sources={name:hashlib.sha256((RESULTS/name).read_bytes()).hexdigest() for name in
          ('model_summary.csv','family_errors.csv','confirmation_contrasts.csv')})
    (RESULTS/'FEATURE_INTERPRETATION.json').write_text(json.dumps(record,indent=2))
    return record
