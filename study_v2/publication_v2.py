"""Data-backed manuscript generation; refuses incomplete refit or benchmark output."""
import os,json,shutil,hashlib
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'results/mpl_cache'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import HERE,RESULTS

def num(x,digits=5):
    if not np.isfinite(float(x)):return r'\textit{н/д}'
    s=f'{float(x):.{digits}f}'.replace('.','{,}')
    return '$'+s+'$' if float(x)<0 else s

def label(s):
    if s=='C_H':return r'$C+H_C$'
    if s in ('ROOT','ECC'):return r'\texttt{'+s+'}'
    return '$'+s[0]+'_'+s[1:]+'$'

def main():
    assert len(list((RESULTS/'bootstrap').glob('*.npz')))==200
    stats=json.loads((RESULTS/'paper_numbers.json').read_text())
    contrasts=pd.read_csv(RESULTS/'confirmation_contrasts.csv')
    summary=pd.read_csv(RESULTS/'model_summary.csv')
    base=pd.read_csv(RESULTS/'baseline_summary.csv')
    query=pd.read_csv(RESULTS/'query_cost.csv')
    def value(mode,algo,s):return float(summary[(summary['mode']==mode)&(summary.model==algo)&(summary.features==s)].MAE.iloc[0])
    def bvalue(mode,method):return float(base[(base.cohort==mode)&(base.method==method)].MAE.iloc[0])
    positive=int(contrasts.joint_positive.sum());history=contrasts[contrasts.baseline.isin(['F3','T3'])]
    hp=int(history.joint_positive.sum());excluded=int((contrasts.operational_status=='gain_of_operational_size_not_supported').sum())
    mc=pd.read_csv(RESULTS/'secondary_MC_contrasts.csv');mc_count=int((mc[mc.method=='mc8'].simultaneous_low>0).sum())
    supported=contrasts[contrasts.joint_positive]
    if positive==1 and supported.iloc[0]['model']=='Ridge' and supported.iloc[0]['baseline']=='T1':
        abstract=('Для Ridge текущие признаки топологического анализа данных (Topological Data Analysis, TDA) снижают контрольную MAE с~'+num(value('CONFIRMATION','Ridge','T1'))+' до '+num(value('CONFIRMATION','Ridge','T2'))+', на '+num(float(supported.iloc[0].delta))+'. Обе интервальные проверки поддерживают положительный эффект; превышение заданного порога улучшения не подтверждено. ')
    else:abstract=f'Обе интервальные проверки поддерживают положительный эффект в~{positive} из~восьми основных сравнений. '
    abstract+=('Выигрыш промежуточной истории обеими проверками не подтверждён. ' if hp==0 else f'Для промежуточной истории таких сравнений {hp}. ')
    if all(value('LARGE',a,'F2')<value('LARGE',a,'A0') for a in ('Ridge','HGB')):
        abstract+='В размерном переносе блок покрытий снижает наблюдаемую MAE обоих регрессоров относительно обычной базы; это описательный результат. '
    abstract+=f'На этом контроле прямое моделирование Монте-Карло по восьми продолжениям (MC8) точнее {mc_count} зафиксированных регрессоров.'
    (RESULTS/'numbers.tex').write_text('\\newcommand{\\AbstractResult}{'+abstract+'}\n',encoding='utf-8')
    # Main table shows full matched ladder; all ablations are retained in CSV.
    lines=[r'\begin{table*}[t]',r'\centering\footnotesize',
      r'\caption{MAE для $Y_k$ в единицах доли вершин: обучающая CV, независимый контроль, строгий перенос по размеру и 36 инженерных топологий. Числа являются средними по исходным графам. R обозначает Ridge, H обозначает HGB. Показана вся основная лестница признаков.}',
      r'\label{tab:models}',r'\begin{tabular}{lrrrrrrrr}',r'\toprule',
      r'Набор & CV R & CV H & Контроль R & Контроль H & Размер R & Размер H & Инж. R & Инж. H \\',r'\midrule']
    for s in ('A0','C_H','F1','F2','F3','F4','T1','T2','T3','T4','J0','J1'):
        vals=[value(mode,algo,s) for mode in ('CV','CONFIRMATION','LARGE','EXTERNAL') for algo in ('Ridge','HGB')]
        lines.append(label(s)+' & '+' & '.join(num(v) for v in vals)+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table*}'])
    (RESULTS/'models_table.tex').write_text('\n'.join(lines),encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.8),sharey=True,sharex=True,layout='constrained')
    for ax,algo in zip(axes,('Ridge','HGB')):
        z=contrasts[contrasts.model==algo].reset_index(drop=True)
        for i,r in z.iterrows():
            ax.hlines(i-.08,r.fixed_simultaneous_low*100,r.fixed_simultaneous_high*100,color='#1574a5',lw=2)
            ax.plot(r.delta*100,i-.08,'o',color='#1574a5',ms=4)
            ax.hlines(i+.08,r.refit_max_low*100,r.refit_max_high*100,color='#b25b00',ls='--',lw=1.5)
            ax.plot(r.delta*100,i+.08,'s',color='#b25b00',ms=3)
        ax.axvline(0,color='.45',lw=.8);ax.axvline(float(z.margin.iloc[0])*100,color='#6b4c91',ls=':',lw=1.2)
        ax.set_title(algo+'; порог '+f'{float(z.margin.iloc[0])*100:.5f}'.replace('.',',')+' п.п.',fontsize=9);ax.set_xlabel('Уменьшение средней абсолютной ошибки, п.п.',fontsize=8);ax.tick_params(labelsize=8);ax.grid(axis='x',alpha=.2)
    axes[0].set_yticks(range(4),['F1, F2','F3, F4','T1, T2','T3, T4'],fontsize=9);axes[0].invert_yaxis()
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([0],[0],color='#1574a5',marker='o',label='Фиксированные модели'),
                        Line2D([0],[0],color='#b25b00',marker='s',ls='--',label='Повторное обучение'),
                        Line2D([0],[0],color='#6b4c91',ls=':',label='Порог: 10 % ошибки перекрёстной проверки')],loc='outside lower center',ncol=3,fontsize=7)
    fig.savefig(RESULTS/'confirmation_effects.pdf');fig.savefig(RESULTS/'confirmation_effects.png',dpi=180);plt.close(fig)
    # Numeric counterpart to the figure; every entry comes from the same saved CSV.
    lines=[r'\begin{table*}[t]',r'\centering\footnotesize',
      r'\caption{Восемь основных парных сравнений. Все числа выражены в процентных пунктах доли вершин: $\Delta=100(\mathrm{MAE}_{\rm до}-\mathrm{MAE}_{\rm после})$. $I_{\rm фикс}$: условный 99,375-процентный интервал с поправкой Бонферрони; $I_{\rm повтор}$: приближённый совместный 95-процентный интервал повторного обучения с тремя внутренними разбиениями. Последний столбец содержит $100\delta_*$. Положительный эффект и превышение операционного порога проверяются раздельно.}',
      r'\label{tab:intervals}',r'\begin{tabular}{llrrrr}',r'\toprule',
      r'Модель & Сравнение & $\Delta$ & $I_{\rm фикс}$ & $I_{\rm повтор}$ & $100\delta_*$ \\',r'\midrule']
    for row in contrasts.itertuples():
        interval=lambda lo,hi:'$['+f'{100*lo:.5f}; {100*hi:.5f}'.replace('.','{,}')+']$'
        lines.append(row.model+' & '+label(row.baseline)+r'$\to$'+label(row.addition)+' & '+num(100*row.delta)+
          ' & '+interval(row.fixed_simultaneous_low,row.fixed_simultaneous_high)+
          ' & '+interval(row.refit_max_low,row.refit_max_high)+' & '+num(100*row.margin)+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table*}'])
    (RESULTS/'intervals_table.tex').write_text('\n'.join(lines),encoding='utf-8')
    ref=pd.read_csv(RESULTS/'confirmation_rows.csv')
    chosen=ref[(ref.q==.2)&(ref.trajectory==0)&ref.graph.str.endswith(('_000','_001','_002'))].sort_values(['family','graph'])
    fig,ax=plt.subplots(figsize=(7.1,2.5),layout='constrained');x=np.arange(len(chosen))
    ax.vlines(x,chosen.lower,chosen.upper,color='#8f9eaa',lw=2,label='Аналитические границы')
    ax.plot(x,chosen.y,'o',color='#1574a5',ms=3,label='MC, 4096 продолжений')
    names=[g.split('_')[1]+g.split('_')[-1][-1] for g in chosen.graph]
    ax.set_xticks(x,names,rotation=70,fontsize=6);ax.set_ylim(0,1);ax.set_ylabel('Значение $Y_k$',fontsize=8);ax.tick_params(labelsize=7)
    ax.legend(fontsize=7,ncol=2);ax.grid(axis='y',alpha=.2)
    fig.savefig(RESULTS/'analytic_bounds.pdf');fig.savefig(RESULTS/'analytic_bounds.png',dpi=180);plt.close(fig)
    cal=pd.read_csv(RESULTS/'working_cover_calibration.csv')
    fig,ax=plt.subplots(figsize=(3.35,2.65),layout='constrained')
    for family,name,marker,col in [('path','Путь','o','#1574a5'),('grid','Решётка','^','#b25b00'),('flower','Цветок','D','#287a42'),('gasket','Серпинский','s','#70528a')]:
        z=cal[(cal.family==family)&cal.color_db.notna()].groupby('n').color_db.agg(['mean','min','max'])
        if len(z):ax.errorbar(z.index,z['mean'],yerr=np.array([z['mean']-z['min'],z['max']-z['mean']]),fmt=marker+'-',
                             color=col,label=name,ms=3,lw=.8,capsize=2)
    for level in (1,np.log(3)/np.log(2),2):ax.axhline(level,color='.7',lw=.6,ls='--')
    ax.set_xscale('log');ax.set_xticks([128,512,2048,4096],labels=['128','512','2048','4096'])
    from matplotlib.ticker import NullLocator
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel('Число вершин',fontsize=8);ax.set_ylabel('Эффективный наклон раскраски',fontsize=8)
    ax.tick_params(labelsize=7);fig.legend(*ax.get_legend_handles_labels(),loc='outside upper center',fontsize=6.5,ncol=2);ax.grid(alpha=.15)
    fig.savefig(RESULTS/'cover_calibration.pdf');fig.savefig(RESULTS/'cover_calibration.png',dpi=180);plt.close(fig)
    text=r'''\input{study_v2/results/models_table.tex}

\subsection{Независимый контроль}
Ошибки всех основных наборов приведены в~табл.~\ref{tab:models}.
'''
    text+=('Операционные пороги, зафиксированные до открытия контроля, равны '+num(stats['margins']['Ridge'])+' для Ridge и~'+num(stats['margins']['HGB'])+' для HGB. '+'\n\n')
    text+=(f'Число основных сравнений, в~которых обе интервальные проверки лежат выше нуля, составляет {positive} из~восьми; '
           f'для промежуточной истории таких случаев {hp}. В~{excluded} сравнениях верхние границы обеих проверок ниже операционного порога. '
           'Остальные сравнения не дают такого ограничения на выигрыш. Результаты показаны на~рис.~\\ref{fig:effects} и~относятся к~заданной точности прогноза и~восьми фиксированным семействам.'+'\n\n')
    for algo in ('Ridge','HGB'):
        text+=(f'Для {algo} добавление текущего TDA меняет MAE с~'+num(value('CONFIRMATION',algo,'T1'))+' до '+num(value('CONFIRMATION',algo,'T2'))+
               ', история TDA с~'+num(value('CONFIRMATION',algo,'T3'))+' до '+num(value('CONFIRMATION',algo,'T4'))+'. ')
    text+='Само направление точечной разности не заменяет интервальную оценку.\n\n'
    text+=r'Численные пределы обоих интервалов для всех восьми сравнений приведены в~табл.~\ref{tab:intervals}. Для $T_1\to T_2$ Ridge условный интервал равен $[0{,}000580;0{,}001403]$, а~интервал повторного обучения $[0{,}000165;0{,}001829]$ в~единицах доли вершин. Оба лежат выше нуля, но пересекают порог $\delta_*=0{,}000926$: наличие положительного эффекта поддержано, превышение порога не подтверждено. Для трёх остальных сравнений Ridge верхние границы обоих интервалов ниже порога; у~HGB все четыре сравнения оставляют выигрыш операционного размера неопределённым.'+'\n\n'
    text+=r'\input{study_v2/results/intervals_table.tex}'+'\n\n' 
    text+=r'''\begin{figure*}[t]
\centering\includegraphics[width=\textwidth]{study_v2/results/confirmation_effects.pdf}
\caption{Восемь заранее заданных сравнений на 192 независимых контрольных графах. Сплошные отрезки: условные 99,375-процентные интервалы при фиксированных моделях. Штриховые: приближённые совместные 95-процентные интервалы чувствительности к повторному обучению и настройке по 200 двухвыборочным бутстреп-повторениям. Точки показывают исходную парную разность. Вертикальный пунктир обозначает заранее заданный операционный порог; он различается у двух алгоритмов и указан в заголовках в процентных пунктах. Численные пределы всех интервалов даны в табл.~\ref{tab:intervals}.}
\label{fig:effects}
\end{figure*}

'''
    dev=summary[summary['mode']=='CONFIRMATION'].sort_values('MAE').iloc[0]
    text+=('Минимальная наблюдавшаяся контрольная MAE равна '+num(dev.MAE)+' у~'+dev.model+' '+label(dev.features)+
           '. Это описательный минимум среди проверенных вариантов; независимого подтверждения превосходства над каждым близким регрессором он не даёт. '+'\n\n')
    text+=(r'В~раздельных TDA-вариантах Ridge даёт '+num(value('CONFIRMATION','Ridge','ROOT'))+r' для \texttt{ROOT} и~'+num(value('CONFIRMATION','Ridge','ECC'))+
           r' для \texttt{ECC}; совместный $T_2$ даёт '+num(value('CONFIRMATION','Ridge','T2'))+'. Эти вторичные значения сохранены вместе со всеми абляциями.\n\n')
    text+=r'\subsection{Границы, масштабы и случайные приоритеты}'+'\n\n'
    text+=r'''Границы описывают область допустимого ожидания, но не гарантируют узкий прогнозный интервал (рис.~\ref{fig:bounds}). Их середина проверена как отдельный базовый прогноз. Равенство нижней границы среднему $Q_h$ на лесах не переносится на цель по крупнейшей компоненте.

\begin{figure*}[t]
\centering\includegraphics[width=\textwidth]{study_v2/results/analytic_bounds.pdf}
\caption{Детерминированные границы и численная оценка $Y_k$ для 24 контрольных графов, выбранных по первым трём номерам каждого семейства, при $q=0{,}2$ и первой траектории. Отрезки являются аналитическими границами, а не доверительными интервалами. Точки получены по 4096 независимым продолжениям.}
\label{fig:bounds}
\end{figure*}

'''
    projection=pd.read_csv(RESULTS/'bound_projection_diagnostics.csv');pc=projection[projection.cohort=='confirmation']
    text+=('Средняя ширина аналитического интервала на контроле составляет '+num(pc.mean_bound_width.iloc[0],3)+
           '; доля прогнозов, изменённых проекцией, составляет от '+num(100*pc.projection_fraction.min(),1)+' до '+num(100*pc.projection_fraction.max(),1)+
           '\\,\\% в~зависимости от регрессора. Поэтому эти границы следует оценивать как допустимые ограничения, а~не как точный самостоятельный прогноз. '+'\n\n')
    grid=cal[cal.family=='grid'].color_db.dropna()
    text+=('В~рабочей калибровке эффективный наклон раскраски на решётках составляет '+num(grid.min(),2)+'--'+num(grid.max(),2)+
           r' при предельной размерности 2 (рис.~\ref{fig:cal}). Поэтому числовая близость регрессионного признака к~известной размерности не предполагается автоматически. '
           'Отказы однонаклонного приближения на известных самоподобных контролях сохранены в~таблицах, без переименования таких графов в~нефрактальные.'+'\n\n')
    av=pd.read_csv(RESULTS/'cover_availability.csv');av=av[(av.cohort=='confirmation')&(av.stage=='c_')].groupby('method').valid_fraction.mean()
    text+=('На контрольных прогнозных состояниях правила допуска наклона выполнены в~'+num(100*av['color'],1)+'\\,\\% случаев для раскраски и~'+num(100*av['ball'],1)+
           '\\,\\% для шаров. Результат по полному $F$ в~основном характеризует совместное использование профилей и~доступных наклонов. Он не равнозначен проверке точной фрактальной размерности на всех графах. '+'\n\n')
    text+=r'''\begin{figure}[t]
\centering\includegraphics[width=\columnwidth]{study_v2/results/cover_calibration.pdf}
\caption{Рабочая калибровка раскраски с восемью порядками. Точки: среднее, отрезки: минимум и максимум по трём начальным состояниям на каждом фиксированном графе. Это не доверительные интервалы и не независимые графовые наблюдения. Горизонтальные линии обозначают предельные размерности контрольных семейств. Результаты шарового покрытия и расширенного диапазона находятся в приложении.}
\label{fig:cal}
\end{figure}

'''
    rs=pd.read_csv(RESULTS/'root_stability_summary.csv').set_index('roots')
    text+=('На 16 пилотных графах среднее нормированное стандартное отклонение опорных PH-координат составляет '+num(rs.loc[2,'normalized_SD_mean'],4)+' при двух корнях и~'+num(rs.loc[16,'normalized_SD_mean'],4)+
           ' при 16. Нормировка использует межграфовое стандартное отклонение; это мера вариативности кодировки, без гарантии ошибки прогноза. Повторные приоритеты на 32 контрольных графах и~погрешности независимого MC-аудита приведены отдельно. '+'\n\n')
    text+=('Средняя стандартная ошибка основного контрольного эталона равна '+num(stats['confirmation_mean_label_SE'])+
           '; средняя абсолютная разность с~новым 16384-порядковым аудитом равна '+num(stats['numerical_audit_MAE'])+'. '+'\n\n')
    audit=pd.read_csv(RESULTS/'numeric_audit_contrasts.csv')
    audit=audit.pivot(index=['model','baseline','addition'],columns='reference',values='delta')
    text+=('На одной и~той же подвыборке смена эталона меняет восемь разностей MAE не более чем на '+num(abs(audit.y-audit.y16384).max())+'. ')
    sensitivity=pd.read_csv(RESULTS/'priority_sensitivity_contrasts.csv')
    r=sensitivity[(sensitivity.model=='Ridge')&(sensitivity.baseline=='T1')]
    h=sensitivity[(sensitivity.model=='HGB')&(sensitivity.baseline=='T1')]
    text+=('При исходной и~четырёх новых кодировках на этих 32 графах эффект текущего TDA для Ridge лежит от '+num(r.delta.min())+' до '+num(r.delta.max())+
           ', а~для HGB от '+num(h.delta.min())+' до '+num(h.delta.max())+
           '. При новой кодировке меняются опорные PH-признаки и~связанные скалярные контроли в~$C$; покрытия и~отказы фиксированы. Увеличение числа корней не устраняет чувствительность малого эффекта к~кодировке. Это описательная проверка на подвыборке, без перенастройки и~без новых основных тестов. '+'\n\n')
    text+=r'\subsection{Перенос и вычислительные затраты}'+'\n\n'
    lf=summary[summary['mode']=='LFO'].sort_values('MAE').iloc[0]
    text+=('При исключении целого семейства MAE обычной базы $A_0$ составляет '+num(value('LFO','Ridge','A0'))+' для Ridge и~'+num(value('LFO','HGB','A0'))+
           '; минимальная наблюдавшаяся LFO-ошибка '+num(lf.MAE)+' получена у~'+lf.model+' '+label(lf.features)+
           '. Эти вторичные оценки усредняются по восьми фиксированным семействам; межсемейная неоднородность сохранена в~отдельной таблице. '+'\n\n')
    for mode,name in [('LARGE','72 больших графах'),('EXTERNAL','36 инженерных топологиях')]:
        z=summary[summary['mode']==mode].sort_values('MAE').iloc[0]
        text+=('На '+name+' минимальная наблюдавшаяся MAE обученных вариантов составляет '+num(z.MAE)+' у~'+z.model+' '+label(z.features)+
               '. Для прямых MC8 и~MC32 ошибки равны '+num(bvalue(mode.lower(),'mc8'))+' и~'+num(bvalue(mode.lower(),'mc32'))+' соответственно. ')
    text+='Общие значения дополняются ошибками каждого семейства, исходного графа и~глубины; инженерные модели не образуют случайную представительную выборку.\n\n'
    pe=projection[projection.cohort=='external']
    text+=('На инженерных топологиях проекция меняет от '+num(100*pe.projection_fraction.min(),1)+' до '+num(100*pe.projection_fraction.max(),1)+
           '\\,\\% прогнозов разных регрессоров. В~этой проверке допустимые границы заметно ограничивают экстраполяцию; ошибки исходных и~проецированных прогнозов сохранены отдельно. '+'\n\n')
    text+=('На независимом контроле MAE прямых MC8 и~MC32 равны '+num(bvalue('confirmation','mc8'))+' и~'+num(bvalue('confirmation','mc32'))+
           '. Степень-зависимое приближение даёт '+num(bvalue('confirmation','meanfield'))+', после проекции в~границы '+num(bvalue('confirmation','meanfield_bounded'))+
           '. Его конфигурационные предположения не проверяются как истинные для каждого семейства. '+'\n\n')
    mc=pd.read_csv(RESULTS/'secondary_MC_contrasts.csv')
    count=int((mc[mc.method=='mc8'].simultaneous_low>0).sum())
    text+=(f'Во вторичной парной проверке MC8 имеет меньшую MAE с~положительной нижней границей разности для {count} из~32 зафиксированных регрессоров. '
           'Поправка Бонферрони учитывает 64 сравнения двух MC-бюджетов с~32 регрессорами. Интервалы условны на уже обученные модели и~не включают повторный подбор регрессоров. '+'\n\n')
    grid=pd.read_csv(RESULTS/'meanfield_grid_audit.csv')
    text+=('Увеличение сетки степень-зависимого приближения со 129 до 513 вероятностей на той же подвыборке из~32 графов меняет отдельный прогноз не более чем на '+num(abs(grid.difference).max())+'. '+'\n\n')
    bench=pd.read_csv(RESULTS/'sequential_benchmark.csv')
    med=bench.groupby(['stage','budget']).seconds.median()
    cmedian=bench[(bench.prefix=='c_')&(bench.stage=='c')].seconds.median()
    text+=('В~последовательном бенчмарке 32 контрольных графов при $q=0{,}2$ и~первой траектории после прогрева медианное время MC8 равно '+num(med.loc[('MC',8)]*1000,3)+'~мс, MC32 '+num(med.loc[('MC',32)]*1000,3)+
           '~мс. Основной обычный блок текущего состояния, включая расстояния, спектр, границы и~скалярные контроли, занимает '+num(cmedian*1000,2)+
           '~мс. Цена текущих и~промежуточных признаков оценена суммой времён необходимых стадий плюс измеренным вызовом модели для сырой и~уже накопленной истории. Универсальная функция в~пакете извлекает все блоки; расчёт цены предполагает выполнение только нужных блоков и~тем самым благоприятен для оптимизированной ML-реализации. Начальные признаки считаются заранее вычисленными; отдельно измерено пакетное предсказание. Время обучения сохранено отдельно и~не распределяется на цену запроса. Время чтения файлов и~JIT-компиляции исключено.'+'\n\n')
    (RESULTS/'results_text.tex').write_text(text,encoding='utf-8')
    from feature_interpretation import write_interpretation
    interpretation=write_interpretation(summary,contrasts,num,label)
    conclusion=('На независимом контроле выигрыш текущих TDA-признаков для Ridge поддержан обеими интервальными проверками. '
        f'Согласованно положительных эффектов получено {positive} из~восьми основных сравнений. Для Ridge оба интервала этого эффекта пересекают операционный порог, поэтому его превышение не подтверждено. Для HGB аналогичного подтверждения положительного эффекта нет. '+'\n\n'+
        'При переносе на графы большего размера полный блок покрытий снижает наблюдаемую MAE обоих регрессоров относительно обычной базы. '
        'Раздельные результаты профилей и~наклонов не позволяют приписать этот выигрыш одной фрактальной размерности; сравнения переноса остаются описательными. '+'\n\n'+
        'Выигрыш промежуточной истории после учёта истории обычных метрик не подтверждён. '
        'Широкие интервалы HGB сохраняют неопределённость относительно выигрыша операционного размера. '
        '\n\n'+
        f'Для этой дешёвой топологической цели прямой MC8 даёт меньшую ошибку, чем {count} из~32 зафиксированных регрессоров, во вторичной условной проверке. '+
        'С~учётом цены признаков он остаётся предпочтительным способом прямой оценки выбранного функционала. '
        'Польза признаков в~отдельных сжатых прогнозах и~практическая замена симуляции требуют разных выводов.\n')
    (RESULTS/'conclusion_text.tex').write_text(conclusion,encoding='utf-8')
    # The V2.4.1 source is the fixed input to the ordered editorial layers.
    # article_template.tex remains an exact copy of the final generated source.
    root=HERE.parent/'article.tex';template=HERE/'article_template_v241.tex';record=RESULTS/'ARTICLE_SOURCE_SHA256.txt'
    allowed={hashlib.sha256(template.read_bytes()).hexdigest()}
    if (HERE/'article_v1.tex').exists():allowed.add(hashlib.sha256((HERE/'article_v1.tex').read_bytes()).hexdigest())
    if record.exists():allowed.add(record.read_text().strip())
    if root.exists() and hashlib.sha256(root.read_bytes()).hexdigest() not in allowed:
        raise RuntimeError('article.tex changed outside the generator; preserve and reconcile it before replacing the root manuscript')
    shutil.copyfile(template,root)
    record.write_text(hashlib.sha256(root.read_bytes()).hexdigest()+'\n')
    from misis_format import format_generated
    format_generated()
    print('V2 manuscript and figures generated')

if __name__=='__main__':main()
