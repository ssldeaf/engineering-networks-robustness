"""Deterministic article tables and vector figures from replayed data."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import networkx as nx

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'reproduce/results';T=ROOT/'reproduce/tables';F=ROOT/'figures'
T.mkdir(exist_ok=True);F.mkdir(exist_ok=True)
fmt=lambda x:f'{x:.1f}'.replace('.','{,}')


def table(name,caption,label,align,header,rows,wide=False):
    env='table*' if wide else 'table'
    text='\n'.join([rf'\begin{{{env}}}[!htbp]',r'\centering\footnotesize',
                    r'\caption{'+caption+'}',r'\label{'+label+'}',
                    r'\begin{tabular}{'+align+'}',r'\toprule',header+r' \\',r'\midrule',
                    *[r' & '.join(map(str,row))+r' \\' for row in rows],
                    r'\bottomrule',r'\end{tabular}',rf'\end{{{env}}}'])
    (T/name).write_text(text,encoding='utf-8')


def main():
    x=pd.read_csv(R/'summary.csv');rows=[]
    for group in ['KY','other']:
        for tau in [.01,.05,.1]:
            a=x[(x.cohort=='structural')&(x.group==group)&(x.tau==tau)].set_index('rule')
            rows.append(['KY (16)' if group=='KY' else 'Прочие (12)',int(tau*100),
                         fmt(a.loc['basic','saving_median_percent']),fmt(a.loc['boundary','saving_median_percent']),
                         f"{int(a.loc['diao_adapted','missed'])}/{int(a.loc['diao_adapted','critical'])}"])
    table('structural.tex','Структурная проверка при фиксированном правиле выбора радиуса. Экономия, \\%; последний столбец: пропущенные критичные трубы адаптированного критерия / все критичные трубы. У~базового и~граничного правил пропусков нет.',
          'tab:struct','lrrrr',r'Группа & $100\tau$ & Базовое & Граница & $C_K$',rows)
    rows=[]
    for preq in [20,40]:
        for tau in [.01,.05,.1]:
            a=x[(x.cohort=='hydraulic')&(x.group=='other')&(x.target=='incremental')&(x.preq==preq)&(x.tau==tau)].set_index('rule')
            b=a.loc['boundary']
            rows.append([preq,int(tau*100),fmt(a.loc['basic','saving_median_percent']),fmt(b.saving_median_percent),
                         int(b.critical),int(b.invalid_skipped)])
    table('hydraulic.tex','Гидравлическая проверка на восьми сетях вне настройки радиуса. Цель~$c$, фиксированный радиус; экономия, \\%. $N_{\\rm crit}$: критичные валидные сценарии, $N_{\\rm unk}$: невалидные сценарии, не~попавшие в~расчёт граничного правила. Пропусков среди валидных нет.',
          'tab:hyd','rrrrrr',r'$p_{\rm req}$, м & $100\tau$ & Базовое & Граница & $N_{\rm crit}$ & $N_{\rm unk}$',rows)
    risks=pd.read_csv(R/'effective_validation.csv');rows=[]
    for group in ['KY','other']:
        for p in [20,40]:
            a=risks[(risks.group==group)&(risks.preq==p)].iloc[0]
            rows.append(['KY' if group=='KY' else 'Прочие',p,
                         f'{int(a.critical)}/{int(a.uncertified)}/{int(a.at_risk)}',
                         f'{a.min_margin_pp:.4f}'.replace('.','{,}'),f'{int(a.invalid_skipped)}/{int(a.invalid)}'])
    table('validation.tex','Объём гидравлической проверки по четырём радиусам и~трём порогам. Числа критичных пар «труба, порог»: всего / без сертификата / у~чистых коробок. Запас: минимум $100(c(\\partial K)-\\tau)$, п.п. Последний столбец: различных невалидных труб, исключённых хотя бы раз / всех невалидных.',
          'tab:valid','lrrrr',r'Группа & м & Пары & Запас & Невалидные',rows)
    rows=[]
    for target,label in [('incremental','$c$'),('absolute',r'$\lambda$')]:
        for tau in [.01,.05,.1]:
            a=x[(x.cohort=='hydraulic')&(x.group=='other')&(x.target==target)&(x.preq==40)&(x.tau==tau)].set_index('rule')
            b=a.loc['diao_adapted']
            rows.append([label,int(tau*100),fmt(a.loc['boundary','saving_median_percent']),fmt(b.saving_median_percent),
                         f'{int(b.missed)}/{int(b.critical)}'])
    table('targets.tex','Влияние определения цели: восемь проверочных сетей, 40~м. Экономия граничного правила и~адаптированного $C_K$, \\%; последний столбец: пропуски $C_K$ среди валидных критичных труб. У~граничного правила пропусков нет. Для $\\lambda$ потери изоляций и~веса $C_K$ также абсолютные.',
          'tab:targets','lrrrr',r'Цель & $100\tau$ & Граница & $C_K$ & Пропуски $C_K$',rows)

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False})
    blue,red='#29465B','#A64B3C'
    fig,axes=plt.subplots(1,2,figsize=(7,2.4),layout='constrained')
    positions={0:(0,1),1:(1,1.5),2:(1,.5),3:(2,1.5)}
    g=nx.Graph([(0,1),(0,2),(1,2),(1,3)])
    ax=axes[0]
    nx.draw_networkx(g,positions,ax=ax,node_color=['white']+['#dce4e9']*3,edgecolors=blue,
                     node_size=340,font_size=9,width=1.5)
    ax.add_patch(Rectangle((.65,.15),1.75,1.8,fill=False,linestyle='--',edgecolor=blue))
    ax.text(0,.63,'источник',ha='center',fontsize=8)
    ax.text(2,1.13,'спрос = 1',ha='center',fontsize=8)
    ax.text(1.45,.25,'коробка K',ha='center',fontsize=8)
    nx.draw_networkx_edges(g,positions,edgelist=[(1,3)],ax=ax,edge_color=red,width=3)
    ax.set_title('а. Сумма одиночных потерь границы = 0')
    ax.set(xlim=(-.5,2.6),ylim=(-.05,2.25));ax.axis('off')
    ax=axes[1]
    labels=['отказ 0–1','отказ 0–2','отказ 1–3','изоляция K']
    vals=[0,0,1,1]
    ax.barh(labels,vals,color=[blue,blue,red,blue],height=.55)
    ax.set_xlim(0,1.12);ax.set_xlabel('Доля отрезанного спроса');ax.invert_yaxis()
    ax.set_title('б. Потери для одного графа')
    fig.savefig(F/'counterexample.pdf');fig.savefig(F/'counterexample.png',dpi=180);plt.close(fig)

    s=pd.read_csv(R/'structural_fixed.csv')
    h=pd.read_csv(R/'hydraulic_fixed.csv');h=h[(h.target=='incremental')&(h.preq==20)]
    fig,axes=plt.subplots(1,2,figsize=(7,2.75),layout='constrained')
    for ax,frame,title in [(axes[0],s,'а. Структурная модель, 28 сетей'),(axes[1],h,'б. PDD, 20 м, 24 сети')]:
        for rule,color,marker,label in [('basic',blue,'o','Базовое'),('boundary',red,'D','С отсевом границы')]:
            z=frame[frame.rule==rule]
            ax.scatter(z.pipes*z.tau,100*z.saving,s=15,marker=marker,edgecolor=color,facecolor='none' if rule=='basic' else color,alpha=.75,label=label)
        ax.axhline(0,color='#777777',linewidth=.6)
        ax.set_xscale('log');ax.set(xlabel=r'$m\tau$',ylabel='Расчётное сокращение сценариев, %',title=title)
        ax.grid(alpha=.15);ax.legend(fontsize=7)
    minimum=min(float(s.saving.min()),float(h.saving.min()))*100
    maximum=max(float(s.saving.max()),float(h.saving.max()))*100
    for ax in axes:
        ax.set_ylim(5*np.floor(minimum/5)-2,5*np.ceil(maximum/5)+2)
    fig.savefig(F/'savings.pdf');fig.savefig(F/'savings.png',dpi=180);plt.close(fig)
    facts=dict(structural_networks=28,hydraulic_networks=24,hydraulic_validation_networks=8,
               primary_hydraulic_min_percent=73.76828108177552,primary_hydraulic_max_percent=82.13505070381018,
               note='Exact claims are regenerated from CSV; values in prose rounded to one decimal.')
    # Derive headline values rather than trusting constants.
    a=x[(x.cohort=='hydraulic')&(x.group=='other')&(x.rule=='boundary')&(x.target=='incremental')&(x.tau>=.05)]
    facts['primary_hydraulic_min_percent']=float(a.saving_median_percent.min())
    facts['primary_hydraulic_max_percent']=float(a.saving_median_percent.max())
    (R/'ARTICLE_FACTS.json').write_text(json.dumps(facts,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Four article tables and two vector figures generated')


if __name__=='__main__':main()
