"""Keep the post-confirmation exploratory estimator separate from primary tests."""
import html
import numpy as np
import pandas as pd
from data import HERE,RESULTS


def main():
    d=pd.read_csv(RESULTS/'control_by_graph.csv');meta=pd.read_csv(RESULTS/'control_metadata.csv');cost=pd.read_csv(RESULTS/'control_benchmark.csv')
    mean=d.groupby(['family','method'])[['MSE','variance']].mean();out=[]
    per_cost=cost.pivot(index=['graph','family'],columns='method',values='seconds')
    cold=cost.pivot(index=['graph','family'],columns='method',values='cold_seconds')
    for family in sorted(d.family.unique()):
        z=meta[meta.family==family];degenerate=bool((z.raw_variance<1e-28).all())
        t=per_cost.xs(family,level='family');c=cold.xs(family,level='family')
        out.append(dict(family=family,graphs=len(z),MSE_MC32=mean.loc[family,'MC32'].MSE,MSE_CV=mean.loc[family,'CV16+32'].MSE,
          ratio_MSE_CV_MC32=np.nan if degenerate else mean.loc[family,'CV16+32'].MSE/mean.loc[family,'MC32'].MSE,
          ratio_MSE_CV_MC64=np.nan if degenerate else mean.loc[family,'CV16+32'].MSE/mean.loc[family,'MC64'].MSE,
          median_rho=z.rho.median(),median_warm_cost_ratio_MC64=float((t['CV16+32']/t.MC64).median()),
          median_cold_cost_ratio_MC64=float((c['CV16+32']/c.MC64).median())))
    s=pd.DataFrame(out);s.to_csv(RESULTS/'control_report_summary.csv',index=False)
    content='''<h1>Контрольная переменная: отдельный поисковый опыт</h1>
<p>Этот метод добавлен после открытия основного контроля. Он не входил в восемь основных сравнений, не менял признаки или настройку регрессоров и не является независимым подтверждением заранее заявленного результата. Использованы 32 новых графа восьми семейств и 12 отдельных контролей: пути, звёзды и случайные деревья. Для каждого случая q=0,2 и первая траектория зафиксированы заранее в CV_PROTOCOL.txt.</p>
<h2>Конструкция и проверка</h2><p>A обозначает среднюю будущую долю LCC по равномерной перестановке всех m связей. Выбирается остовный лес F; по той же перестановке вычисляется среднее Q = Σ|Cᵢ|²/n₀² внутри F. Удаление связи вне леса не меняет контрольный граф. Точное E[Q] получается из формулы нижней границы с расстояниями в лесу и исходным числом всех m единиц отказа.</p>
<p>Оценка равна Ā − β(Q̄ − E[Q]). Коэффициент β рассчитывается по 16 отдельным пилотным перестановкам, ограничивается интервалом [−3;3] и применяется к 32 новым перестановкам. При нулевой пилотной дисперсии β=0. Условно на независимом пилоте оценка несмещённая; улучшение дисперсии не гарантировано. При фиксированном β её дисперсия равна (Var A + β² Var Q − 2β Cov(A,Q))/32.</p>
<p>Выбор леса детерминирован для данного кодирования: BFS из вершины максимальной степени, совпадения разрешаются по ID. Проверены точные перестановки путей, звёзд, циклов, несвязного графа и параллельных связей. Классический метод контрольных переменных и применение границ к сетевой надёжности существовали задолго до этого исследования; приоритет конструкции не установлен.</p>
<h2>Данные и результат</h2><p>На каждом из 44 графов выполнены 100 парных повторов CV16+32 и MC16/32/64 с отдельным эталоном из 65536 перестановок. Внутри повтора основные перестановки совпадают у сравниваемых оценок, пилот независим. Таблица усредняет MSE по четырём графам семейства; отношения MSE являются отношениями этих средних. Цены показаны медианами отношений по тем же графам. Значение меньше единицы означает меньшую ошибку или меньшую цену.</p>'''
    content+=s.to_html(index=False,float_format=lambda x:f'{x:.6g}',border=0,na_rep='н/д')
    content+='''<p>В большинстве общих семейств результат не даёт устойчивого выигрыша над MC64 по ошибке. Выигрыш по сравнению с MC32 на части деревьев следует оценивать вместе с ценой 16 пилотных перестановок, второго процесса объединения компонент и расчёта точного контрольного ожидания. Корреляция с величиной интереса объясняет неоднородность, но не является гарантией для нового графа.</p>
<p>В звёздах целевая величина при этом механизме не зависит от порядка отказов. Отношения MSE к машинному округлению для них не определяются. «н/д» не означает пропавший эксперимент.</p>
<h2>Стоимость и ограничения</h2><p>Холодная цена включает построение леса и вычисление E[Q]; при повторных оценках того же состояния эту подготовку можно кешировать. Для измерения скорости после окончания основных рабочих процессов использован perf_counter с прогревом, пакетированием до достаточной длительности и тремя повторениями. Первоначальные process_time-замеры сохранены в сырых данных, но имеют слишком грубое разрешение на Windows и не используются для выводов о скорости.</p>
<p>Эмпирическая MSE измеряется относительно конечного общего эталона и включает его погрешность. Интервалы в control_conditional_contrasts.csv условны на фиксированном графе и эталоне, используют повторы симуляции и не скорректированы на все сравнения. Они не являются интервалами переноса на популяцию сетей. Пилотная оценка β может ухудшить результат; адаптивного правила выбора метода по этим же данным не предложено.</p>
<p>Файлы: CV_PROTOCOL.txt; control_variate.py; test_control_variate.py; results/control_estimates.csv; control_metadata.csv; control_by_graph.csv; control_conditional_contrasts.csv; control_benchmark.csv. Литература и пределы проверки: LITERATURE_AUDIT.txt, Szechtman2003 и Fishman1986.</p>'''
    style='body{font:16px/1.55 Segoe UI,Arial,sans-serif;max-width:1300px;margin:32px auto;padding:0 24px;color:#17212b}table{border-collapse:collapse;font-size:12px;width:100%}td,th{border-bottom:1px solid #ccd5de;padding:8px;text-align:right}th{background:#edf1f4}h2{margin-top:32px}'
    (HERE/'CONTROL_REPORT.html').write_text('<!doctype html><html lang="ru"><meta charset="utf-8"><title>Контрольная переменная</title><style>'+style+'</style>'+content+'</html>',encoding='utf-8')
    print('Exploratory control-variate report generated',flush=True)


if __name__=='__main__':main()
