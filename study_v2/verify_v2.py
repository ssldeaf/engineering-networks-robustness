"""Fail-closed checks of the complete saved study, without selecting outcomes."""
import argparse,json,hashlib,re
from pathlib import Path
import numpy as np
import pandas as pd
from data import HERE,RESULTS,INPUT
from fit_models_v2 import feature_sets,group_splits
from core import stream_seed


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(require_article=True):
    checks=[]
    def check(condition,name):
        if not bool(condition):raise AssertionError(name)
        checks.append(name)
    lock=json.loads((RESULTS/'MODEL_LOCK.json').read_text())
    check(len(lock['models'])==32,'32 locked models')
    for name,value in lock['models'].items():check(sha(RESULTS/'predictions'/name)==value,'locked model '+name)
    for name,value in lock['inputs'].items():check(sha(INPUT/name)==value,'locked input '+name)
    amendments=json.loads((RESULTS/'SOURCE_AMENDMENTS.json').read_text()) if (RESULTS/'SOURCE_AMENDMENTS.json').exists() else []
    large=json.loads((RESULTS/'LARGE_COHORT_AMENDMENT.json').read_text()) if (RESULTS/'LARGE_COHORT_AMENDMENT.json').exists() else {}
    for freeze in ('PRE_FIT_FREEZE.json','EXTENSIONS_PREOPEN_FREEZE.json'):
        if not (RESULTS/freeze).exists():continue
        record=json.loads((RESULTS/freeze).read_text())
        for name,value in record['sha256'].items():
            path=HERE/Path(name.replace('\\','/'));current=sha(path)
            if name.replace('\\','/')=='inputs/large_graphs.json' and current==large.get('new_sha256') and value==large.get('old_sha256'):
                check(True,'documented sealed-large correction');continue
            while value!=current:
                step=next((x for x in amendments if x['file']==name and x['previous']==value),None)
                check(step is not None,'documented source chain '+freeze+' '+name)
                value=step['current']
            check(current==value,'frozen source '+freeze+' '+name)
    frames={};sizes={}
    for label,count in [('development',480),('confirmation',192),('large',72),('external',36)]:
        graphs=json.loads((INPUT/f'{label}_graphs.json').read_text());df=pd.read_csv(RESULTS/f'{label}_rows.csv');frames[label]=df
        check(len(graphs)==count and df.graph.nunique()==count and len(df)==6*count,label+' cohort counts')
        check(df.groupby('graph').size().eq(6).all(),label+' all six states')
        check(not df.duplicated(['graph','trajectory','q']).any(),label+' unique states')
        check(np.isfinite(df[['y','label_se','lower','upper']]).all().all(),label+' finite labels/bounds')
        check((df.lower<=df.upper+1e-12).all(),label+' ordered bounds')
        check((df.y>=1/df.n0-1e-12).all() and (df.y<=df.upper+1e-12).all(),label+' pathwise reference range')
        check(set(df.graph)=={g['graph'] for g in graphs},label+' rows match fixed inputs')
        check((df.n0==df.i_n).all() and (df.n0==df.c_n).all(),label+' fixed vertex denominator')
        for _,g in df.groupby('graph'):
            check((g.filter(regex='^i_').nunique(dropna=False)<=1).all(),label+' fixed initial features '+str(g.graph.iloc[0]))
        sizes[label]=[g['n'] for g in graphs]
    check(max(sizes['development'])<min(sizes['large']),'strict actual-size extrapolation')
    cols=feature_sets(frames['development'])
    check(cols==json.loads((RESULTS/'FEATURE_SETS.json').read_text()),'feature sets unchanged')
    forbidden={'y','mc1','mc8','mc32','label_se','graph','family','tier'}
    check(not any(forbidden&set(c) for c in cols.values()),'no target, MC labels or family ID in learned inputs')
    for algo in ('Ridge','HGB'):
        for s in cols:
            p=pd.read_csv(RESULTS/f'predictions/{algo}_{s}_development.csv')
            check(len(p)==4*len(frames['development']),f'{algo} {s} three CV repeats plus LFO')
            check(p[p['mode']=='CV'].groupby(['repeat','graph','trajectory','q']).size().eq(1).all(),f'{algo} {s} unique CV predictions')
            check(p[p['mode']=='LFO'].groupby('fold').family.nunique().eq(1).all(),f'{algo} {s} held-out family per LFO fold')
    for label in ('confirmation','large','external'):
        p=pd.read_csv(RESULTS/f'{label}_predictions.csv');df=frames[label]
        check(len(p)==32*len(df),label+' complete locked predictions')
        check(not p.duplicated(['model','features','graph','trajectory','q']).any(),label+' unique predictions')
        p=p.merge(df[['graph','trajectory','q','lower','upper','y']],on=['graph','trajectory','q'],validate='many_to_one',suffixes=('','_reference'))
        check(np.allclose(p.y,p.y_reference),label+' prediction targets aligned')
        check(((p.prediction>=p.lower-1e-12)&(p.prediction<=p.upper+1e-12)).all(),label+' predictions obey analytic bounds')
    test=frames['confirmation'];tg=test[['graph','family']].drop_duplicates().reset_index(drop=True)
    groups=frames['development'][['graph','family']].drop_duplicates()
    group_lookup=groups.set_index('graph').to_dict('index')
    for rep in range(200):
        path=RESULTS/f'bootstrap/{rep:03d}.npz';params=json.loads(path.with_suffix('.json').read_text())
        with np.load(path) as a:
            pred=a['prediction'];take=a['test_graph_sample']
            check(pred.shape==(2,8,len(test)) and np.isfinite(pred).all(),f'bootstrap {rep} prediction shape')
            check(np.all(pred>=test.lower.to_numpy()-1e-12) and np.all(pred<=test.upper.to_numpy()+1e-12),f'bootstrap {rep} bounded predictions')
            check(len(take)==192 and set(take)<=set(range(192)),f'bootstrap {rep} sample indices')
            check(tg.iloc[take].groupby('family').size().eq(24).all(),f'bootstrap {rep} stratified test resample')
        check(len(params['parameters'])==16,f'bootstrap {rep} saved tuning parameters')
        rng=np.random.default_rng(stream_seed(80800000,'training_bootstrap',rep));sample=[]
        for _,g in groups.groupby('family'):sample.extend(rng.choice(g.graph,len(g),replace=True))
        sub=pd.DataFrame([group_lookup[g]|{'graph':g} for g in sample])
        for train,valid in group_splits(sub,3,20000+rep):
            check(not set(sub.graph.iloc[train])&set(sub.graph.iloc[valid]),f'bootstrap {rep} duplicate G0 grouped in tuning')
    integrity=json.loads((RESULTS/'INTEGRITY_ALL.json').read_text())
    check(integrity['graphs']==780 and not integrity['isomorphic_pairs'] and not integrity['seed_collisions'],'780 distinct main graph objects and no checked seed collisions')
    check(integrity['distinct_seeds']==12480,'12480 checked primary random streams')
    inp=json.loads((RESULTS/'INDEPENDENT_INP_CHECK.json').read_text())
    check(len(inp['networks'])==36 and all(x['exact_match'] for x in inp['networks']),'36 independently checked INP endpoint multisets')
    sources=json.loads((INPUT/'EXTERNAL_SOURCES.json').read_text(encoding='utf-8'))
    check(len(sources)==36,'36 source provenance records')
    for source in sources:check(sha(INPUT/'inp'/source['name'])==source['sha256'],'pinned INP bytes '+source['name'])
    contrast=pd.read_csv(RESULTS/'confirmation_contrasts.csv')
    check(len(contrast)==8 and (RESULTS/'refit_effects.npy').exists(),'all eight primary intervals produced')
    check(np.load(RESULTS/'refit_effects.npy').shape==(200,8),'all 200 refits included in effects')
    for name in ('sequential_benchmark.csv','query_cost.csv','secondary_MC_contrasts.csv','numeric_audit_contrasts.csv',
                 'priority_sensitivity_contrasts.csv','meanfield_grid_audit.csv','control_conditional_contrasts.csv','control_benchmark.csv'):
        check((RESULTS/name).exists(),'complete secondary result '+name)
    if require_article:
        interpretation=json.loads((RESULTS/'FEATURE_INTERPRETATION.json').read_text(encoding='utf-8'))
        for name,value in interpretation['sources'].items():
            check(sha(RESULTS/name)==value,'interpretation source bytes '+name)
        root=HERE.parent/'article.tex';check(root.read_bytes()==(HERE/'article_template.tex').read_bytes(),'root article uses V2 template')
        files=[root]+list(RESULTS.glob('*.tex'));text='\n'.join(x.read_text(encoding='utf-8') for x in files)
        check('—' not in text.replace('Аннотация —','').replace('Ключевые слова —','') and '---' not in text,'no prose em dashes')
        check(not re.search(r'\[(?:РИС|ДОПОЛНИТЬ):',text),'no unfinished publication placeholders')
        cites=set(k.strip() for group in re.findall(r'\\cite\{([^}]+)\}',text) for k in group.split(','))
        refs=set(re.findall(r'\\bibitem\{([^}]+)\}',text));check(cites<=refs,'all citations defined')
        check(len(refs)>=15,'at least 15 traceable sources')
    report=dict(status='PASS',checks=len(checks),models=32,development=480,confirmation=192,large=72,engineering=36,
                refits=200,primary_contrasts=8,scope='Saved-result consistency and executable safeguards; local logs/hashes are not externally timestamped or tamper-proof.')
    (RESULTS/'VERIFICATION.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
    return report


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--before-publication',action='store_true');opt=ap.parse_args()
    verify(not opt.before_publication)
