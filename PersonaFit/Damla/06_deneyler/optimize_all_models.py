"""Resumable exploratory hyperparameter search, on frozen development participants.
Requires compare_all_models.py and experiment_extended_ablation.py in same directory.
Shortlisting uses earlier development OOF: results are NOT independent nested CV.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import argparse, hashlib, inspect, json, warnings
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score,
    balanced_accuracy_score, matthews_corrcoef, precision_score, recall_score,
    confusion_matrix, brier_score_loss, mean_absolute_error, mean_squared_error)
from compare_all_models import models, select
from experiment_extended_ablation import ranks, sha

FAMILIES=('linear','elastic','tree','rf','extra','gb','xgb','lgbm','cat','svm','knn')
KEYS=['participant','date','fatigue']
# Two alternatives to benchmark settings for each model and task.
GRID={
 'linear':([{'C':.1},{'C':1.}], [{'alpha':1.},{'alpha':100.}]),
 'elastic':([{'C':.03,'l1_ratio':.2},{'C':.3,'l1_ratio':.8}], [{'alpha':.01,'l1_ratio':.2},{'alpha':.1,'l1_ratio':.8}]),
 'tree':([{'max_depth':2,'min_samples_leaf':15},{'max_depth':6,'min_samples_leaf':10}], [{'max_depth':2,'min_samples_leaf':15},{'max_depth':6,'min_samples_leaf':10}]),
 'rf':([{'n_estimators':150,'max_depth':3,'min_samples_leaf':5},{'n_estimators':150,'max_depth':8,'min_samples_leaf':3}], [{'n_estimators':150,'max_depth':3,'min_samples_leaf':5},{'n_estimators':150,'max_depth':8,'min_samples_leaf':3}]),
 'extra':([{'n_estimators':150,'max_depth':3,'min_samples_leaf':5},{'n_estimators':150,'max_depth':8,'min_samples_leaf':3}], [{'n_estimators':150,'max_depth':3,'min_samples_leaf':5},{'n_estimators':150,'max_depth':8,'min_samples_leaf':3}]),
 'gb':([{'n_estimators':100,'learning_rate':.03,'max_depth':2},{'n_estimators':100,'learning_rate':.05,'max_depth':1}], [{'n_estimators':100,'learning_rate':.03,'max_depth':2},{'n_estimators':100,'learning_rate':.05,'max_depth':1}]),
 'xgb':([{'n_estimators':120,'learning_rate':.05,'max_depth':2,'reg_lambda':5.},{'n_estimators':100,'learning_rate':.1,'max_depth':4,'reg_lambda':5.}], [{'n_estimators':120,'learning_rate':.05,'max_depth':2,'reg_lambda':5.},{'n_estimators':100,'learning_rate':.1,'max_depth':4,'reg_lambda':5.}]),
 'lgbm':([{'n_estimators':120,'num_leaves':7,'learning_rate':.05,'min_child_samples':30},{'n_estimators':100,'num_leaves':15,'learning_rate':.05,'min_child_samples':40}], [{'n_estimators':120,'num_leaves':7,'learning_rate':.05,'min_child_samples':30},{'n_estimators':100,'num_leaves':15,'learning_rate':.05,'min_child_samples':40}]),
 'cat':([{'iterations':120,'depth':3,'learning_rate':.05,'l2_leaf_reg':5.},{'iterations':100,'depth':5,'learning_rate':.05,'l2_leaf_reg':8.}], [{'iterations':120,'depth':3,'learning_rate':.05,'l2_leaf_reg':5.},{'iterations':100,'depth':5,'learning_rate':.05,'l2_leaf_reg':8.}]),
 'svm':([{'C':.1,'gamma':'scale'},{'C':3.,'gamma':.03}], [{'C':.1,'gamma':'scale','epsilon':.05},{'C':3.,'gamma':.03,'epsilon':.2}]),
 'knn':([{'n_neighbors':7,'weights':'distance'},{'n_neighbors':30,'weights':'uniform','p':1}], [{'n_neighbors':7,'weights':'distance'},{'n_neighbors':30,'weights':'uniform','p':1}]),
}

def scenario(dataset,recipe):
    if dataset in ('legacy_15','legacy_30','legacy_60'):
        return 'delay_'+dataset.split('_')[-1]
    fs=recipe.get('features',[])
    # Dynamic selectors can choose same-day sleep: never label them history-only.
    if recipe['kind']!='fixed' or any(c.startswith('morning_') or c.endswith(('__delta_all','__delta28_conservative')) for c in fs):
        return 'delay_0_conditional'
    return 'history_only_0'

def same_script(path,expected):
    b=path.read_bytes(); lf=b.replace(b'\r\n',b'\n')
    return expected in {hashlib.sha256(v).hexdigest() for v in (b,lf,lf.replace(b'\n',b'\r\n'))}

def measures(d,task,probability):
    h=d.high.to_numpy(int); y=d.fatigue.to_numpy(float); p=d.value.to_numpy(float)
    if task=='classification':
        z=p>=.5; tn,fp,fn,tp=confusion_matrix(h,z,labels=[0,1]).ravel()
        within=[roc_auc_score(g.high,g.value) for _,g in d.groupby('participant') if g.high.sum()>=3 and (1-g.high).sum()>=3]
        return dict(ap=average_precision_score(h,p) if h.sum() else np.nan,
            auc=roc_auc_score(h,p) if len(np.unique(h))==2 else np.nan,
            f1=f1_score(h,z,zero_division=0),balanced_accuracy=balanced_accuracy_score(h,z),mcc=matthews_corrcoef(h,z),
            recall=recall_score(h,z,zero_division=0),precision=precision_score(h,z,zero_division=0),
            specificity=tn/(tn+fp) if tn+fp else np.nan,fnr=fn/(fn+tp) if fn+tp else np.nan,
            tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),within_auc=np.mean(within) if within else np.nan,
            within_n=len(within),brier_raw=brier_score_loss(h,p) if probability else np.nan)
    high=h==1; err=p-y
    return dict(mae=mean_absolute_error(y,p),rmse=np.sqrt(mean_squared_error(y,p)),
        high_mae=np.mean(abs(err[high])) if high.any() else np.nan,
        high_overestimate=np.mean(np.maximum(err[high],0)) if high.any() else np.nan,
        high_bias=np.mean(err[high]) if high.any() else np.nan,
        high_missed_at2_5=np.mean(p[high]>2.5) if high.any() else np.nan,
        alert_recall=recall_score(h,p<=2.5,zero_division=0),alert_precision=precision_score(h,p<=2.5,zero_division=0))

def save_csv(df,path):
    tmp=path.with_suffix('.tmp'); df.to_csv(tmp,index=False,float_format='%.17g'); tmp.replace(path)

def main():
    root=Path(__file__).resolve().parents[1]; ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir',type=Path,default=root/'outputs/extended_features_v3')
    ap.add_argument('--split',type=Path,default=root/'outputs/split.json')
    ap.add_argument('--recipes',type=Path,default=root/'outputs/extended_ablation_v3/new_case_recipes.json')
    ap.add_argument('--benchmark-dir',type=Path,default=root/'outputs/all_models_no_mlp')
    ap.add_argument('--out-dir',type=Path,default=root/'outputs/optimization_v1')
    ap.add_argument('--models',default=','.join(FAMILIES)); ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--plan-only',action='store_true'); a=ap.parse_args()
    names=a.models.split(','); assert len(set(names))==len(names) and set(names)<=set(FAMILIES)
    reg=a.data_dir/'case_registry.json'; files={k:a.data_dir/('fatigue_extended.csv' if k=='extended_0' else k+'.csv') for k in ('extended_0','legacy_0','legacy_15','legacy_30','legacy_60')}
    bench=a.benchmark_dir/'metrics.csv'; bc=a.benchmark_dir/'config.json'; prev=json.loads(bc.read_text())
    hashes={k:sha(v) for k,v in files.items()}
    assert hashes==prev['inputs'] and sha(reg)==prev['registry'] and sha(a.recipes)==prev['recipes'] and sha(a.split)==prev['split'], 'Benchmark input mismatch'
    for fname,key in [('compare_all_models.py','script'),('experiment_extended_ablation.py','selector')]:
        assert same_script(Path(__file__).with_name(fname),prev[key]), f'Benchmark code differs: {fname}'
    cases={c['case_id']:(c['dataset'],dict(kind='fixed',features=c['features'])) for c in json.loads(reg.read_text())['cases']}
    cases.update({'ablation/'+k:('extended_0',v) for k,v in json.loads(a.recipes.read_text()).items()})
    assert len(cases)==304 and set(cases)==set(prev['cases'])
    old=pd.read_csv(bench); assert len(old)==3344 and not old.duplicated(['model','case']).any() and set(old.model)==set(FAMILIES)
    assert all(set(g.case)==set(cases) for _,g in old.groupby('model'))
    old['scenario']=old.case.map(lambda c:scenario(*cases[c]))
    mm=models(); jobs=[]; chosen=[]
    for name in names:
        for task,ix,objectives in [('classification',0,[('ap',False),('within_auc',False)]),('regression',1,[('mae',True),('high_mae',True)])]:
            picks={}
            for group,g in old[old.model==name].groupby('scenario',sort=True):
                for metric,asc in objectives:
                    row=g.sort_values([metric,'case'],ascending=[asc,True]).iloc[0]
                    picks.setdefault(row.case,[]).append(metric)
            for anchor in ['legacy/core9','legacy/core9_plus_sleep4','legacy/original13','legacy/new13_previous']:
                picks.setdefault(anchor,[]).append('legacy_anchor')
            if a.smoke: picks=dict(list(picks.items())[:1])
            for case,reasons in picks.items():
                dataset,rec=cases[case]; group=scenario(dataset,rec)
                chosen.append(dict(model=name,task=task,case=case,scenario=group,reason=';'.join(reasons)))
                base=mm[name][ix]; variants=[('base',{},1.),('hp1',GRID[name][ix][0],1.),('hp2',GRID[name][ix][1],1.)]
                if 'sample_weight' in inspect.signature(base.fit).parameters: variants.append(('high_weight2',{},2.))
                for variant,params,w in variants:
                    jobs.append(dict(model=name,task=task,case=case,scenario=group,variant=variant,params=params,high_weight=w))
    for i,j in enumerate(jobs): j['id']=i
    split=json.loads(a.split.read_text()); assert len(split['folds'])==7 and split['high_fatigue_threshold']==2 and set(split['test'])=={'p05','p12'}
    folds=split['folds'][:1] if a.smoke else split['folds']
    print(f'Cases selected (model/task pairs): {len(chosen)}; parameter jobs: {len(jobs)}; fits: {len(jobs)*len(folds)}; folds: {len(folds)}',flush=True)
    if a.plan_only: return
    out=a.out_dir; out.mkdir(parents=True,exist_ok=True); cache=out/'checkpoints'; cache.mkdir(exist_ok=True)
    config=dict(input_hashes=hashes,registry=sha(reg),recipes=sha(a.recipes),split=sha(a.split),benchmark=sha(bench),benchmark_config=sha(bc),script=sha(Path(__file__)),
        code={f:sha(Path(__file__).with_name(f)) for f in ['compare_all_models.py','experiment_extended_ablation.py']},
        versions={p:version(p) for p in ['numpy','pandas','scikit-learn','xgboost','lightgbm','catboost']},
        jobs=jobs,folds=[f['fold'] for f in folds],smoke=a.smoke,test_read=False,exploratory=True,
        limitations=['Shortlist uses prior OOF on same development folds; not independent nested estimate','Morning availability scenarios are hypothetical; do not optimize delay as deployable parameter','Raw threshold .5 and regression alert threshold 2.5 are exploratory; SVC sigmoid is not calibrated probability','High class weight 2 multiplies any existing balanced class weights; not an asymmetric regression loss','No MLP'])
    cp=out/'config.json'; encoded=json.dumps(config,sort_keys=True,indent=2)
    if cp.exists(): assert cp.read_text()==encoded,'Configuration changed: use a new output directory'
    else: cp.write_text(encoded,encoding='utf-8')
    save_csv(pd.DataFrame(chosen),out/'shortlist.csv')
    ds={k:pd.read_csv(v).sort_values(KEYS[:2]).reset_index(drop=True) for k,v in files.items()}; x=ds['extended_0']; ids=x.participant.to_numpy(); y=x.fatigue.to_numpy(float); h=(y<=2).astype(int)
    assert len(x)==1512 and h.sum()==506 and set(ids)==set(split['development']) and not set(ids)&{'p05','p12'} and not x.duplicated(KEYS[:2]).any()
    assert all(d[KEYS].equals(x[KEYS]) for d in ds.values())
    assert sorted(sum([f['validation'] for f in split['folds']],[]))==sorted(set(ids))
    cols=[c for c in x if c not in KEYS]; assert len(cols)==2806
    selection=[]; baseline=[]; done=0; total=len(jobs)*len(folds)
    for f in folds:
        fold=f['fold']; tr=np.isin(ids,f['train']); va=np.isin(ids,f['validation']); assert not(tr&va).any() and (tr|va).all()
        train=x.loc[tr,cols]; unique=[]; seen=set(); score_cache={}; design_cache={}
        for bn,task,v in [('train_prevalence','classification',np.full(va.sum(),h[tr].mean())),('personal_high_rate','classification',x.loc[va,'p_high_rate'].fillna(h[tr].mean()).to_numpy()),('train_median','regression',np.full(va.sum(),np.median(y[tr]))),('personal_median','regression',x.loc[va,'p_median'].fillna(np.median(y[tr])).to_numpy())]:
            baseline.append(x.loc[va,KEYS].assign(high=h[va],value=v,fold=fold,baseline=bn,task=task))
        for j in jobs:
            case=j['case']; task=j['task']; ix=int(task=='regression'); d,r=cases[case]; key=(case,task)
            if key not in design_cache:
                if r['kind']!='fixed' and ix not in score_cache:
                    if not unique:
                        for c in cols:
                            sig=hashlib.sha256(pd.util.hash_pandas_object(train[c],index=False).values.tobytes()).digest()
                            if train[c].nunique()>1 and sig not in seen: unique.append(c); seen.add(sig)
                    score_cache[ix]=ranks(train,(h if ix==0 else y)[tr],ids[tr])
                fs=select(r,train,unique,score_cache.get(ix)); assert fs and not set(fs)&set(KEYS) and set(fs)<=set(ds[d].columns)
                aa=ds[d].loc[tr,fs].to_numpy(float); bb=ds[d].loc[va,fs].to_numpy(float)
                assert not np.isinf(aa).any() and not np.isinf(bb).any(); good=np.isfinite(aa).any(0)
                if good.any():
                    imp=SimpleImputer(strategy='median'); sc=StandardScaler(); aa=sc.fit_transform(imp.fit_transform(aa[:,good])); bb=sc.transform(imp.transform(bb[:,good]))
                else: aa=np.zeros((tr.sum(),1)); bb=np.zeros((va.sum(),1))
                design_cache[key]=(aa,bb)
                selection.append(dict(fold=fold,case=case,task=task,features=json.dumps(fs),effective_features=json.dumps([c for c,g in zip(fs,good) if g])))
            dest=cache/f"{fold}_{j['id']}.csv"
            if not dest.exists():
                est=clone(mm[j['model']][ix]).set_params(**j['params']); aa,bb=design_cache[key]; target=h if ix==0 else y
                kw={'sample_weight':np.where(h[tr]==1,j['high_weight'],1.)} if j['high_weight']!=1 else {}
                with warnings.catch_warnings(record=True) as ws:
                    warnings.simplefilter('always'); est.fit(aa,target[tr],**kw)
                    if ix: val=np.clip(est.predict(bb),1,5); probability=False
                    elif hasattr(est,'predict_proba'): val=est.predict_proba(bb)[:,1]; probability=True
                    else: val=1/(1+np.exp(-np.clip(est.decision_function(bb),-50,50))); probability=False
                assert np.isfinite(val).all()
                text=';'.join(sorted({w.category.__name__ for w in ws}))
                save_csv(x.loc[va,KEYS].assign(high=h[va],value=val,fold=fold,job_id=j['id'],probability=probability,warnings=text),dest)
            done+=1
            if done%50==0 or done==total: print(f'Fold {fold}: {done}/{total} fits (including resumed)',flush=True)
    rows=[]; foldrows=[]
    expected=x.loc[np.isin(ids,sum([f['validation'] for f in folds],[])),KEYS].sort_values(KEYS[:2]).reset_index(drop=True)
    for j in jobs:
        d=pd.concat([pd.read_csv(cache/f"{f['fold']}_{j['id']}.csv",float_precision='round_trip') for f in folds],ignore_index=True)
        assert len(d)==len(expected) and not d.duplicated(KEYS[:2]).any() and (d.job_id==j['id']).all() and np.isfinite(d.value).all() and (d.high==(d.fatigue<=2)).all()
        actual=d[KEYS].sort_values(KEYS[:2]).reset_index(drop=True)
        assert actual[KEYS[:2]].equals(expected[KEYS[:2]]) and np.array_equal(actual.fatigue.to_numpy(),expected.fatigue.to_numpy())
        prob=bool(d.probability.all()); task=j['task']; base={**j,'params':json.dumps(j['params'],sort_keys=True)}
        rows.append(dict(**base,**measures(d,task,prob),warning_folds=d.loc[d.warnings.notna(),'fold'].nunique()))
        for fold,g in d.groupby('fold'): foldrows.append(dict(**base,fold=fold,**measures(g,task,prob)))
    result=pd.DataFrame(rows); save_csv(result,out/'metrics.csv'); save_csv(pd.DataFrame(foldrows),out/'fold_metrics.csv'); save_csv(pd.DataFrame(selection),out/'fold_selected_features.csv')
    for task,metric,asc in [('classification','ap',False),('regression','mae',True)]:
        t=result[result.task==task].sort_values(metric,ascending=asc); save_csv(t.groupby(['model','scenario'],sort=False).head(1),out/f'best_{task}.csv')
    b=pd.concat(baseline); save_csv(pd.DataFrame([dict(baseline=n,task=t,**measures(g,t,t=='classification')) for (n,t),g in b.groupby(['baseline','task'])]),out/'baselines.csv')
    (out/'summary.json').write_text(json.dumps(dict(shortlist_pairs=len(chosen),jobs=len(jobs),folds=len(folds),fits=total,rows=len(result),test_read=False,exploratory=True,smoke=a.smoke),indent=2))
    print('Completed',len(result),'jobs',flush=True)

if __name__=='__main__': main()
