"""Nested grouped evaluation of a compact, design-defined candidate library.
No development OOF rankings are read. Sealed participants are never loaded.
Requires compare_all_models.py, experiment_extended_ablation.py,
optimize_all_models.py and experiment_asymmetric_regression.py beside this file.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
import argparse, json, hashlib, warnings, inspect
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import (average_precision_score, roc_auc_score, mean_absolute_error,
    mean_squared_error, brier_score_loss, log_loss, confusion_matrix, f1_score)
from compare_all_models import models, select
from experiment_extended_ablation import ranks, sha
from optimize_all_models import GRID, same_script
from experiment_asymmetric_regression import asym_ridge
KEY=['participant','date','fatigue']
ANCHORS=['legacy/core9','legacy/core9_plus_sleep4','legacy/original13','legacy/new13_previous','legacy/personal_history','legacy/personal_plus_O_coverage','window/compact5_mean7_anchor','ablation/core9_add_rank7']
SCENARIOS=['history','delay_0','delay_15','delay_30','delay_60']
POLICIES=['class_ap','class_risk','reg_mae','reg_risk']
def atomic_json(p,obj):
    t=p.with_suffix('.tmp'); t.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8'); t.replace(p)
def safe(v): return float(v) if np.isfinite(v) else None
def rates(h,a):
    tn,fp,fn,tp=confusion_matrix(h,a,labels=[0,1]).ravel()
    return dict(recall=float(tp/max(1,tp+fn)),specificity=float(tn/max(1,tn+fp)),precision=float(tp/max(1,tp+fp)),fn=int(fn),fp=int(fp),tp=int(tp),tn=int(tn),f1=float(f1_score(h,a,zero_division=0)))
def threshold(h,s,target=.8):
    # Highest threshold giving target recall; ties included.
    pos=np.sort(s[h==1])[::-1]; assert len(pos)
    return float(pos[int(np.ceil(target*len(pos)))-1])
def calibrated_fit(s,h):
    return LogisticRegression(C=1.,solver='lbfgs',max_iter=1000).fit(np.asarray(s).reshape(-1,1),h)
def calibrate(m,s): return m.predict_proba(np.asarray(s).reshape(-1,1))[:,1]
def classify_metrics(y,s,p,a,ids):
    h=(y<=2).astype(int); w=[roc_auc_score(h[ids==i],s[ids==i]) for i in np.unique(ids) if h[ids==i].sum()>=3 and (1-h[ids==i]).sum()>=3]
    return dict(ap=float(average_precision_score(h,s)),auc=float(roc_auc_score(h,s)) if len(np.unique(h))==2 else None,within_auc=safe(np.mean(w)) if w else None,within_n=len(w),brier=float(brier_score_loss(h,p)),log_loss=float(log_loss(h,p,labels=[0,1])),**rates(h,a))
def regress_metrics(y,p,a):
    h=y<=2; e=p-y
    return dict(mae=float(mean_absolute_error(y,p)),rmse=float(np.sqrt(mean_squared_error(y,p))),high_mae=safe(np.mean(abs(e[h]))) if h.any() else None,high_overestimate=safe(np.mean(np.maximum(e[h],0))) if h.any() else None,high_bias=safe(np.mean(e[h])) if h.any() else None,**rates(h,a))
def history_col(c):
    # Exclude current-day sleep and extended current-day deviations from dynamic pool.
    return not (c.startswith('morning_') or c.endswith(('__delta_all','__delta28_conservative')))
def jobs_for(cases,mm,scenario,smoke):
    jobs=[]
    for case in cases:
        for name,pair in mm.items():
            for task in (0,1):
                variants=[({},1.)]+[(p,1.) for p in GRID.get(name,([{'alpha':.01}],[{'alpha':.01}]))[task]]
                if 'sample_weight' in inspect.signature(pair[task].fit).parameters and name!='mlp': variants.append(({},2.))
                for params,w in variants:
                    jobs.append(dict(case=case,model=name,task=task,params=params,weight=w))
        for ratio in (1.,1.5,2.,3.,5.):
            for name in ('asymmetric_ridge','quantile_gb'):
                jobs.append(dict(case=case,model=name,task=1,params={'ratio':ratio},weight=1.))
    if smoke: jobs=[j for j in jobs if j['model'] in ('linear','asymmetric_ridge','quantile_gb') and j['case']==cases[0] and j['weight']==1 and (not j['params'] or j['params'].get('ratio')==2.)]
    return jobs

def main():
    root=Path(__file__).resolve().parents[1]; p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=root/'outputs/extended_features_v3'); p.add_argument('--recipes',type=Path,default=root/'outputs/extended_ablation_v3/new_case_recipes.json'); p.add_argument('--split',type=Path,default=root/'outputs/split.json'); p.add_argument('--benchmark-config',type=Path,default=root/'outputs/all_models_no_mlp/config.json'); p.add_argument('--out-dir',type=Path,default=root/'outputs/nested_final'); p.add_argument('--scenarios',default=','.join(SCENARIOS)); p.add_argument('--smoke',action='store_true'); p.add_argument('--plan-only',action='store_true'); a=p.parse_args()
    prev=json.loads(a.benchmark_config.read_text()); reg=a.data_dir/'case_registry.json'; files={k:a.data_dir/('fatigue_extended.csv' if k=='extended_0' else k+'.csv') for k in prev['inputs']}; assert {k:sha(v) for k,v in files.items()}==prev['inputs']; assert sha(reg)==prev['registry'] and sha(a.recipes)==prev['recipes'] and sha(a.split)==prev['split']
    for fname,key in [('compare_all_models.py','script'),('experiment_extended_ablation.py','selector')]: assert same_script(Path(__file__).with_name(fname),prev[key])
    ds={k:pd.read_csv(v).sort_values(KEY[:2]).reset_index(drop=True) for k,v in files.items()}; d=ds['extended_0']; ids=d.participant.to_numpy(); y=d.fatigue.to_numpy(float); h=(y<=2).astype(int); split=json.loads(a.split.read_text()); assert len(d)==1512 and h.sum()==506 and set(ids)==set(split['development']) and not set(ids)&{'p05','p12'} and not d.duplicated(KEY[:2]).any(); assert all(t[KEY].equals(d[KEY]) for t in ds.values()); assert len(split['folds'])==7 and sorted(sum([f['validation'] for f in split['folds']],[]))==sorted(set(ids))
    recipes={c['case_id']:(c['dataset'],dict(kind='fixed',features=c['features'])) for c in json.loads(reg.read_text())['cases']}; recipes.update({'ablation/'+k:('extended_0',v) for k,v in json.loads(a.recipes.read_text()).items()}); assert len(recipes)==304
    scenarios=a.scenarios.split(','); assert set(scenarios)<=set(SCENARIOS) and len(set(scenarios))==len(scenarios)
    mm=models(); library={}; sets={}
    for sc in scenarios:
        if sc=='history': cases=ANCHORS
        else:
            delay=sc.split('_')[1]; cases=[f'sleep/{delay}/{base}/{variant}' for base in ('core9','personal14') for variant in ('none','morning2','all32')]
        sets[sc]=cases; library[sc]=jobs_for(cases,mm,sc,a.smoke)
    folds=split['folds'][:1] if a.smoke else split['folds']; print('Inner fits planned:',sum(map(len,library.values()))*4*len(folds),'plus outer refits',flush=True)
    if a.plan_only:return
    out=a.out_dir; out.mkdir(parents=True,exist_ok=True); cache=out/'checkpoints'; cache.mkdir(exist_ok=True)
    config=dict(input_hashes=prev['inputs'],registry=prev['registry'],recipes=prev['recipes'],split=prev['split'],code={f:sha(Path(__file__).with_name(f)) for f in ('nested_final_model_selection.py','compare_all_models.py','experiment_extended_ablation.py','optimize_all_models.py','experiment_asymmetric_regression.py')},versions={k:version(k) for k in ('numpy','pandas','scikit-learn','scipy','xgboost','lightgbm','catboost')},library=library,smoke=a.smoke,folds=[f['fold'] for f in folds],test_read=False,recall_target=.8,limitations=['Compact candidate library chosen after exploratory work; nested estimates conditional on this library, not independent of all earlier research','History-only dynamic pool excludes current morning features by naming rules; prior report/sensor availability remains a data assumption','Morning delay scenarios evaluated separately, not selected by performance','Inner calibration and threshold selection use inner OOF; outer evaluates entire selection procedure','Validation participant prior self-reports permitted; not cold-start-only'])
    cp=out/'config.json'; assert not cp.exists() or json.loads(cp.read_text())==config,'Use a new output directory for changed settings'; atomic_json(cp,config)
    cols=[c for c in d if c not in KEY and history_col(c)]
    def prepare(tr,va,case,task,sc,rankcache):
        dataset,r=recipes[case]; frame=ds[dataset]
        if r['kind']=='fixed': fs=r['features']; assert not set(fs)&set(KEY); assert sc!='history' or all(history_col(c) for c in fs),case
        else:
            key=task
            if key not in rankcache:
                train=d.loc[tr,cols]; unique=[]; seen=set()
                for c in cols:
                    sig=hashlib.sha256(pd.util.hash_pandas_object(train[c],index=False).values.tobytes()).digest()
                    if train[c].nunique()>1 and sig not in seen: unique.append(c); seen.add(sig)
                rankcache[key]=(train,unique,ranks(train,(h if task==0 else y)[tr],ids[tr]))
            fs=select(r,*rankcache[key])
        x=frame.loc[tr,fs].to_numpy(float); z=frame.loc[va,fs].to_numpy(float); assert not np.isinf(x).any() and not np.isinf(z).any(); good=np.isfinite(x).any(0)
        if not good.any(): return np.zeros((len(tr),1)),np.zeros((len(va),1)),[]
        imp=SimpleImputer(strategy='median'); ss=StandardScaler(); x=ss.fit_transform(imp.fit_transform(x[:,good])); z=ss.transform(imp.transform(z[:,good])); return x,z,[c for c,g in zip(fs,good) if g]
    def fit(j,tr,x,z):
        name=j['model']; task=j['task']; target=(h if task==0 else y)[tr]
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter('always')
            if name=='asymmetric_ridge': v=asym_ridge(x,target,z,j['params']['ratio'])
            else:
                m=GradientBoostingRegressor(n_estimators=60,max_depth=2,random_state=42,loss='quantile',alpha=1/(1+j['params']['ratio'])) if name=='quantile_gb' else clone(mm[name][task]).set_params(**j['params'])
                kw={'sample_weight':np.where(h[tr]==1,j['weight'],1.)} if j['weight']!=1 else {}
                m.fit(x,target,**kw)
                if task==0: v=m.predict_proba(z)[:,1] if hasattr(m,'predict_proba') else 1/(1+np.exp(-np.clip(m.decision_function(z),-50,50)))
                else:v=m.predict(z)
        assert np.isfinite(v).all(); return np.clip(v,0,1) if task==0 else np.clip(v,1,5),sorted(set(str(w.message) for w in ws))
    def baseline(tr,va,task):
        col='p_high_rate' if task==0 else 'p_median'; fallback=h[tr].mean() if task==0 else np.median(y[tr]); v=d.loc[va,col].to_numpy(float); return np.where(np.isfinite(v),v,fallback)
    for f in folds:
        outer_tr=np.flatnonzero(np.isin(ids,f['train'])); outer_va=np.flatnonzero(np.isin(ids,f['validation'])); assert not np.intersect1d(outer_tr,outer_va).size and len(outer_tr)+len(outer_va)==len(d)
        inner=[(outer_tr[t],outer_tr[v]) for t,v in GroupKFold(4).split(outer_tr,groups=ids[outer_tr])]; assert sorted(np.concatenate([v for t,v in inner]))==sorted(outer_tr)
        for sc in scenarios:
            dest=cache/f"{f['fold']}_{sc}.json"
            if dest.exists(): print('Resume',dest.name,flush=True); continue
            jobs=library[sc]; preds=np.full((len(jobs),len(d)),np.nan); warns=[set() for j in jobs]
            for i,(tr,va) in enumerate(inner):
                assert not set(ids[tr])&set(ids[va]) and not set(ids[va])&set(ids[outer_va]); designs={}; rc={}
                for k,j in enumerate(jobs):
                    key=(j['case'],j['task']);
                    if key not in designs: designs[key]=prepare(tr,va,*key,sc,rc)
                    x,z,_=designs[key]; preds[k,va],w=fit(j,tr,x,z); warns[k].update(w)
                print(f"Outer {f['fold']} {sc} inner {i+1}/4 ({len(jobs)} fits)",flush=True)
            # Reference models are genuine candidates, not only reporting baselines.
            jobs=jobs+[dict(case='personal_reference',model='personal_reference',task=t,params={},weight=1.) for t in (0,1)]
            bp=np.full((2,len(d)),np.nan)
            for tr,va in inner:
                for t in (0,1): bp[t,va]=baseline(tr,va,t)
            preds=np.vstack([preds,bp]); warns += [set(),set()]; yy=y[outer_tr]; hh=h[outer_tr]; scores=[]; calibrators={}
            for k,j in enumerate(jobs):
                s=preds[k,outer_tr]; assert np.isfinite(s).all()
                if j['task']==0:
                    cal=calibrated_fit(s,hh); q=calibrate(cal,s); th=threshold(hh,q); m=classify_metrics(yy,s,q,q>=th,ids[outer_tr]); calibrators[k]=cal
                else:
                    th=-threshold(hh,-s); m=regress_metrics(yy,s,s<=th)
                scores.append(dict(job=k,**j,threshold=th,**m,warnings=sorted(warns[k])))
            c=[r for r in scores if r['task']==0]; r=[r for r in scores if r['task']==1]
            # Risk regression balances absolute error and high-day overestimation, not just alert rate.
            picks={'class_ap':max(c,key=lambda v:(v['ap'],v['specificity'])), 'class_risk':max(c,key=lambda v:(v['specificity'],v['ap'])), 'reg_mae':min(r,key=lambda v:v['mae']), 'reg_risk':min(r,key=lambda v:v['mae']+v['high_overestimate'])}
            output=[]; selections=[]; rc={}
            for policy,rec in list(picks.items())+[('class_reference',c[-1]),('reg_reference',r[-1])]:
                k=rec['job']; j=jobs[k]; task=j['task']; fs=[]
                if j['model']=='personal_reference': v=baseline(outer_tr,outer_va,task); w=[]
                else:
                    x,z,fs=prepare(outer_tr,outer_va,j['case'],task,sc,rc); v,w=fit(j,outer_tr,x,z)
                q=calibrate(calibrators[k],v) if task==0 else v; alert=q>=rec['threshold'] if task==0 else q<=rec['threshold']
                selections.append(dict(policy=policy,**rec,features=fs,outer_warnings=w,calibration_coef=float(calibrators[k].coef_[0,0]) if task==0 else None,calibration_intercept=float(calibrators[k].intercept_[0]) if task==0 else None))
                for ix,raw,value,al in zip(outer_va,v,q,alert): output.append(dict(participant=ids[ix],date=str(d.date.iloc[ix]),fatigue=float(y[ix]),policy=policy,fold=f['fold'],scenario=sc,raw=float(raw),value=float(value),alert=bool(al)))
            atomic_json(dest,dict(predictions=output,selections=selections,inner_scores=scores)); print('Saved',dest.name,flush=True)
    allp=[]; alls=[]; allinner=[]
    for f in folds:
        for sc in scenarios:
            obj=json.loads((cache/f"{f['fold']}_{sc}.json").read_text()); allp+=obj['predictions']; alls += [dict(fold=f['fold'],scenario=sc,**r) for r in obj['selections']]; allinner += [dict(fold=f['fold'],scenario=sc,**r) for r in obj['inner_scores']]
    pred=pd.DataFrame(allp); rows=[]; fm=[]
    for (sc,pol),g in pred.groupby(['scenario','policy']):
        assert not g.duplicated(KEY[:2]).any(); assert len(g)==sum(np.isin(ids,f['validation']).sum() for f in folds)
        def met(t):
            yy=t.fatigue.to_numpy(); a=t.alert.to_numpy(bool); return classify_metrics(yy,t.raw.to_numpy(),t.value.to_numpy(),a,t.participant.to_numpy()) if pol.startswith('class') else regress_metrics(yy,t.value.to_numpy(),a)
        rows.append(dict(scenario=sc,policy=pol,**met(g)))
        for f,t in g.groupby('fold'): fm.append(dict(scenario=sc,policy=pol,fold=f,**met(t)))
    for name,table in [('metrics',pd.DataFrame(rows)),('fold_metrics',pd.DataFrame(fm)),('oof_predictions',pred),('outer_selections',pd.DataFrame(alls)),('inner_scores',pd.DataFrame(allinner))]: table.to_csv(out/(name+'.csv'),index=False)
    atomic_json(out/'summary.json',dict(folds=len(folds),scenarios=scenarios,inner_fits=sum(map(len,library.values()))*4*len(folds),outer_predictions=len(pred),test_read=False,smoke=a.smoke,limitations=config['limitations'])); print('Completed',flush=True)
if __name__=='__main__':main()
