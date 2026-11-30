"""Resumable grouped benchmark. Requires experiment_extended_ablation.py beside this file."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge,ElasticNet
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor,ExtraTreesClassifier,ExtraTreesRegressor,GradientBoostingClassifier,GradientBoostingRegressor
from sklearn.svm import SVC,SVR
from sklearn.neighbors import KNeighborsClassifier,KNeighborsRegressor
from sklearn.neural_network import MLPClassifier,MLPRegressor
from sklearn.metrics import average_precision_score,roc_auc_score,f1_score,balanced_accuracy_score,mean_absolute_error,mean_squared_error,matthews_corrcoef
from experiment_extended_ablation import ranks,sha

def models():
    s=42
    m={'linear':(LogisticRegression(C=.01,class_weight='balanced',max_iter=3000,random_state=s),Ridge(alpha=10)), 'tree':(DecisionTreeClassifier(max_depth=4,class_weight='balanced',random_state=s),DecisionTreeRegressor(max_depth=4,random_state=s)), 'rf':(RandomForestClassifier(n_estimators=100,max_depth=6,class_weight='balanced',n_jobs=1,random_state=s),RandomForestRegressor(n_estimators=100,max_depth=6,n_jobs=1,random_state=s)), 'extra':(ExtraTreesClassifier(n_estimators=100,max_depth=6,class_weight='balanced',n_jobs=1,random_state=s),ExtraTreesRegressor(n_estimators=100,max_depth=6,n_jobs=1,random_state=s)), 'gb':(GradientBoostingClassifier(n_estimators=60,max_depth=2,random_state=s),GradientBoostingRegressor(n_estimators=60,max_depth=2,random_state=s)), 'svm':(SVC(C=1,class_weight='balanced'),SVR(C=1)), 'knn':(KNeighborsClassifier(n_neighbors=15),KNeighborsRegressor(n_neighbors=15)), 'mlp':(MLPClassifier(hidden_layer_sizes=(32,),max_iter=300,random_state=s),MLPRegressor(hidden_layer_sizes=(32,),max_iter=300,random_state=s)), 'elastic':(LogisticRegression(penalty='elasticnet',solver='saga',l1_ratio=.5,C=.1,max_iter=3000,class_weight='balanced',random_state=s),ElasticNet(alpha=.05,l1_ratio=.5,max_iter=3000,random_state=s))}
    from xgboost import XGBClassifier,XGBRegressor
    from lightgbm import LGBMClassifier,LGBMRegressor
    from catboost import CatBoostClassifier,CatBoostRegressor
    m['xgb']=(XGBClassifier(n_estimators=80,max_depth=3,n_jobs=1,random_state=s),XGBRegressor(n_estimators=80,max_depth=3,n_jobs=1,random_state=s))
    m['lgbm']=(LGBMClassifier(n_estimators=80,num_leaves=15,n_jobs=1,verbosity=-1,random_state=s),LGBMRegressor(n_estimators=80,num_leaves=15,n_jobs=1,verbosity=-1,random_state=s))
    m['cat']=(CatBoostClassifier(iterations=80,depth=4,thread_count=1,verbose=False,allow_writing_files=False,random_seed=s),CatBoostRegressor(iterations=80,depth=4,thread_count=1,verbose=False,allow_writing_files=False,random_seed=s))
    return m

def select(rec,train,unique,sc):
    kind=rec['kind']
    if kind=='fixed': return rec['features']
    if kind=='train_nonconstant_unique': return unique
    order=pd.Series(sc[rec['method']],index=train.columns).loc[unique].dropna().sort_values(ascending=False,kind='stable').index.tolist()
    if kind=='train_rank_add': return rec['base']+[ [c for c in order if c not in rec['base']][rec['rank']-1] ]
    if kind=='train_rank_pruned':
        keep=[]
        for c in order[:rec['candidate_limit']]:
            if all((train[c].notna()&train[v].notna()).sum()<rec['min_pairs'] or not abs(train[c].corr(train[v]))>=rec['threshold'] for v in keep): keep.append(c)
            if len(keep)==rec['k']: break
        return keep
    if kind=='train_rank': return [c for c in order if train[c].isna().mean()<=rec.get('max_missing',1)][:rec['k']]
    raise ValueError(kind)

def main():
    root=Path(__file__).resolve().parents[1]; p=argparse.ArgumentParser(); p.add_argument('--data-dir',type=Path,default=root/'outputs/extended_features_v3'); p.add_argument('--recipes',type=Path,default=root/'outputs/extended_ablation_v3/new_case_recipes.json'); p.add_argument('--split',type=Path,default=root/'outputs/split.json'); p.add_argument('--out-dir',type=Path,default=root/'outputs/all_models'); p.add_argument('--models',default='all'); p.add_argument('--limit-cases',type=int,default=0); a=p.parse_args(); out=a.out_dir; out.mkdir(parents=True,exist_ok=True); cache=out/'checkpoints'; cache.mkdir(exist_ok=True)
    files={k:a.data_dir/(('fatigue_extended' if k=='extended_0' else k)+'.csv') for k in ['extended_0','legacy_0','legacy_15','legacy_30','legacy_60']}; datasets={k:pd.read_csv(v).sort_values(['participant','date']).reset_index(drop=True) for k,v in files.items()}; x=datasets['extended_0']; keys=['participant','date','fatigue']; ids=x.participant.to_numpy(); y=x.fatigue.to_numpy(); h=(y<=2).astype(int); split=json.loads(a.split.read_text()); assert len(x)==1512 and h.sum()==506 and set(ids)==set(split['development']) and not set(ids)&{'p05','p12'} and not x.duplicated(keys[:2]).any(); assert len(split['folds'])==7 and sorted(sum([f['validation'] for f in split['folds']],[]))==sorted(set(ids)); assert all(d[keys].equals(x[keys]) for d in datasets.values())
    reg=a.data_dir/'case_registry.json'; old=json.loads(reg.read_text())['cases']; new=json.loads(a.recipes.read_text()); cases=[(c['case_id'],c['dataset'],dict(kind='fixed',features=c['features'])) for c in old]+[('ablation/'+k,'extended_0',v) for k,v in new.items()]; assert len(cases)==304 and len({c[0] for c in cases})==304
    for _,d,r in cases:
        assert not set(r.get('features',[])+r.get('base',[]))&set(keys) and set(r.get('features',[])+r.get('base',[]))<=set(datasets[d].columns)
    mm=models(); names=list(mm) if a.models=='all' else a.models.split(','); cases=cases[:a.limit_cases] if a.limit_cases else cases
    config=dict(inputs={k:sha(v) for k,v in files.items()},registry=sha(reg),recipes=sha(a.recipes),split=sha(a.split),script=sha(Path(__file__)),selector=sha(Path(__file__).with_name('experiment_extended_ablation.py')),models={k:[str(v) for v in mm[k]] for k in names},cases=[c[0] for c in cases],test_read=False)
    cp=out/'config.json'; encoded=json.dumps(config,sort_keys=True,indent=2); assert not cp.exists() or cp.read_text()==encoded,'Different run configuration: choose another --out-dir'; cp.write_text(encoded)
    cols=[c for c in x if c not in keys]; rows=[]; selections=[]
    for f in split['folds']:
        tr=np.isin(ids,f['train']); va=np.isin(ids,f['validation']); assert not (tr&va).any() and (tr|va).all(); train=x.loc[tr,cols]; unique=[]; seen=set()
        for c in cols:
            sig=hashlib.sha256(pd.util.hash_pandas_object(train[c],index=False).values.tobytes()).digest()
            if train[c].nunique()>1 and sig not in seen: unique.append(c); seen.add(sig)
        sc=[ranks(train,t[tr],ids[tr]) for t in [h,y]] if any(r['kind']!='fixed' for _,_,r in cases) else [None,None]
        for ci,(name,d,r) in enumerate(cases):
            fs=[select(r,train,unique,s) for s in sc]; designs=[]
            for task,features in enumerate(fs):
                assert features; aa=datasets[d].loc[tr,features].to_numpy(float); bb=datasets[d].loc[va,features].to_numpy(float); good=np.isfinite(aa).any(0); assert not np.isinf(aa).any() and not np.isinf(bb).any(); imp=SimpleImputer(strategy='median'); scaler=StandardScaler()
                if good.any(): aa=scaler.fit_transform(imp.fit_transform(aa[:,good])); bb=scaler.transform(imp.transform(bb[:,good]))
                else: aa=np.zeros((tr.sum(),1)); bb=np.zeros((va.sum(),1))
                designs.append((aa,bb)); selections.append(dict(case=name,fold=f['fold'],task=task,features=json.dumps(features)))
            for model in names:
                dest=cache/f"{f['fold']}_{ci}_{model}.csv"
                if dest.exists(): continue
                c,b=map(clone,mm[model]); aa,bb=designs[0]; c.fit(aa,h[tr]); score=c.predict_proba(bb)[:,1] if hasattr(c,'predict_proba') else 1/(1+np.exp(-np.clip(c.decision_function(bb),-50,50))); aa,bb=designs[1]; b.fit(aa,y[tr]); pred=np.clip(b.predict(bb),1,5); df=x.loc[va,keys].copy(); df=df.assign(high=h[va],score=score,prediction=pred,case=name,model=model,fold=f['fold']); tmp=dest.with_suffix('.tmp'); df.to_csv(tmp,index=False,float_format='%.17g'); tmp.replace(dest)
            if ci%10==0: print(f"Fold {f['fold']} case {ci+1}/{len(cases)}",flush=True)
    # Aggregate one model/case at a time to limit memory.
    for ci,(name,d,r) in enumerate(cases):
        for model in names:
            df=pd.concat([pd.read_csv(cache/f"{f['fold']}_{ci}_{model}.csv",float_precision='round_trip') for f in split['folds']]); assert len(df)==1512 and not df.duplicated(keys[:2]).any(); h0=df.high; s=df.score; y0=df.fatigue; pr=df.prediction; within=[roc_auc_score(g.high,g.score) for _,g in df.groupby('participant') if g.high.sum()>=3 and (1-g.high).sum()>=3]; rows.append(dict(case=name,model=model,ap=average_precision_score(h0,s),auc=roc_auc_score(h0,s),f1=f1_score(h0,s>=.5,zero_division=0),balanced_accuracy=balanced_accuracy_score(h0,s>=.5),mcc=matthews_corrcoef(h0,s>=.5),within_auc=np.mean(within),mae=mean_absolute_error(y0,pr),rmse=np.sqrt(mean_squared_error(y0,pr)),high_mae=mean_absolute_error(y0[h0==1],pr[h0==1])))
    result=pd.DataFrame(rows); result.sort_values('ap',ascending=False).to_csv(out/'metrics.csv',index=False); pd.DataFrame(selections).to_csv(out/'fold_selected_features.csv',index=False); result.loc[result.groupby('model').ap.idxmax()].to_csv(out/'best_classification.csv',index=False); result.loc[result.groupby('model').mae.idxmin()].to_csv(out/'best_regression.csv',index=False); print('Completed',len(rows),'model/case pairs',flush=True)
if __name__=='__main__': main()
