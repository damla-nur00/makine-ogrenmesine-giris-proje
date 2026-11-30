"""Group/individual ablation with train-only feature selection."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import average_precision_score,roc_auc_score,f1_score,balanced_accuracy_score,mean_absolute_error

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def cor(a,b):
    a=np.asarray(a,float); b=np.broadcast_to(np.asarray(b,float),a.shape); ok=np.isfinite(a)&np.isfinite(b); n=ok.sum(0); a=np.where(ok,a,0); b=np.where(ok,b,0)
    a=np.where(ok,a-a.sum(0)/np.maximum(n,1),0); b=np.where(ok,b-b.sum(0)/np.maximum(n,1),0)
    with np.errstate(divide='ignore',invalid='ignore'): r=(a*b).sum(0)/np.sqrt((a*a).sum(0)*(b*b).sum(0))
    r[n<10]=np.nan; return r

def ranks(x,y,g):
    a=x.to_numpy(float); b=np.broadcast_to(y.astype(float)[:,None],a.shape).copy(); b[~np.isfinite(a)]=np.nan; ac=a.copy(); bc=b.copy(); pc=[]
    for pid in np.unique(g):
        ix=g==pid; pc.append(cor(a[ix],b[ix])); n=np.isfinite(a[ix]).sum(0); ac[ix]-=np.nansum(a[ix],axis=0)/np.maximum(n,1); bc[ix]-=np.nansum(b[ix],axis=0)/np.maximum(n,1)
    pc=np.array(pc); stable=np.abs(np.nansum(pc,axis=0)/len(pc))
    return dict(pearson=abs(cor(a,b)),spearman=abs(cor(x.rank(),pd.DataFrame(b).rank())),within_pearson=abs(cor(ac,bc)),within_rank=abs(cor(pd.DataFrame(ac).rank(),pd.DataFrame(bc).rank())),consistent=stable)

def metrics(a):
    h=a.high; s=a.score; y=a.fatigue; p=a.prediction
    auc=lambda h,s: roc_auc_score(h,s) if h.nunique()==2 else np.nan
    within=[auc(b.high,b.score) for _,b in a.groupby('participant') if b.high.sum()>=3 and (1-b.high).sum()>=3]
    return dict(ap=average_precision_score(h,s),auc=auc(h,s),f1=f1_score(h,s>=.5,zero_division=0),balanced_accuracy=balanced_accuracy_score(h,s>=.5),within_auc=np.mean(within) if within else np.nan,mae=mean_absolute_error(y,p),high_mae=mean_absolute_error(y[h==1],p[h==1]) if h.sum() else np.nan)

def main():
    root=Path(__file__).resolve().parents[1]; parser=argparse.ArgumentParser(); parser.add_argument('--data-dir',type=Path,default=root/'outputs/extended_features_v3'); parser.add_argument('--split',type=Path,default=root/'outputs/split.json'); parser.add_argument('--out-dir',type=Path,default=root/'outputs/extended_ablation_v3'); parser.add_argument('--limit-folds',type=int,choices=range(1,8),default=7); args=parser.parse_args(); d=args.data_dir; out=args.out_dir; out.mkdir(parents=True,exist_ok=True)
    p=d/'fatigue_extended.csv'; r=d/'case_registry.json'; reg=json.loads(r.read_text()); split=json.loads(args.split.read_text()); x=pd.read_csv(p).sort_values(['participant','date']).reset_index(drop=True); ids=x.participant.to_numpy(); y=x.fatigue.to_numpy(); h=(y<=2).astype(int); cols=[c for c in x if c not in ('participant','date','fatigue')]; assert len(x)==1512 and len(cols)==2806 and h.sum()==506 and set(ids)==set(split['development']) and not set(ids)&{'p05','p12'} and not x.duplicated(['participant','date']).any(); assert not np.isinf(x[cols].to_numpy(float)).any(); assert len(reg['cases'])==196; assert len(split['folds'])==7
    assert sorted(sum([f['validation'] for f in split['folds']],[]))==sorted(set(ids))
    old={c['case_id']:c['features'] for c in reg['cases']}; core=old['legacy/core9']; personal=old['legacy/personal_history']; families={f:[c for c in cols if c.startswith((f+'_','history_'+f+'_','morning_'+f+'_','dv_'+f+'_','dw_'+f+'_'))] for f in ['wellness','sleep','cardio','movement','activity','srpe','exercise','nutrition','injury']}; sensor=sum([families[f] for f in ['sleep','cardio','movement','activity']],[])
    fixed={'core9':core,'personal14':personal,'all2806':cols,'sensor':sensor,'wellness':families['wellness'],'sensor_wellness':sensor+families['wellness']}
    for name,base in [('core9',core),('personal14',personal)]:
        for fam,fs in families.items(): fixed[f'{name}_plus_{fam}']=base+fs
        for tag in ['__mean3_min1','__mean14_min1','__meanall_min1','__delta_all','__dv_all','__dw_all','__count_all']: fixed[f'{name}_plus_{tag[2:]}']=base+[c for c in cols if c.endswith(tag)]
        for c in base: fixed[f'{name}_drop_{c}']=[v for v in base if v!=c]
    for fam,fs in families.items(): fixed['all_drop_'+fam]=[c for c in cols if c not in fs]
    fixed={k:list(dict.fromkeys(v)) for k,v in fixed.items()}; recipes={k:dict(kind='fixed',features=v) for k,v in fixed.items()}; preds=[]; selections=[]; folds=[]
    for f in split['folds'][:args.limit_folds]:
        tr=np.isin(ids,f['train']); va=np.isin(ids,f['validation']); assert not (tr&va).any() and (tr|va).all(); train=x.loc[tr,cols]; seen=set(); unique=[]
        for c in cols:
            a=train[c]; sig=hashlib.sha256(pd.util.hash_pandas_object(a,index=False).values.tobytes()).digest()
            if a.nunique()>1 and sig not in seen: unique.append(c); seen.add(sig)
        cases=[]
        for target in [h,y]:
            sc=ranks(train,target[tr],ids[tr]); cc=dict(fixed)
            for method,s in sc.items():
                order=pd.Series(s,index=cols).loc[unique].dropna().sort_values(ascending=False,kind='stable').index.tolist()
                for k in [5,10,15,25,50]:
                    name=f'{method}_top{k}'; cc[name]=order[:k]; recipes[name]=dict(kind='train_rank',method=method,k=k,unique=True)
            order=pd.Series(sc['within_pearson'],index=cols).loc[unique].dropna().sort_values(ascending=False,kind='stable').index.tolist(); cc['all_unique']=unique; recipes['all_unique']=dict(kind='train_nonconstant_unique')
            keep=[]
            for c in order[:100]:
                if all(not (train[c].notna()&train[v].notna()).sum()>=30 or not abs(train[c].corr(train[v]))>=.95 for v in keep): keep.append(c)
                if len(keep)==25: break
            cc['within_top25_pruned']=keep; recipes['within_top25_pruned']=dict(kind='train_rank_pruned',method='within_pearson',k=25,candidate_limit=100,threshold=.95,min_pairs=30)
            cc['low_missing_top25']=[c for c in order if train[c].isna().mean()<=.2][:25]; recipes['low_missing_top25']=dict(kind='train_rank',method='within_pearson',k=25,max_missing=.2,unique=True)
            for i,c in enumerate([c for c in order if c not in core][:10],1):
                name=f'core9_add_rank{i}'; cc[name]=core+[c]; recipes[name]=dict(kind='train_rank_add',base=core,method='within_pearson',rank=i,unique=True)
            cases.append(cc)
        for name,fc in cases[0].items():
            fr=cases[1][name]; assert fc and fr
            def design(fs):
                a=x.loc[tr,fs].to_numpy(float); b=x.loc[va,fs].to_numpy(float); good=np.isfinite(a).any(0)
                if not good.any(): return np.zeros((tr.sum(),1)),np.zeros((va.sum(),1))
                imp=SimpleImputer(strategy='median'); sc=StandardScaler(); a=sc.fit_transform(imp.fit_transform(a[:,good])); b=sc.transform(imp.transform(b[:,good])); return a,b
            a,b=design(fc); s=LogisticRegression(C=.01,class_weight='balanced',max_iter=3000,random_state=42).fit(a,h[tr]).predict_proba(b)[:,1]; a,b=design(fr); pred=np.clip(Ridge(alpha=10).fit(a,y[tr]).predict(b),1,5)
            part=x.loc[va,['participant','date','fatigue']].copy(); part['high']=h[va]; part['case']=name; part['fold']=f['fold']; part['score']=s; part['prediction']=pred; preds.append(part); folds.append(dict(case=name,fold=f['fold'],**metrics(part))); selections.extend(dict(case=name,fold=f['fold'],task=t,features=json.dumps(fs)) for t,fs in [('classification',fc),('regression',fr)])
        print('Fold',f['fold'],'completed',len(cases[0]),flush=True)
    oof=pd.concat(preds,ignore_index=True); results=pd.DataFrame([dict(case=n,**metrics(a)) for n,a in oof.groupby('case')]); results.sort_values('ap',ascending=False).to_csv(out/'metrics.csv',index=False); pd.DataFrame(folds).to_csv(out/'fold_metrics.csv',index=False); pd.DataFrame(selections).to_csv(out/'fold_selected_features.csv',index=False); oof.to_csv(out/'oof_predictions.csv',index=False)
    (out/'new_case_recipes.json').write_text(json.dumps(recipes,indent=2),encoding='utf-8'); (out/'summary.json').write_text(json.dumps(dict(cases=len(recipes),old_cases_preserved=196,folds=args.limit_folds,input_sha256=sha(p),registry_sha256=sha(r),split_sha256=sha(args.split),test_read=False,exploratory=True,limitations=['Individual drops only Core9 and Personal14; additions top ten per fold','Within rank uses centered ranks, not mean participant Spearman','Groups overlap','Morning availability conditional','No nested selection or bootstrap in this stage']),indent=2),encoding='utf-8')
if __name__=='__main__': main()
