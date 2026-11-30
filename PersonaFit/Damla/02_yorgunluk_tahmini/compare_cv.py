"""Compare four CV protocols on development participants only."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score

DEV = {f'p{i:02d}' for i in range(1,17)} - {'p05','p12'}
COLS = ['history_wellness_fatigue_lag1','history_wellness_fatigue_mean7','history_movement_steps_total_lag1','history_cardio_heart_rate_mean_lag1','history_sleep_minutesAsleep_lag1']
METRICS = ['accuracy','balanced_accuracy','f1_high','mcc','roc_auc']

def require(condition, message):
    if not condition:
        raise ValueError(message)

def metrics(t,p,s):
    both = len(np.unique(t)) == 2
    return dict(accuracy=accuracy_score(t,p), balanced_accuracy=balanced_accuracy_score(t,p) if both else np.nan, f1_high=f1_score(t,p,zero_division=0), mcc=matthews_corrcoef(t,p) if both else np.nan, roc_auc=roc_auc_score(t,s) if both else np.nan)

def main():
    root = Path(__file__).resolve().parent.parent / 'outputs'
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features',type=Path,default=root/'fatigue_daily.csv')
    p.add_argument('--split',type=Path,default=root/'split.json')
    p.add_argument('--out',type=Path,default=root/'cv_comparison')
    a=p.parse_args()
    split=json.loads(a.split.read_text(encoding='utf-8-sig'))
    require(set(split['test'])=={'p05','p12'} and set(split['development'])==DEV and split['high_fatigue_threshold']==2, 'Unexpected sealed split')
    d=pd.read_csv(a.features).sort_values(['participant','date']).reset_index(drop=True)
    require(set(d.participant)==DEV and not d.duplicated(['participant','date']).any() and d.fatigue.between(1,5).all(), 'Invalid development data')
    y=(d.fatigue<=2).astype(int).to_numpy(); g=d.participant.to_numpy(); X=d[COLS]
    require(not np.isinf(X.to_numpy()).any(), 'Infinite features')
    grouped=[]; seen=[]
    require(len(split['folds'])==7, 'Expected seven folds')
    for i,f in enumerate(split['folds'],1):
        tr,va=set(f['train']),set(f['validation'])
        require(f['fold']==i and len(f['train'])==len(tr)==12 and len(f['validation'])==len(va)==2 and not tr&va and tr|va==DEV, 'Invalid fold')
        seen.extend(va)
        grouped.append((np.flatnonzero(np.isin(g,list(tr))),np.flatnonzero(np.isin(g,list(va)))))
    require(sorted(seen)==sorted(DEV), 'Validation coverage invalid')
    splits={'StratifiedKFold10':list(StratifiedKFold(10,shuffle=True,random_state=42).split(X,y)), 'Grouped7':grouped, 'GroupKFold10':list(GroupKFold(10).split(X,y,g)), 'LOSO14':list(LeaveOneGroupOut().split(X,y,g))}
    rows=[]; folds=[]
    for name,cv in splits.items():
        for model in ['Dummy','LogisticRegression']:
            pred=np.full(len(y),-1); prob=np.full(len(y),np.nan); local=[]
            for i,(tr,va) in enumerate(cv,1):
                overlap=len(set(g[tr])&set(g[va]))
                require(name=='StratifiedKFold10' or overlap==0, 'Participant overlap')
                require(not np.intersect1d(tr,va).size and (pred[va]==-1).all() and len(np.unique(y[tr]))==2, 'Invalid fold rows or training classes')
                estimator=DummyClassifier(strategy='most_frequent') if model=='Dummy' else make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),LogisticRegression(max_iter=1000,random_state=42))
                estimator.fit(X.iloc[tr],y[tr]); pred[va]=estimator.predict(X.iloc[va]); prob[va]=estimator.predict_proba(X.iloc[va])[:,1]
                row=dict(protocol=name,model=model,fold=i,train_rows=len(tr),validation_rows=len(va),overlap_participants=overlap,validation_participants=';'.join(sorted(set(g[va]))),validation_high=int(y[va].sum()),**metrics(y[va],pred[va],prob[va]))
                folds.append(row); local.append(row)
            require((pred>=0).all() and np.isfinite(prob).all(), 'Incomplete OOF predictions')
            summary=dict(protocol=name,model=model,n_folds=len(cv),**metrics(y,pred,prob))
            frame=pd.DataFrame(local)
            for m in METRICS:
                summary[m+'_fold_mean']=frame[m].mean(); summary[m+'_fold_std']=frame[m].std(ddof=1); summary[m+'_valid_folds']=frame[m].count()
            rows.append(summary)
    a.out.mkdir(parents=True,exist_ok=True)
    result=pd.DataFrame(rows); result.to_csv(a.out/'cv_summary.csv',index=False); pd.DataFrame(folds).to_csv(a.out/'cv_folds.csv',index=False)
    (a.out/'cv_config.json').write_text(json.dumps(dict(features=COLS,threshold=2,seed=42,test=['p05','p12'],grouped7_folds=split['folds'],summary_metrics='pooled out-of-fold; fold std sample (ddof=1); undefined metrics omitted from fold averages',models=['Dummy','LogisticRegression']),indent=2)+'\n',encoding='utf-8')
    print(result[['protocol','model',*METRICS]].to_string(index=False)); print('Reports:',a.out)
if __name__=='__main__': main()
