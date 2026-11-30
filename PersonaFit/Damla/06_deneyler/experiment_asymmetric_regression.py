"""Exploratory grouped CV: asymmetric squared loss and quantile regression.
Run from 06_deneyler; no sealed test data. Fixed candidates, no threshold tuning.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.linear_model import Ridge

KEY=['participant','date','fatigue']
CASES=['legacy/core9','legacy/core9_plus_sleep4','legacy/original13','legacy/new13_previous','ablation/personal14','ablation/personal14_plus_delta_all','ablation/core9_plus_delta_all','sleep/0/core9/all32','sleep/15/core9/all32','sleep/30/core9/all32','sleep/60/core9/all32']
RATIOS=[1.,1.5,2.,3.,5.]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def asym_ridge(x,y,z,ratio):
    x=np.column_stack([np.ones(len(x)),x]); z=np.column_stack([np.ones(len(z)),z]); pen=np.ones(x.shape[1]); pen[0]=0
    def objective(b):
        e=x@b-y; w=np.where(e>0,ratio,1.); return (np.sum(w*e**2)+10*np.sum(pen*b*b),2*x.T@(w*e)+20*pen*b)
    b=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':2000,'ftol':1e-12,'gtol':1e-7})
    if not b.success: raise RuntimeError(b.message)
    return z@b.x

def metrics(y,p):
    e=p-y; h=y<=2; alert=p<=2.5; tp=np.sum(h&alert); fp=np.sum(~h&alert)
    return dict(n=len(y),high_n=int(h.sum()),mae=float(np.mean(abs(e))),rmse=float(np.sqrt(np.mean(e**2))),high_mae=float(np.mean(abs(e[h]))) if h.any() else None,high_overestimate=float(np.mean(np.maximum(e[h],0))) if h.any() else None,high_bias=float(np.mean(e[h])) if h.any() else None,overestimate=float(np.mean(np.maximum(e,0))),alert_recall=float(tp/h.sum()) if h.any() else None,alert_precision=float(tp/(tp+fp)) if tp+fp else 0.,specificity=float(np.mean(~alert[~h])) if (~h).any() else None,fn=int(np.sum(h&~alert)),fp=int(fp),ap=float(average_precision_score(h,-p)) if h.any() else None,auc=float(roc_auc_score(h,-p)) if h.any() and (~h).any() else None)

def main():
    root=Path(__file__).resolve().parents[1]; a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--data-dir',type=Path,default=root/'outputs/extended_features_v3'); a.add_argument('--split',type=Path,default=root/'outputs/split.json'); a.add_argument('--recipes',type=Path,default=root/'outputs/extended_ablation_v3/new_case_recipes.json'); a.add_argument('--optimization-config',type=Path,default=root/'outputs/optimization_v1/config.json'); a.add_argument('--out-dir',type=Path,default=root/'outputs/asymmetric_regression'); a.add_argument('--smoke',action='store_true'); args=a.parse_args()
    config=json.loads(args.optimization_config.read_text()); registry=args.data_dir/'case_registry.json'; files={k:args.data_dir/('fatigue_extended.csv' if k=='extended_0' else k+'.csv') for k in config['input_hashes']}; assert {k:sha(v) for k,v in files.items()}==config['input_hashes']; assert sha(registry)==config['registry'] and sha(args.recipes)==config['recipes'] and sha(args.split)==config['split']
    cases={c['case_id']:(c['dataset'],c['features']) for c in json.loads(registry.read_text())['cases']}; recipes=json.loads(args.recipes.read_text()); cases.update({'ablation/'+k:('extended_0',v['features']) for k,v in recipes.items() if v['kind']=='fixed'})
    ds={k:pd.read_csv(v).sort_values(KEY[:2]).reset_index(drop=True) for k,v in files.items()}; d=ds['extended_0']; y=d.fatigue.to_numpy(float); ids=d.participant.to_numpy(); split=json.loads(args.split.read_text()); assert len(d)==1512 and (y<=2).sum()==506 and set(ids)==set(split['development']) and not set(ids)&{'p05','p12'} and not d.duplicated(KEY[:2]).any(); assert all(t[KEY].equals(d[KEY]) for t in ds.values()); assert split['high_fatigue_threshold']==2 and len(split['folds'])==7
    chosen=CASES[:1] if args.smoke else CASES; folds=split['folds'][:1] if args.smoke else split['folds']; jobs=[('asymmetric_ridge',r) for r in RATIOS]+[('quantile_gb',r) for r in RATIOS]+[('squared_gb',1.)]; rows=[]; fm=[]; selected=[]; out=args.out_dir; out.mkdir(parents=True,exist_ok=True)
    for f in folds:
        tr=np.isin(ids,f['train']); va=np.isin(ids,f['validation']); assert not (tr&va).any() and (tr|va).all()
        for case in chosen:
            k,fs=cases[case]; assert not set(fs)&set(KEY); x=ds[k].loc[tr,fs].to_numpy(float); z=ds[k].loc[va,fs].to_numpy(float); good=np.isfinite(x).any(0); assert good.any() and not np.isinf(x).any() and not np.isinf(z).any(); imp=SimpleImputer(strategy='median'); sc=StandardScaler(); x=sc.fit_transform(imp.fit_transform(x[:,good])); z=sc.transform(imp.transform(z[:,good])); selected.append(dict(fold=f['fold'],case=case,features=json.dumps([c for c,g in zip(fs,good) if g])))
            for model,r in jobs:
                if model=='asymmetric_ridge':
                    p=asym_ridge(x,y[tr],z,r)
                    if r==1: assert np.max(abs(p-Ridge(alpha=10).fit(x,y[tr]).predict(z)))<.002
                else:
                    kw={'loss':'quantile','alpha':1/(1+r)} if model=='quantile_gb' else {'loss':'squared_error'}; p=GradientBoostingRegressor(n_estimators=60,max_depth=2,random_state=42,**kw).fit(x,y[tr]).predict(z)
                p=np.clip(p,1,5); assert np.isfinite(p).all(); meta=dict(case=case,model=model,ratio=r,fold=f['fold']); rows.append(d.loc[va,KEY].assign(prediction=p,**meta)); fm.append(dict(**meta,**metrics(y[va],p)))
        print('Fold',f['fold'],'completed',flush=True)
    oof=pd.concat(rows,ignore_index=True); result=[]
    for (case,model,r),g in oof.groupby(['case','model','ratio']):
        assert not g.duplicated(KEY[:2]).any(); assert len(g)==sum(np.isin(ids,f['validation']).sum() for f in folds); result.append(dict(case=case,model=model,ratio=r,**metrics(g.fatigue.to_numpy(),g.prediction.to_numpy())))
    pd.DataFrame(result).to_csv(out/'metrics.csv',index=False); pd.DataFrame(fm).to_csv(out/'fold_metrics.csv',index=False); oof.to_csv(out/'oof_predictions.csv',index=False); pd.DataFrame(selected).to_csv(out/'fold_selected_features.csv',index=False); (out/'summary.json').write_text(json.dumps(dict(cases=chosen,ratios=RATIOS,jobs=len(result),fits=len(fm),folds=len(folds),test_read=False,exploratory=True,smoke=args.smoke,input_hashes=config['input_hashes'],split=sha(args.split),limitations=['Fixed development candidates, not independent nested CV','Quantile loss is asymmetric absolute loss, Ridge uses asymmetric squared loss','All overestimates penalized, not only high-fatigue days','Morning availability conditional; delay is not a tunable parameter']),indent=2)); print('Completed',len(fm),'fits')
if __name__=='__main__': main()
