"""Freeze PersonaFit fatigue models on development data only. No sealed test input.
Uses the fixed-feature linear/elastic subset of the completed nested libraries.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
import argparse, json, hashlib, warnings
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss, confusion_matrix, mean_absolute_error

KEY=['participant','date','fatigue']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def save(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')
def require(ok,msg):
    if not ok: raise ValueError(msg)
def estimator(j):
    kw=dict(C=.01,class_weight='balanced',max_iter=3000,random_state=42)
    if j['model']=='elastic': kw.update(C=.1,penalty='elasticnet',solver='saga',l1_ratio=.5)
    kw.update(j['params']); return LogisticRegression(**kw)
def fit(j,frame,features,tr,h):
    x=frame.iloc[tr][features].to_numpy(float)
    require(not np.isinf(x).any(),'Infinite input')
    fs=[f for f,g in zip(features,np.isfinite(x).any(axis=0)) if g]; require(bool(fs),'No available features')
    imp=SimpleImputer(strategy='median'); scale=StandardScaler(); x=scale.fit_transform(imp.fit_transform(frame.iloc[tr][fs].to_numpy(float)))
    m=estimator(j)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter('always'); m.fit(x,h[tr],sample_weight=np.where(h[tr]==1,j['weight'],1.) if j['weight']!=1 else None)
    return dict(features=fs,imputer=imp,scaler=scale,estimator=m),sorted(set(str(w.message) for w in ws))
def raw(bundle,frame):
    x=frame[bundle['features']].to_numpy(float); require(not np.isinf(x).any(),'Infinite prediction input')
    return bundle['estimator'].predict_proba(bundle['scaler'].transform(bundle['imputer'].transform(x)))[:,1]
def calibration(s,h): return LogisticRegression(C=1.,solver='lbfgs',max_iter=1000).fit(s.reshape(-1,1),h)
def calibrated(m,s): return m.predict_proba(s.reshape(-1,1))[:,1]
def assess(h,s,q):
    pos=np.sort(q[h==1])[::-1]; th=float(pos[int(np.ceil(.8*len(pos)))-1]); tn,fp,fn,tp=confusion_matrix(h,q>=th,labels=[0,1]).ravel()
    return dict(threshold=th,ap=float(average_precision_score(h,s)),calibrated_ap=float(average_precision_score(h,q)),auc=float(roc_auc_score(h,s)),brier=float(brier_score_loss(h,q)),log_loss=float(log_loss(h,q,labels=[0,1])),recall=float(tp/(tp+fn)),specificity=float(tn/(tn+fp)),precision=float(tp/max(1,tp+fp)),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))
def main():
    root=Path(__file__).resolve().parents[1]; p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=root/'outputs/extended_features_v3'); p.add_argument('--registry',type=Path); p.add_argument('--split',type=Path,default=root/'outputs/split.json'); p.add_argument('--history-config',type=Path,default=root/'outputs/nested_history/config.json'); p.add_argument('--morning-config',type=Path,default=root/'outputs/nested_morning/config.json'); p.add_argument('--out-dir',type=Path,default=root/'outputs/final_models'); a=p.parse_args()
    hc,mc=read(a.history_config),read(a.morning_config); reg=a.registry or a.data_dir/'case_registry.json'
    for k in ('input_hashes','registry','split','recipes','code','versions'): require(hc[k]==mc[k],f'Config mismatch: {k}')
    require(not hc['smoke'] and not mc['smoke'] and not hc['test_read'] and not mc['test_read'],'Invalid source config')
    require(sha(reg)==hc['registry'] and sha(a.split)==hc['split'],'Registry or split hash mismatch')
    split=read(a.split); require(set(split['test'])=={'p05','p12'},'Unexpected test identities')
    ds={}
    for k,expected in hc['input_hashes'].items():
        path=a.data_dir/('fatigue_extended.csv' if k=='extended_0' else k+'.csv'); require(sha(path)==expected,f'Input hash mismatch: {k}')
        # Hash-verified development-only inputs from the completed nested experiment.
        ds[k]=pd.read_csv(path).sort_values(KEY[:2]).reset_index(drop=True)
        require(set(ds[k].participant)==set(split['development']) and not set(ds[k].participant)&set(split['test']), 'Non-development participants')
    d=ds['extended_0']; y=d.fatigue.to_numpy(float); h=(y<=2).astype(int); ids=d.participant.to_numpy()
    require(len(d)==1512 and h.sum()==506 and not d.duplicated(KEY[:2]).any() and all(f[KEY].equals(d[KEY]) for f in ds.values()),'Unexpected development data')
    registry={c['case_id']:c for c in read(reg)['cases']}; library={**hc['library'],**mc['library']}; require(set(library)=={'history','delay_0','delay_15','delay_30','delay_60'},'Missing scenarios')
    folds=list(GroupKFold(4).split(y,groups=ids)); require(all(not set(ids[t])&set(ids[v]) for t,v in folds),'Group overlap'); require(np.array_equal(np.sort(np.concatenate([v for t,v in folds])),np.arange(len(d))),'OOF coverage')
    out=a.out_dir; require(not out.exists() or not any(out.iterdir()),'Output directory must be empty; do not overwrite frozen models'); out.mkdir(parents=True,exist_ok=True)
    rows=[]; selections=[]; oof=[]; allidx=np.arange(len(d)); reference=np.empty(len(d)); median=np.empty(len(d))
    for tr,va in folds:
        for col,target,fallback in [('p_high_rate',reference,h[tr].mean()),('p_median',median,np.median(y[tr]))]:
            x=d.iloc[va][col].to_numpy(float); target[va]=np.where(np.isfinite(x),x,fallback)
    refcal=calibration(reference,h); refq=calibrated(refcal,reference); refmetrics=assess(h,reference,refq)
    for sc,jobs in library.items():
        candidates=[]
        for j in jobs:
            if j['task']!=0 or j['model'] not in ('linear','elastic') or j['case'] not in registry: continue
            r=registry[j['case']]; fs=r['features']; require(not set(fs)&set(KEY),'Target or key feature'); require(sc!='history' or not any(c.startswith('morning_') or c.endswith(('__delta_all','__delta28_conservative')) for c in fs),'Morning feature in history')
            frame=ds[r['dataset']]; s=np.full(len(d),np.nan); ws=set()
            for tr,va in folds:
                b,w=fit(j,frame,fs,tr,h); s[va]=raw(b,frame.iloc[va]); ws.update(w)
            require(np.isfinite(s).all(),'Missing OOF'); cal=calibration(s,h); q=calibrated(cal,s); met=assess(h,s,q)
            rec=dict(scenario=sc,**j,**met,warnings=sorted(ws)); rows.append(rec); candidates.append((rec,s,q,cal))
        require(bool(candidates),'No candidates'); rec,s,q,cal=max(candidates,key=lambda z:(z[0]['specificity'],z[0]['ap']))
        r=registry[rec['case']]; bundle,w=fit(rec,ds[r['dataset']],r['features'],allidx,h)
        bundle.update(calibrator=cal,threshold=rec['threshold'],scenario=sc,dataset=r['dataset'],case=rec['case'],model=rec['model'],params=rec['params'],weight=rec['weight'],high_fatigue_threshold=2)
        name=f'{sc}_classifier.joblib'; joblib.dump(bundle,out/name); restored=joblib.load(out/name); require(np.allclose(raw(bundle,ds[r['dataset']].iloc[:5]),raw(restored,ds[r['dataset']].iloc[:5])),'Serialization mismatch')
        selections.append(dict(**rec,dataset=r['dataset'],features=bundle['features'],artifact=name,final_warnings=w,calibration_coef=float(cal.coef_[0,0]),calibration_intercept=float(cal.intercept_[0])))
        for i in allidx: oof.append(dict(scenario=sc,participant=ids[i],date=str(d.date.iloc[i]),fatigue=float(y[i]),raw=float(s[i]),value=float(q[i]),alert=bool(q[i]>=rec['threshold'])))
        print(sc,rec['model'],rec['case'], 'OOF specificity',round(rec['specificity'],4),flush=True)
    baseline=dict(score_feature='p_median',score_fallback=float(np.median(y)),risk_feature='p_high_rate',risk_fallback=float(h.mean()),risk_calibration_coef=float(refcal.coef_[0,0]),risk_calibration_intercept=float(refcal.intercept_[0]),risk_threshold=refmetrics['threshold'],oof_risk_metrics=refmetrics,oof_median_mae=float(mean_absolute_error(y,median)),oof_median_high_mae=float(mean_absolute_error(y[h==1],median[h==1])))
    save(out/'personal_reference.json',baseline); save(out/'final_selections.json',selections); pd.DataFrame(rows).to_csv(out/'candidate_scores.csv',index=False); pd.DataFrame(oof).to_csv(out/'development_oof.csv',index=False)
    save(out/'manifest.json',dict(test_read=False,development_participants=sorted(set(ids)),development_days=len(d),high_days=int(h.sum()),inner_folds=[dict(train=sorted(set(ids[t])),validation=sorted(set(ids[v]))) for t,v in folds],candidate_count=len(rows),candidate_fits=4*len(rows),final_refits=len(selections),primary='history',morning_scenarios='Conditional alternatives; choose by verified availability, not performance',selection_rule='Max specificity at >=80% apparent calibrated OOF recall; tie-break raw AP; fixed-feature linear/elastic only',limitations=['Post-hoc restricted library; OOF selection/calibration/threshold metrics are apparent, not independent','Reference retained separately, not eligible for ML classifier selection','Past reports required; no validated cold-start performance','Not a clinical safety model; no causal exercise effect estimated'],versions={k:version(k) for k in ('numpy','pandas','scikit-learn','joblib','scipy')},source_configs={'history':sha(a.history_config),'morning':sha(a.morning_config)},input_hashes=hc['input_hashes'],registry=hc['registry'],split=hc['split'],artifacts={f.name:sha(f) for f in sorted(out.iterdir())},script=sha(Path(__file__))))
    print('Frozen models saved; sealed test not used.',flush=True)
if __name__=='__main__': main()
