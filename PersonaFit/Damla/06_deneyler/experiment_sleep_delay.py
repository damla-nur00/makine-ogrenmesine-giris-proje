"""Exploratory sleep delay comparison on fixed development folds."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, balanced_accuracy_score, matthews_corrcoef, mean_absolute_error, mean_squared_error
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
KEYS=['participant','date','fatigue']; DELAYS=(0,15,30,60)
DEV={f'p{i:02d}' for i in range(1,17)}-{'p05','p12'}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def metrics(y,p,r):
    h=(y<=2).astype(int); z=p>=.5; both=len(set(h))==2
    return dict(ap=average_precision_score(h,p) if both else np.nan,auc=roc_auc_score(h,p) if both else np.nan,f1=f1_score(h,z,zero_division=0),balanced_accuracy=balanced_accuracy_score(h,z) if both else np.nan,mcc=matthews_corrcoef(h,z) if both else np.nan,mae=mean_absolute_error(y,r),rmse=mean_squared_error(y,r)**.5,high_mae=mean_absolute_error(y[h==1],r[h==1]) if h.any() else np.nan)
def main():
    a=argparse.ArgumentParser(description=__doc__)
    for delay in DELAYS:
        folder='sleep_timing_corrected' if delay==0 else f'sleep_delay_{delay}'
        a.add_argument(f'--data-{delay}',type=Path,default=ROOT/'outputs'/folder/'fatigue_daily.csv'); a.add_argument(f'--audit-{delay}',type=Path,default=ROOT/'outputs'/folder/'data_audit.json')
    a.add_argument('--split',type=Path,default=ROOT/'outputs/split.json'); a.add_argument('--model-module-dir',type=Path,default=ROOT/'02_yorgunluk_tahmini'); a.add_argument('--out-dir',type=Path,default=ROOT/'outputs/sleep_delay_experiment'); a.add_argument('--bootstrap',type=int,default=2000); a=a.parse_args()
    sys.path.insert(0,str(a.model_module_dir)); from fatigue_models import add_personal_features
    if sha(a.split)!='d095f235f8797d8f14e9ff4bf77422fbb6aaf682e08523e4480d77b75ff98e10': raise ValueError('Frozen split hash mismatch')
    split=json.loads(a.split.read_text(encoding='utf-8-sig')); assert set(split['development'])==DEV and set(split['test'])=={'p05','p12'}
    frames={}; provenance={}; coverage=[]
    for delay in DELAYS:
        path=getattr(a,f'data_{delay}'); apath=getattr(a,f'audit_{delay}'); audit=json.loads(apath.read_text(encoding='utf-8-sig'))
        if audit['sleep_delay_minutes']!=delay or audit['test_participants_included'] or audit['feature_count']!=299: raise ValueError(f'Wrong scenario {delay}')
        if set(pd.read_csv(path,usecols=['participant']).participant)!=DEV: raise ValueError('Development only')
        d=pd.read_csv(path,parse_dates=['date']).sort_values(KEYS[:2]).reset_index(drop=True)
        if d.shape!=(1512,302) or d.duplicated(KEYS[:2]).any() or d.date.isna().any() or not d.fatigue.between(1,5).all() or (d.fatigue<=2).sum()!=506: raise ValueError('Invalid snapshot')
        cols=sorted(set(d)-set(KEYS)); assert not np.isinf(d[cols].to_numpy(float)).any()
        if delay and (not d[KEYS].equals(frames[0][KEYS]) or cols!=basecols): raise ValueError('Scenario mismatch')
        if delay==0: basecols=cols
        for c in cols:
            if abs(d[c].isna().mean()-audit['feature_missing_fraction'][c])>1e-10: raise ValueError(f'Audit mismatch {delay} {c}')
        e=add_personal_features(d).reset_index(drop=True); assert len(e.columns)==339
        frames[delay]=e; provenance[str(delay)]={'csv_sha256':sha(path),'audit_sha256':sha(apath)}
        m=[c for c in cols if c.startswith('morning_sleep_')]; direct=[c for c in m if not c.endswith('_delta28')]; delta=[c for c in m if c.endswith('_delta28')]; assert len(direct)==len(delta)==16
        for pid,g in [('ALL',d),*d.groupby('participant')]:
            coverage.append(dict(delay=delay,participant=pid,days=len(g),morning_days=int(g[direct].notna().any(axis=1).sum()),direct_cells=int(g[direct].count().sum()),delta_cells=int(g[delta].count().sum()),missing_fraction=g[cols].isna().to_numpy().mean()))
    base=frames[0]; y=base.fatigue.to_numpy(); h=(y<=2).astype(int)
    hist=['history_wellness_fatigue_'+s for s in ['lag1','last7','mean7','mean28']]
    personal=hist+['p_n','p_mean','p_median','p_mean14','p_std','p_high_rate','p_low_rate','p_mean14_calendar','fat_trend','fat_vs_pers']
    core=[hist[0],hist[2],hist[3],'p_mean','p_std','fat_trend','fat_vs_pers','history_wellness_readiness_lag1','history_wellness_soreness_lag1']
    new13=[c for c in personal if c not in ['p_median','p_mean14','p_mean14_calendar']]+['history_wellness_readiness_lag1','history_wellness_soreness_lag1']
    morning=sorted(c for c in base if c.startswith('morning_sleep_')); two=['morning_sleep_score_overall_score_delta28','morning_sleep_minutesAsleep_delta28']; direct=[c for c in morning if not c.endswith('_delta28')]; delta=[c for c in morning if c.endswith('_delta28')]
    groups={'personal14':personal,'core9':core,'new13':new13,'core9_history_sleep4':core+['dv_sleep_score_overall_score','dw_sleep_score_overall_score','history_sleep_efficiency_mean7','history_sleep_minutesAsleep_mean7']}
    variants={'none':[],'morning2':two,'direct16':direct,'delta16':delta,'all32':morning}
    folds=[]; seen=[]
    for f in split['folds']:
        tr=set(f['train']); va=set(f['validation']); assert len(tr)==12 and len(va)==2 and not tr&va and tr|va==DEV
        folds.append((f['fold'],np.flatnonzero(base.participant.isin(tr)),np.flatnonzero(base.participant.isin(va)))); seen+=list(va)
    assert len(folds)==7 and sorted(seen)==sorted(DEV)
    rows=[]; foldrows=[]; personrows=[]; predictions=[]; comparisons=[]
    with threadpool_limits(limits=1):
        for delay,e in frames.items():
            for group,features in groups.items():
                for variant,extra in variants.items():
                    cs=features+extra; assert len(cs)==len(set(cs)) and set(cs)<=set(e)
                    x=e[cs]; p=np.full(len(y),np.nan); r=p.copy()
                    for fid,tr,va in folds:
                        def pipe(model): return make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),model)
                        clf=pipe(LogisticRegression(C=.01,class_weight='balanced',max_iter=3000,random_state=42)); reg=pipe(Ridge(alpha=10))
                        clf.fit(x.iloc[tr],h[tr]); reg.fit(x.iloc[tr],y[tr]); p[va]=clf.predict_proba(x.iloc[va])[:,1]; r[va]=np.clip(reg.predict(x.iloc[va]),1,5)
                        foldrows.append(dict(delay=delay,group=group,variant=variant,fold=fid,**metrics(y[va],p[va],r[va])))
                    assert np.isfinite(p).all() and np.isfinite(r).all()
                    row=dict(delay=delay,group=group,variant=variant,n_features=len(cs),**metrics(y,p,r)); aucs=[]
                    for pid,idx in base.groupby('participant').indices.items():
                        m=metrics(y[idx],p[idx],r[idx]); personrows.append(dict(delay=delay,group=group,variant=variant,participant=pid,**m))
                        if h[idx].sum()>=3 and (1-h[idx]).sum()>=3: aucs.append(m['auc'])
                    row['within_person_auc']=np.mean(aucs); rows.append(row)
                    q=base[KEYS].copy(); q['delay']=delay; q['group']=group; q['variant']=variant; q['high']=h; q['probability']=p; q['regression']=r; predictions.append(q)
            print(f'{delay} min: completed',flush=True)
    summary=pd.DataFrame(rows); oof=pd.concat(predictions,ignore_index=True)
    rng=np.random.default_rng(42); clusters=list(base.groupby('participant').indices.values()); draws=[np.concatenate([clusters[i] for i in rng.integers(0,len(clusters),len(clusters))]) for _ in range(a.bootstrap)]
    for (delay,group),g in oof.groupby(['delay','group']):
        b=g[g.variant=='none']; t=g[g.variant=='all32']; assert b[KEYS].reset_index(drop=True).equals(t[KEYS].reset_index(drop=True)); bp=b.probability.to_numpy(); tp=t.probability.to_numpy(); br=b.regression.to_numpy(); tr=t.regression.to_numpy()
        for metric,fn in [('ap',lambda i:average_precision_score(h[i],tp[i])-average_precision_score(h[i],bp[i])),('mae',lambda i:np.mean(abs(y[i]-tr[i])-abs(y[i]-br[i])))]:
            vals=[fn(i) for i in draws if len(set(h[i]))==2]; lo,hi=np.quantile(vals,[.025,.975]); comparisons.append(dict(delay=delay,group=group,metric=metric,delta=fn(np.arange(len(y))),ci_low=lo,ci_high=hi,bootstrap_draws=len(vals)))
    out=a.out_dir; out.mkdir(parents=True,exist_ok=True)
    for name,df in [('coverage',pd.DataFrame(coverage)),('metrics',summary),('fold_metrics',pd.DataFrame(foldrows)),('participant_metrics',pd.DataFrame(personrows)),('oof_predictions',oof),('paired_bootstrap',pd.DataFrame(comparisons))]: df.to_csv(out/f'{name}.csv',index=False)
    (out/'config.json').write_text(json.dumps(dict(provenance=provenance,split_sha256=sha(a.split),groups=groups,variants=variants,models={'logistic':'C=.01 balanced seed42','ridge':'alpha10'},threshold=.5,bootstrap=a.bootstrap,limitations=['Exploratory on reused development folds','Delay is hypothetical; actual sync and submission time unverified','Historical sleep features can also change with delay; compare matched none within each scenario','Bootstrap conditional on fixed OOF predictions','No test access or final model selection']),indent=2),encoding='utf-8')
    print(summary[summary.variant.isin(['none','all32'])].to_string(index=False)); print('Outputs:',out)
if __name__=='__main__': main()
