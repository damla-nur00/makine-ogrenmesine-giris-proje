"""Exploratory window and minimum-support comparison; frozen development folds only."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, balanced_accuracy_score, matthews_corrcoef, mean_absolute_error, mean_squared_error
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]; KEYS=['participant','date']; DEV={f'p{i:02d}' for i in range(1,17)}-{'p05','p12'}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def metrics(y,p,r):
    h=y<=2; both=h.any() and (~h).any(); z=p>=.5
    return dict(ap=average_precision_score(h,p) if both else np.nan,auc=roc_auc_score(h,p) if both else np.nan,f1=f1_score(h,z,zero_division=0),balanced_accuracy=balanced_accuracy_score(h,z) if both else np.nan,mcc=matthews_corrcoef(h,z) if both else np.nan,mae=mean_absolute_error(y,r),rmse=mean_squared_error(y,r)**.5,high_mae=mean_absolute_error(y[h],r[h]) if h.any() else np.nan)
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--reference',type=Path,default=ROOT/'outputs/sleep_timing_corrected/fatigue_daily.csv')
    a.add_argument('--audit-dir',type=Path,default=ROOT/'outputs/data_audit/time_windows')
    a.add_argument('--split',type=Path,default=ROOT/'outputs/split.json')
    a.add_argument('--out-dir',type=Path,default=ROOT/'outputs/time_window_experiment')
    a=a.parse_args(); audit=json.loads((a.audit_dir/'summary.json').read_text(encoding='utf-8-sig'))
    if audit['reference_sha256']!=sha(a.reference) or audit['delay_minutes']!=0 or audit['history_mismatches'] or audit['special_mismatches'] or audit['test_read']: raise ValueError('Audit/reference mismatch')
    if sha(a.split)!='d095f235f8797d8f14e9ff4bf77422fbb6aaf682e08523e4480d77b75ff98e10': raise ValueError('Frozen split mismatch')
    split=json.loads(a.split.read_text(encoding='utf-8-sig')); assert set(split['development'])==DEV and set(split['test'])=={'p05','p12'}
    d=pd.read_csv(a.reference).set_index(KEYS).sort_index(); assert d.index.is_unique and len(d)==1512 and set(d.index.get_level_values(0))==DEV and d.fatigue.between(1,5).all() and (d.fatigue<=2).sum()==506
    path=a.audit_dir/'window_daily_support.csv'; t=pd.read_csv(path,dtype={'window':str}); assert len(t)==1512*77*6 and not t.duplicated(KEYS+['base','window']).any() and set(t.participant)==DEV and set(t.window)=={'1','3','7','14','28','all'}
    assert t.base.nunique()==77 and (t.eligible_days>=0).all() and (t.available==(t.eligible_days>0)).all()
    bases=sorted(t.base.unique()); matrices={}
    for w,g in t.groupby('window'):
        for op in ['mean','sum','last','eligible_days']:
            x=g.pivot(index=KEYS,columns='base',values=op).sort_index().reindex(columns=bases)
            assert x.index.equals(d.index); matrices[w,op]=x
        assert matrices[w,'eligible_days'].notna().all().all()
        assert matrices[w,'mean'].notna().equals(matrices[w,'eligible_days'].gt(0))
    # Revalidate audit values against existing feature columns, rather than trusting summary alone.
    checked=0
    for b in bases:
        for suffix,w,op in [('lag1','1','last'),('last7','7','last'),('mean7','7','mean'),('mean28','28','mean'),('sum7','7','sum'),('sum28','28','sum')]:
            c=f'history_{b}_{suffix}'
            if c in d:
                if not np.allclose(d[c],matrices[w,op][b],rtol=1e-9,atol=1e-8,equal_nan=True): raise ValueError(c)
                checked+=1
    # Same raw series across windows. Compact group defined by earlier Core9's raw sources + sleep.
    groups={'compact5':['wellness_fatigue','wellness_readiness','wellness_soreness','sleep_score_overall_score','sleep_minutesAsleep'], 'all77':bases}
    assert set(groups['compact5'])<=set(bases)
    # No same-day data in main experiment. Personal history is strictly shifted, optional fixed anchor.
    fatigue=d.fatigue; g=fatigue.groupby(level=0); prior=g.shift(1)
    anchor=pd.DataFrame({'p_mean':prior.groupby(level=0).transform(lambda s:s.expanding().mean()),'p_std':prior.groupby(level=0).transform(lambda s:s.expanding(min_periods=5).std()),'p_n':g.cumcount()},index=d.index)
    cases={}; definitions={}
    def add(name,group,parts,extra=None):
        bs=groups[group]; frames=[]; desc=[]
        for w,op,m in parts:
            x=matrices[w,op][bs].where(matrices[w,'eligible_days'][bs]>=m).copy(); x.columns=[f'{b}__{op}{w}_min{m}' for b in bs]; frames.append(x); desc.append([w,op,m])
        if extra is not None: frames.append(extra)
        x=pd.concat(frames,axis=1); assert x.columns.is_unique and not np.isinf(x.to_numpy()).any()
        cases[name]=x; definitions[name]={'group':group,'parts':desc,'extra':[] if extra is None else list(extra.columns),'features':list(x.columns)}
    for group,bs in groups.items():
        for w in ['1','3','7','14','28','all']:
            for m in [1,3,7,14,28,60,90]:
                if w!='all' and m>int(w): continue
                add(f'{group}_mean{w}_min{m}',group,[(w,'mean',m)])
        add(f'{group}_short',group,[(w,'mean',1) for w in ['1','3','7']])
        add(f'{group}_short_all',group,[(w,'mean',1) for w in ['1','3','7','all']])
        add(f'{group}_short_28',group,[(w,'mean',1) for w in ['1','3','7','28']])
        add(f'{group}_last_all',group,[('all','last',1)])
        counts=matrices['all','eligible_days'][bs].add_suffix('__count_all')
        add(f'{group}_mean_all_count',group,[('all','mean',1)],counts)
        dv=(matrices['1','mean'][bs]-matrices['all','mean'][bs]).add_suffix('__dv_all'); dw=(matrices['7','mean'][bs]-matrices['all','mean'][bs]).add_suffix('__dw_all')
        add(f'{group}_short_all_deviation',group,[(w,'mean',1) for w in ['1','7','all']],pd.concat([dv,dw],axis=1))
        add(f'{group}_mean7_anchor',group,[('7','mean',1)],anchor)
        add(f'{group}_mean_all_anchor',group,[('all','mean',1)],anchor)
    # Sums only for bases for which the original pipeline already defines sums.
    sum_bases=[b for b in bases if f'history_{b}_sum7' in d]; groups['additive']=sum_bases
    for w in ['7','28','all']: add(f'additive_sum{w}', 'additive',[(w,'sum',1)])
    # Separate conditional same-day comparison; historical all baseline uses conservative start-of-day cutoff.
    bs=[b for b in bases if f'morning_{b}' in d]; groups['sleep16']=bs; assert len(bs)==16
    direct=d[[f'morning_{b}' for b in bs]].copy(); direct.columns=bs
    delta28=d[[f'morning_{b}_delta28' for b in bs]].copy()
    deltaall=(direct-matrices['all','mean'][bs]).add_suffix('__delta_all')
    delta28con=(direct-matrices['28','mean'][bs]).add_suffix('__delta28_conservative')
    add('sleep_history7','sleep16',[('7','mean',1)])
    add('sleep_history7_delta28_original','sleep16',[('7','mean',1)],delta28)
    add('sleep_history7_delta28_conservative','sleep16',[('7','mean',1)],delta28con)
    add('sleep_history7_delta_all','sleep16',[('7','mean',1)],deltaall)
    y=d.fatigue.to_numpy(); h=y<=2; folds=[]; seen=[]
    for f in split['folds']:
        tr=set(f['train']); va=set(f['validation']); assert len(tr)==12 and len(va)==2 and not tr&va and tr|va==DEV
        folds.append((f['fold'],np.flatnonzero(d.index.get_level_values(0).isin(tr)),np.flatnonzero(d.index.get_level_values(0).isin(va)))); seen+=list(va)
    assert len(folds)==7 and sorted(seen)==sorted(DEV)
    rows=[]; fr=[]; pr=[]; oof=[]; cold=[]; cov=[]
    with threadpool_limits(limits=1):
        for name,x in cases.items():
            p=np.full(len(y),np.nan); r=p.copy()
            for fid,tr,va in folds:
                def pipe(model): return make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),model)
                clf=pipe(LogisticRegression(C=.01,class_weight='balanced',max_iter=3000,random_state=42)); reg=pipe(Ridge(alpha=10))
                clf.fit(x.iloc[tr],h[tr]); reg.fit(x.iloc[tr],y[tr]); p[va]=clf.predict_proba(x.iloc[va])[:,1]; r[va]=np.clip(reg.predict(x.iloc[va]),1,5)
                fr.append(dict(case=name,fold=fid,**metrics(y[va],p[va],r[va])))
            assert np.isfinite(p).all() and np.isfinite(r).all()
            aucs=[]
            for pid,idx in d.groupby(level=0).indices.items():
                m=metrics(y[idx],p[idx],r[idx]); pr.append(dict(case=name,participant=pid,**m))
                if h[idx].sum()>=3 and (~h[idx]).sum()>=3: aucs.append(m['auc'])
            rows.append(dict(case=name,group=definitions[name]['group'],n_features=x.shape[1],missing_fraction=x.isna().to_numpy().mean(),within_person_auc=np.mean(aucs),**metrics(y,p,r)))
            for lo,hi in [(0,3),(3,7),(7,14),(14,28),(28,10000)]:
                idx=np.flatnonzero((anchor.p_n>=lo)&(anchor.p_n<hi))
                if len(idx): cold.append(dict(case=name,prior_labels_min=lo,prior_labels_max_exclusive=hi,days=len(idx),high_days=int(h[idx].sum()),**metrics(y[idx],p[idx],r[idx])))
            for pid,idx in [('ALL',np.arange(len(y))),*d.groupby(level=0).indices.items()]: cov.append(dict(case=name,participant=pid,days=len(idx),valid_cells=int(x.iloc[idx].count().sum()),total_cells=len(idx)*x.shape[1]))
            q=d.reset_index()[KEYS+['fatigue']]; q['case']=name; q['high']=h.astype(int); q['probability']=p; q['regression']=r; oof.append(q)
            print(name,flush=True)
    out=a.out_dir; out.mkdir(parents=True,exist_ok=True)
    for n,v in [('metrics',rows),('fold_metrics',fr),('participant_metrics',pr),('cold_start_metrics',cold),('coverage',cov)]: pd.DataFrame(v).to_csv(out/f'{n}.csv',index=False)
    pd.concat(oof,ignore_index=True).to_csv(out/'oof_predictions.csv',index=False)
    (out/'config.json').write_text(json.dumps(dict(reference_sha256=sha(a.reference),support_sha256=sha(path),split_sha256=sha(a.split),checked_existing_columns=checked,cases=definitions,fit_count=len(cases)*14,limitations=['Exploratory reused development folds; no final selection','Audit daily readers shared with pipeline; true sync unknown','Minimum counts are valid daily observations, not raw samples','Delta_all uses start-of-day eligible history; original delta28 uses report-time cutoff; conservative delta28 is matched comparison','Cold start bins count past labelled reports, not elapsed days','No bootstrap in this stage']),indent=2),encoding='utf-8')
    print(pd.DataFrame(rows).sort_values('ap',ascending=False).head(10).to_string(index=False)); print('Outputs:',out)
if __name__=='__main__': main()
