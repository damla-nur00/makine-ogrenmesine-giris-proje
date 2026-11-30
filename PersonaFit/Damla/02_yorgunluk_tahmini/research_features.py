"""V2_01: development-only descriptive feature audit; no model or feature selection."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEYS = ['participant', 'date', 'fatigue']
MIN_PAIRS = 10
PERSONAL = {'p_n','p_mean','p_median','p_mean14','p_std','p_high_rate','p_low_rate','p_mean14_calendar','fat_trend','fat_vs_pers'}
SENSOR_FAMILIES = {'movement','activity','cardio','sleep','exercise'}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def family(c):
    if c in PERSONAL: return 'personal_fatigue'
    if c == 'dow': return 'calendar'
    for prefix in ('history_', 'morning_', 'dv_', 'dw_'):
        if c.startswith(prefix):
            tail = c[len(prefix):]
            if tail.startswith('wellness_fatigue'): return 'past_fatigue'
            return tail.split('_')[0]
    raise ValueError(f'Unexpected column: {c}')

def corr(x,y):
    valid = x.notna() & y.notna()
    a,b = x[valid],y[valid]
    n = len(a)
    if n < MIN_PAIRS or a.nunique() < 2 or b.nunique() < 2:
        return n, np.nan, np.nan
    return n, float(a.corr(b)), float(a.rank().corr(b.rank()))

def stats(x):
    n = int(x.notna().sum()); k = int(x.nunique())
    return {'rows':len(x),'observed':n,'missing':len(x)-n,'missing_fraction':float(x.isna().mean()),'unique_observed':k,'all_missing':n==0,'constant_observed':n>0 and k==1}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features',type=Path,default=ROOT/'outputs/fatigue_enriched.csv')
    p.add_argument('--split',type=Path,default=ROOT/'outputs/split.json')
    p.add_argument('--protocol',type=Path,default=ROOT/'experiment_protocol_v2.json')
    p.add_argument('--out-dir',type=Path,default=ROOT/'outputs/feature_research_v2')
    a=p.parse_args(); proto=json.loads(a.protocol.read_text(encoding='utf-8-sig')); split=json.loads(a.split.read_text(encoding='utf-8-sig'))
    if proto['schema_version']!='2.0.0': raise ValueError('Expected protocol v2')
    for path,key in [(a.features,'enriched_features_sha256'),(a.split,'split_sha256')]:
        if sha(path)!=proto['provenance'][key]: raise ValueError(f'SHA256 mismatch: {path}. Verify snapshot; do not silently change protocol.')
    dev=set(split['development']); sealed=set(split['test']); data=proto['data']; snap=data['development_snapshot']
    if dev!=set(data['development']) or sealed!=set(data['sealed_test']) or sealed & dev: raise ValueError('Split mismatch')
    # Check participant identities before loading feature values.
    ids=pd.read_csv(a.features,usecols=['participant'])['participant']
    if set(ids)!=dev or ids.isna().any(): raise ValueError('Only development participants allowed')
    d=pd.read_csv(a.features,parse_dates=['date']).sort_values(['participant','date']).reset_index(drop=True)
    if d.date.isna().any() or d.duplicated(['participant','date']).any(): raise ValueError('Invalid/duplicate dates')
    if not d.fatigue.between(1,5).all(): raise ValueError('Invalid fatigue labels')
    cols=[c for c in d if c not in KEYS]; X=d[cols].apply(pd.to_numeric,errors='raise')
    if np.isinf(X.to_numpy()).any(): raise ValueError('Infinite features')
    y=d.fatigue; high=(y<=2).astype(int)
    if (len(d),len(cols),int(high.sum()))!=(snap['rows'],snap['candidate_features'],snap['positive_rows']) or data['high_fatigue_threshold']!=2: raise ValueError('Snapshot mismatch')
    out=a.out_dir; out.mkdir(parents=True,exist_ok=True)
    def save(name,rows):
        frame=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
        frame.to_csv(out/name,index=False,encoding='utf-8-sig'); return frame
    missing=[]; per_missing=[]; correlations=[]; per_corr=[]; availability=[]
    for c in cols:
        f=family(c); x=X[c]; s=stats(x)
        missing.append({'feature':c,'family':f,**s,'flag_missing_gt50':s['missing_fraction']>.5,'flag_missing_gt80':s['missing_fraction']>.8})
        n,r,q=corr(x,y); _,rb,qb=corr(x,high)
        correlations.append({'feature':c,'family':f,'n_pairs':n,'pearson_fatigue':r,'spearman_fatigue':q,'pearson_high_fatigue':rb,'spearman_high_fatigue':qb})
        for pid, idx in d.groupby('participant').groups.items():
            xx=x.loc[idx]; per_missing.append({'participant':pid,'feature':c,'family':f,**stats(xx)})
            n,r,q=corr(xx,y.loc[idx]); _,rb,qb=corr(xx,high.loc[idx])
            per_corr.append({'participant':pid,'feature':c,'family':f,'n_pairs':n,'pearson_fatigue':r,'spearman_fatigue':q,'pearson_high_fatigue':rb,'spearman_high_fatigue':qb})
        if c.startswith('morning_'): flag='same_day_timestamp_and_sync_unverified'
        elif f in {'personal_fatigue','past_fatigue','wellness','srpe','injury','nutrition'}: flag='prior_report_availability_unverified'
        elif f=='calendar': flag='calendar_known'
        else: flag='past_sensor_window_raw_timing_not_reaudited'
        availability.append({'feature':c,'family':f,'availability_flag':flag,'sensor_source_candidate':f in SENSOR_FAMILIES,'coverage_indicator':any(k in c for k in ('coverage','minutes_observed','samples','confidence','report_present','reported_sessions'))})
    m=save('missingness.csv',missing); save('participant_missingness.csv',per_missing)
    co=save('correlations.csv',pd.DataFrame(correlations).assign(abs_spearman_fatigue=lambda z:z.spearman_fatigue.abs()).sort_values('abs_spearman_fatigue',ascending=False))
    pc=save('participant_correlations.csv',per_corr); save('feature_availability.csv',availability)
    metrics=['pearson_fatigue','spearman_fatigue','pearson_high_fatigue','spearman_high_fatigue']
    agg=pc.groupby(['feature','family'])[metrics].agg(['count','mean','median','std']); agg.columns=['_'.join(c) for c in agg.columns]; save('within_person_summary.csv',agg.reset_index())
    dup=[]
    # Exact equality includes identical missingness masks; not just equal observed values.
    buckets={}
    for c in cols:
        x=X[c].astype('float64'); x=x.mask(x==0,0.)
        key=hashlib.sha256(x.fillna(0).to_numpy().tobytes()+x.isna().to_numpy().tobytes()).hexdigest()
        for first in buckets.get(key,[]):
            if x.equals(X[first].astype('float64')): dup.append({'feature_a':first,'feature_b':c})
        buckets.setdefault(key,[]).append(c)
    save('duplicate_features.csv',pd.DataFrame(dup,columns=['feature_a','feature_b']))
    # Pairwise redundancy: Pearson, common observed pairs only; no imputation.
    cm=X.corr(min_periods=30); observed=X.notna().to_numpy(dtype=np.int32); counts=observed.T@observed
    redundancy=[]
    for i,j in zip(*np.triu_indices(len(cols),1)):
        r=cm.iat[i,j]
        if np.isfinite(r) and abs(r)>=.95: redundancy.append({'feature_a':cols[i],'feature_b':cols[j],'n_pairs':int(counts[i,j]),'pearson':r})
    save('high_feature_correlations.csv',pd.DataFrame(redundancy,columns=['feature_a','feature_b','n_pairs','pearson']))
    # Proxy investigation: Fitbit candidates versus prior-day subjective wellness, same window where possible.
    proxies=[]
    for c in cols:
        if family(c) not in SENSOR_FAMILIES: continue
        for target in ['fatigue','readiness','soreness','stress','mood','sleep_quality','sleep_duration_h']:
            for window in ['lag1','mean7','mean28']:
                if not c.endswith('_'+window): continue
                t=f'history_wellness_{target}_{window}'
                if t not in X: continue
                n,r,q=corr(X[c],X[t]); within=[corr(X.loc[idx,c],X.loc[idx,t])[2] for idx in d.groupby('participant').groups.values()]; within=[v for v in within if np.isfinite(v)]
                proxies.append({'sensor_feature':c,'subjective_proxy_target':t,'window':window,'n_pairs':n,'pearson':r,'spearman':q,'within_person_spearman_mean':float(np.mean(within)) if within else np.nan,'eligible_participants':len(within)})
    save('sensor_proxy_correlations.csv',proxies)
    groups=m.groupby('family').agg(features=('feature','size'),mean_missing_fraction=('missing_fraction','mean'),constant_features=('constant_observed','sum')).reset_index(); save('feature_family_summary.csv',groups)
    # Verify past personal label calculations independently, not raw timestamp availability.
    checks=[]
    for pid,g in d.groupby('participant'):
        s=g.fatigue; prev=s.shift(); expected={'p_n':pd.Series(np.arange(len(g)),index=g.index),'p_mean':prev.expanding().mean(),'p_median':prev.expanding().median(),'p_high_rate':(s<=2).astype(float).shift().expanding().mean(),'p_low_rate':(s>=4).astype(float).shift().expanding().mean()}
        for c,v in expected.items(): checks.append({'participant':pid,'feature':c,'passed':bool(np.allclose(g[c],v,equal_nan=True))})
    save('personal_history_checks.csv',checks)
    if not all(c['passed'] for c in checks): raise ValueError('Personal history checks failed')
    report={'experiment':'V2_01_feature_audit','participants':sorted(dev),'sealed_test_included':[],'rows':len(d),'positive_rows':int(high.sum()),'candidate_features':len(cols),'mean_missing_fraction':float(m.missing_fraction.mean()),'missing_gt50':int(m.flag_missing_gt50.sum()),'missing_gt80':int(m.flag_missing_gt80.sum()),'all_missing':int(m.all_missing.sum()),'constant_observed':int(m.constant_observed.sum()),'exact_duplicate_pairs':len(dup),'high_correlation_pairs':len(redundancy),'proxy_pairs':len(proxies),'personal_history_checks_passed':len(checks),'min_correlation_pairs':MIN_PAIRS,'feature_pair_min_pairs':30,'feature_pair_abs_pearson_threshold':.95,'input_sha256':sha(a.features),'split_sha256':sha(a.split),'protocol_sha256':sha(a.protocol),'models_trained':False,'features_removed':False,'limitations':['Descriptive development-only exploration, not independent feature selection.','Raw fatigue higher means fresher; positive binary correlation means higher fatigue risk.','Within-person correlations equally averaged over eligible participants; undefined left blank.','Proxy correlation is association, not predictive validation or causality.','Sensor source flag does not verify timestamp availability; raw timestamps not reaudited.','Missingness may be informative; no missing values filled.','No significance tests; repeated observations and multiple comparisons.']}
    (out/'feature_research_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(f"Katılımcı: {len(dev)} | Gün: {len(d)} | Yüksek yorgunluk: {int(high.sum())} | Özellik: {len(cols)}")
    print(f"Eksik >%50: {report['missing_gt50']} | Sabit: {report['constant_observed']} | Tam eş çift: {len(dup)} | Proxy çift: {len(proxies)}")
    print(f'Kapalı test okunmadı. Model eğitilmedi. Çıktılar: {out}')

if __name__=='__main__': main()
