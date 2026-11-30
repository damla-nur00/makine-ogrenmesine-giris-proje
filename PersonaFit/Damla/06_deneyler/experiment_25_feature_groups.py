"""V2_02: legacy 25-feature and source-family comparisons on fixed development folds.
No test access, no global feature selection, no model artifact. Run from any directory.
"""
from pathlib import Path
import argparse, hashlib, json, math, time
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score, balanced_accuracy_score, matthews_corrcoef, accuracy_score, precision_score, recall_score, mean_absolute_error, mean_squared_error, r2_score)
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
KEYS=['participant','date','fatigue']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def unique(xs): return list(dict.fromkeys(xs))
def mapping(cols):
    personal=['p_n','p_mean','p_median','p_mean14','p_std','p_high_rate','p_low_rate']
    hist=['history_wellness_fatigue_'+s for s in ['lag1','last7','mean7','mean28']]
    old=personal+hist+['fat_trend','fat_vs_pers']
    new=[c for c in old if c not in ['p_median','p_mean14']]+['history_wellness_readiness_lag1','history_wellness_soreness_lag1']
    g={'core9':[hist[0],hist[2],hist[3],'p_mean','p_std','fat_trend','fat_vs_pers','history_wellness_readiness_lag1','history_wellness_soreness_lag1'],
       'sleep4':['dv_sleep_score_overall_score','dw_sleep_score_overall_score','history_sleep_efficiency_mean7','history_sleep_minutesAsleep_mean7'],
       'heart3':['history_cardio_resting_heart_rate_mean7','dv_cardio_resting_heart_rate','dw_cardio_resting_heart_rate'],
       'training3':['history_srpe_load_sum7','history_srpe_acute_chronic_ratio','dw_srpe_load'],
       'wellness3':['history_wellness_stress_lag1','dw_wellness_mood','history_wellness_sleep_quality_mean7'],
       'activity3':['history_activity_very_active_minutes_sum7','history_movement_steps_total_mean7','dow'],
       'morning2':['morning_sleep_score_overall_score_delta28','morning_sleep_minutesAsleep_delta28']}
    all25=sum([g[k] for k in ['core9','sleep4','heart3','training3','wellness3','activity3']],[])
    assert len(set(all25))==25 and len(old)==len(new)==13
    cases={'original13':old,'new13_previous':new,'core9':g['core9']}
    for k in ['sleep4','heart3','training3','wellness3','activity3']: cases['core9_plus_'+k]=g['core9']+g[k]
    for ks in [['sleep4','heart3'],['sleep4','heart3','training3'],['sleep4','heart3','training3','wellness3']]: cases['core9_plus_'+'_'.join(ks)]=g['core9']+sum([g[k] for k in ks],[])
    cases.update(all25=all25,all25_plus_morning2=all25+g['morning2'],new13_plus_morning2=new+g['morning2'])
    families={k:[] for k in ['A_past_fatigue','B_personal','C_wellness','D_history_sleep','E_morning_sleep','F_sleep_deviation','G_cardio','H_movement','I_activity','J_srpe','K_exercise','L_nutrition','M_injury','N_calendar','O_coverage']}
    for c in cols:
        if any(s in c for s in ['coverage','minutes_observed','record_count','reporting_present']): k='O_coverage'
        elif c.startswith('history_wellness_fatigue_'): k='A_past_fatigue'
        elif c in personal+['p_mean14_calendar','fat_trend','fat_vs_pers']: k='B_personal'
        elif c=='dow': k='N_calendar'
        elif c.startswith('morning_sleep_'): k='E_morning_sleep'
        elif c.startswith(('dv_sleep_','dw_sleep_')): k='F_sleep_deviation'
        else:
            tail=c.split('_',1)[1].split('_',1)[0]; k={'wellness':'C_wellness','sleep':'D_history_sleep','cardio':'G_cardio','movement':'H_movement','activity':'I_activity','srpe':'J_srpe','exercise':'K_exercise','nutrition':'L_nutrition','injury':'M_injury'}[tail]
        families[k].append(c)
    assert sorted(sum(families.values(),[]))==sorted(cols)
    base=families['A_past_fatigue']+families['B_personal']
    cases['personal_history']=base
    for k,v in families.items():
        if v: cases['family_'+k]=v
        if v and k not in ['A_past_fatigue','B_personal']: cases['personal_plus_'+k]=base+v
    sensor=[c for c in cols if c.startswith(tuple(p+s+'_' for p in ['history_','dv_','dw_'] for s in ['sleep','cardio','movement','activity','exercise']))]
    morning=families['E_morning_sleep']
    cases.update(sensor_past=sensor,sensor_plus_morning=sensor+morning,all_past=[c for c in cols if not c.startswith('morning_')],all336=cols,core9_plus_morning_family=g['core9']+morning)
    for k,v in cases.items():
        if len(v)!=len(set(v)) or not set(v)<=set(cols): raise ValueError(f'Invalid case {k}: {set(v)-set(cols)}')
    return g,families,cases

def cm(y,p):
    z=p>=.5; both=len(np.unique(y))==2; top=np.argsort(-p,kind='stable')[:math.ceil(.1*len(y))]
    return dict(average_precision=average_precision_score(y,p) if both else np.nan,roc_auc=roc_auc_score(y,p) if both else np.nan,f1=f1_score(y,z,zero_division=0),balanced_accuracy=balanced_accuracy_score(y,z) if both else np.nan,mcc=matthews_corrcoef(y,z) if both else np.nan,accuracy=accuracy_score(y,z),precision=precision_score(y,z,zero_division=0),recall=recall_score(y,z,zero_division=0) if y.sum() else np.nan,specificity=float((~z[y==0]).mean()) if (y==0).any() else np.nan,recall_at10=y[top].sum()/y.sum() if y.sum() else np.nan,precision_at10=y[top].mean())
def rm(y,p): return dict(mae=mean_absolute_error(y,p),rmse=mean_squared_error(y,p)**.5,r2=r2_score(y,p) if len(y)>1 and np.std(y)>0 else np.nan,high_fatigue_mae=mean_absolute_error(y[y<=2],p[y<=2]) if (y<=2).any() else np.nan)
def main():
    a=argparse.ArgumentParser(description=__doc__)
    for flag,default in [('features',ROOT/'outputs/fatigue_enriched.csv'),('split',ROOT/'outputs/split.json'),('protocol',ROOT/'experiment_protocol_v2.json'),('out-dir',ROOT/'outputs/feature_groups_v2')]: a.add_argument('--'+flag,type=Path,default=default)
    a=a.parse_args(); proto=json.loads(a.protocol.read_text(encoding='utf-8-sig')); split=json.loads(a.split.read_text(encoding='utf-8-sig')); prov=proto['provenance']; snap=proto['data']['development_snapshot']
    if proto['schema_version']!='2.0.0' or sha(a.features)!=prov['enriched_features_sha256'] or sha(a.split)!=prov['split_sha256']: raise ValueError('Protocol/snapshot hash mismatch')
    dev=set(split['development']); test=set(split['test']); ids=pd.read_csv(a.features,usecols=['participant']).participant
    if set(ids)!=dev or dev!=set(proto['data']['development']) or test!={'p05','p12'} or dev&test: raise ValueError('Development-only input required')
    d=pd.read_csv(a.features,parse_dates=['date']).sort_values(['participant','date']).reset_index(drop=True); cols=[c for c in d if c not in KEYS]; y=d.fatigue.to_numpy(float); high=(y<=2).astype(int)
    if (len(d),len(cols),high.sum())!=(snap['rows'],snap['candidate_features'],snap['positive_rows']) or not d.fatigue.between(1,5).all() or d.date.isna().any() or d.duplicated(KEYS[:2]).any() or np.isinf(d[cols].to_numpy(float)).any(): raise ValueError('Invalid snapshot')
    folds=[]; seen=[]
    for f in split['folds']:
        tr=set(f['train']); va=set(f['validation']);
        if len(tr)!=12 or len(va)!=2 or tr&va or tr|va!=dev: raise ValueError('Invalid fold')
        folds.append((f['fold'],np.flatnonzero(d.participant.isin(tr)),np.flatnonzero(d.participant.isin(va)))); seen+=list(va)
    if len(folds)!=7 or sorted(seen)!=sorted(dev): raise ValueError('Incomplete fold coverage')
    g,families,cases=mapping(cols); out=a.out_dir; out.mkdir(parents=True,exist_ok=True)
    config=dict(legacy_groups=g,disjoint_families=families,cases=cases,split_sha256=sha(a.split),features_sha256=sha(a.features),protocol_sha256=sha(a.protocol),seed=42,models={'classification':'LogisticRegression C=.01 balanced','regression':'Ridge alpha=10'},preprocessing='train-only median imputation and scaling; no deletion',limitations=['Exploratory development comparisons, not independent selection estimates','Past report and sensor availability assumed; morning variants exploratory','Sensor-only includes Fitbit exercise records, potentially manually logged','Coverage family includes subjective and sensor coverage; not sensor-only'],sklearn=sklearn.__version__)
    (out/'feature_mapping.json').write_text(json.dumps(config,indent=2),encoding='utf8')
    classification=[]; regression=[]; foldrows=[]; people=[]; preds=[]; start=time.time()
    with threadpool_limits(limits=1):
        for name,cs in {'baseline':[],**cases}.items():
            x=d[cs].to_numpy(float); p=np.full(len(d),np.nan); r=p.copy()
            for fold,tr,va in folds:
                if name=='baseline': p[va]=high[tr].mean(); r[va]=np.median(y[tr])
                else:
                    for target, dest, model in [(high,p,LogisticRegression(C=.01,class_weight='balanced',max_iter=3000,random_state=42)),(y,r,Ridge(alpha=10))]:
                        pipe=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),model); pipe.fit(x[tr],target[tr]); dest[va]=pipe.predict_proba(x[va])[:,1] if dest is p else np.clip(pipe.predict(x[va]),1,5)
                foldrows.append(dict(case=name,fold=fold,n=len(va),positive=int(high[va].sum()),**cm(high[va],p[va]),**rm(y[va],r[va])))
            if not np.isfinite(p).all() or not np.isfinite(r).all(): raise ValueError('Incomplete OOF')
            local=[]
            for pid,idx in d.groupby('participant').indices.items():
                m=cm(high[idx],p[idx]); people.append(dict(case=name,participant=pid,n=len(idx),positive=int(high[idx].sum()),**m,**rm(y[idx],r[idx])))
                if high[idx].sum()>=3 and (1-high[idx]).sum()>=3: local.append(m['roc_auc'])
            common=dict(case=name,n_features=len(cs),morning=any(c.startswith('morning_') for c in cs)); classification.append(dict(**common,**cm(high,p),within_person_auc=np.mean(local) if local else np.nan,n_within_person=len(local))); regression.append(dict(**common,**rm(y,r)))
            preds.append(d[KEYS].assign(case=name,high=high,score=p,prediction=r)); print(name, f'AP={classification[-1]["average_precision"]:.4f} MAE={regression[-1]["mae"]:.4f}',flush=True)
    for name,records in [('classification_metrics',classification),('regression_metrics',regression),('fold_metrics',foldrows),('participant_metrics',people)]: pd.DataFrame(records).to_csv(out/(name+'.csv'),index=False)
    pd.concat(preds,ignore_index=True).to_csv(out/'oof_predictions.csv',index=False)
    pd.DataFrame(foldrows).groupby('case').agg({k:['mean','std'] for k in ['average_precision','roc_auc','f1','balanced_accuracy','mcc','mae','rmse']}).to_csv(out/'fold_summary.csv')
    (out/'report.json').write_text(json.dumps(dict(case_count=len(cases),baseline=1,rows=len(d),positive=int(high.sum()),folds=7,test_evaluated=False,seconds=time.time()-start,**config),indent=2),encoding='utf8')
    print('RESULT_DIR',out)
if __name__=='__main__': main()
