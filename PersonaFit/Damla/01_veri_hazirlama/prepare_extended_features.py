"""Build a versioned development feature pool and preserve all recorded experiment cases."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
KEYS=['participant','date']; DEV={f'p{i:02d}' for i in range(1,17)}-{'p05','p12'}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def require(ok,msg):
    if not ok: raise ValueError(msg)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name,default in [('outputs',ROOT/'outputs'),('module-dir',ROOT/'02_yorgunluk_tahmini'),('out-dir',ROOT/'outputs/extended_features_v3')]: p.add_argument('--'+name,type=Path,default=default)
    a=p.parse_args(); o=a.outputs; out=a.out_dir
    sys.path.insert(0,str(a.module_dir)); from fatigue_models import add_personal_features, model_feature_columns
    split=o/'split.json'; require(sha(split)=='d095f235f8797d8f14e9ff4bf77422fbb6aaf682e08523e4480d77b75ff98e10','Frozen split changed')
    s=read(split); require(set(s['development'])==DEV and set(s['test'])=={'p05','p12'},'Invalid split')
    auditdir=o/'data_audit/time_windows'; audit=read(auditdir/'summary.json'); support=auditdir/'window_daily_support.csv'
    wc=read(o/'time_window_experiment/config.json'); sc=read(o/'sleep_delay_experiment/config.json'); gc=read(o/'feature_groups_v2/feature_mapping.json')
    require(all(c['split_sha256']==sha(split) for c in [wc,sc,gc]),'Experiment split mismatch')
    require(sha(support)==wc['support_sha256'] and not audit['history_mismatches'] and not audit['special_mismatches'] and not audit['test_read'] and audit['delay_minutes']==0,'Window audit mismatch')
    frames={}; provenance={}
    for delay in [0,15,30,60]:
        folder=o/('sleep_timing_corrected' if delay==0 else f'sleep_delay_{delay}'); path=folder/'fatigue_daily.csv'; ap=folder/'data_audit.json'
        require(sha(path)==sc['provenance'][str(delay)]['csv_sha256'] and sha(ap)==sc['provenance'][str(delay)]['audit_sha256'],'Sleep input hash mismatch')
        au=read(ap); require(au['sleep_delay_minutes']==delay and not au['test_participants_included'],'Wrong delay/test access')
        d=pd.read_csv(path); require(len(d)==1512 and set(d.participant)==DEV and not d.duplicated(KEYS).any() and d.fatigue.between(1,5).all() and (d.fatigue<=2).sum()==506,'Invalid input')
        d=add_personal_features(d); d['date']=pd.to_datetime(d.date).dt.strftime('%Y-%m-%d'); d=d.set_index(KEYS).sort_index(); require(len(model_feature_columns(d))==336,'Unexpected legacy feature count')
        if frames: require(d.fatigue.equals(frames[0].fatigue) and set(d.columns)==set(frames[0].columns),'Scenario alignment mismatch')
        frames[delay]=d; provenance[str(delay)]={'csv_sha256':sha(path),'audit_sha256':sha(ap)}
    require(provenance['0']['csv_sha256']==audit['reference_sha256']==wc['reference_sha256'],'Reference mismatch')
    d=frames[0]; t=pd.read_csv(support,dtype={'window':str}); require(len(t)==1512*77*6 and not t.duplicated(KEYS+['base','window']).any() and set(t.participant)==DEV,'Invalid support rows')
    bases=sorted(t.base.unique()); windows=['1','3','7','14','28','all']; require(len(bases)==77 and set(t.window)==set(windows),'Invalid support schema')
    mat={}
    for w,g in t.groupby('window'):
        for op in ['mean','sum','last','eligible_days']:
            x=g.pivot(index=KEYS,columns='base',values=op).sort_index().reindex(columns=bases); require(x.index.equals(d.index),'Support alignment'); mat[w,op]=x
        n=mat[w,'eligible_days']; require(n.notna().all().all() and (n>=0).all().all() and (n%1==0).all().all() and mat[w,'mean'].notna().equals(n.gt(0)),'Invalid counts')
        if w!='all': require((n<=int(w)).all().all(),'Count exceeds window')
    checked=0
    for b in bases:
        for suffix,w,op in [('lag1','1','last'),('last7','7','last'),('mean7','7','mean'),('mean28','28','mean'),('sum7','7','sum'),('sum28','28','sum')]:
            c=f'history_{b}_{suffix}'
            if c in d:
                require(np.allclose(d[c],mat[w,op][b],rtol=1e-9,atol=1e-8,equal_nan=True),f'Existing feature mismatch: {c}'); checked+=1
    require(checked==266,'Unexpected comparison count')
    extra=[]
    for w in windows:
        for m in [1,3,7,14,28,60,90]:
            if w!='all' and m>int(w): continue
            extra.append(mat[w,'mean'].where(mat[w,'eligible_days']>=m).add_suffix(f'__mean{w}_min{m}'))
        extra.append(mat[w,'eligible_days'].add_suffix(f'__count_{w}'))
    additive=[b for b in bases if f'history_{b}_sum7' in d]
    for w in ['7','28','all']: extra.append(mat[w,'sum'][additive].add_suffix(f'__sum{w}_min1'))
    extra.append(mat['all','last'].add_suffix('__lastall_min1'))
    for w,prefix in [('1','dv'),('7','dw')]: extra.append((mat[w,'mean']-mat['all','mean']).add_suffix(f'__{prefix}_all'))
    sleep=[b for b in bases if f'morning_{b}' in d]; require(len(sleep)==16,'Sleep schema')
    direct=d[[f'morning_{b}' for b in sleep]].copy(); direct.columns=sleep
    for w,suffix in [('all','__delta_all'),('28','__delta28_conservative')]: extra.append((direct-mat[w,'mean'][sleep]).add_suffix(suffix))
    extended=pd.concat([d,*extra],axis=1); require(extended.columns.is_unique and not np.isinf(extended.to_numpy(dtype=float)).any(),'Invalid feature matrix')
    registry=[]
    def register(id,source,dataset,cols):
        cols=list(cols); frame=extended if dataset=='extended_0' else frames[int(dataset.split('_')[-1])]
        require(len(cols)==len(set(cols)) and set(cols)<=set(frame.columns)-{'fatigue'},f'Invalid case {id}')
        registry.append(dict(case_id=id,source=source,dataset=dataset,features=cols,n_features=len(cols)))
    for name,cols in gc['cases'].items(): register('legacy/'+name,'feature_groups_v2','legacy_0',cols)
    for delay in frames:
        for group,cols in sc['groups'].items():
            for variant,v in sc['variants'].items(): register(f'sleep/{delay}/{group}/{variant}','sleep_delay_experiment',f'legacy_{delay}',cols+v)
    for name,c in wc['cases'].items(): register('window/'+name,'time_window_experiment','extended_0',c['features'])
    require(len(registry)==195,'Unexpected case count')
    # Preserve exact legacy coverage group for reproducibility; add corrected candidate separately.
    legacy_cols=model_feature_columns(d); coverage=[c for c in legacy_cols if c.startswith('history_') and any(k in c for k in ['coverage','minutes_observed','record_count','reporting_present','heart_rate_samples','heart_rate_confidence_mean','nutrition_report_present','srpe_reported_sessions'])]
    register('new/coverage_corrected','new_candidate','legacy_0',coverage)
    out.mkdir(parents=True,exist_ok=True)
    for delay,frame in frames.items(): frame.reset_index().to_csv(out/f'legacy_{delay}.csv',index=False)
    extended.reset_index().to_csv(out/'fatigue_extended.csv',index=False)
    profile=[]
    for c in extended.columns.drop('fatigue'):
        x=extended[c]; profile.append(dict(feature=c,origin='legacy' if c in d else 'extended',missing_fraction=x.isna().mean(),valid=int(x.notna().sum()),unique=int(x.nunique()),constant=x.nunique()<=1))
    pd.DataFrame(profile).to_csv(out/'feature_inventory.csv',index=False)
    (out/'case_registry.json').write_text(json.dumps({'cases':registry,'rules':{'all_registered_cases_per_compatible_model':True,'selection':'inner grouped CV; outer grouped CV for evaluation','test_ids':['p05','p12'],'no_elimination_based_only_on_linear_models':True},'limitations':['Legacy cases reconstructed on corrected input; not identical to original pre-correction experiment','Window extensions available only at delay 0; no untested Cartesian combinations implied','Actual sync and report submission time unverified','Coverage group correction is a new candidate, old case preserved','No models trained; no feature selection']},indent=2),encoding='utf-8')
    summary=dict(participants=14,days=1512,high_days=506,legacy_features=336,extended_features=len(extended.columns)-1,new_features=len(extended.columns)-337,registered_previous_cases=195,new_cases=1,coverage_corrected_features=len(coverage),checked_existing_columns=checked,split_sha256=sha(split),support_sha256=sha(support),provenance=provenance,output_sha256={f.name:sha(f) for f in out.iterdir() if f.is_file() and f.name!='summary.json'},sealed_test_read=False,models_trained=0)
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(json.dumps(summary,indent=2)); print('Outputs:',out)
if __name__=='__main__': main()
