"""PMData: history window availability audit, development participants only."""
from pathlib import Path
import argparse, json, hashlib
import numpy as np
import pandas as pd
import pmdata_pipeline as p

HERE = Path(__file__).resolve().parent
DEV = {f'p{i:02d}' for i in range(1,17)} - {'p05','p12'}
WINDOWS = (1,3,7,14,28,"all")
MINIMUMS = (1,3,7,14,28,60,90)
EMPTY = pd.Series(dtype=float, index=pd.DatetimeIndex([]))

def valid(s):
    return s.dropna().sort_index()

def prior(s, day, w):
    if w == "all":
        return s.loc[s.index < day]
    return s.loc[(s.index >= day-pd.Timedelta(days=w)) & (s.index < day)]

def reason(raw, eligible, day, w, exists):
    if not exists: return 'series_not_produced'
    if raw.empty: return 'no_valid_daily_measurement'
    if len(prior(eligible,day,w)): return 'available'
    if len(prior(raw,day,w)): return 'timing_filtered'
    if not (raw.index < day).any(): return 'no_prior_valid_measurement'
    return 'no_valid_measurement_in_window'

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root',type=Path,default=HERE)
    ap.add_argument('--reference',type=Path,default=HERE.parent/'outputs/sleep_timing_corrected/fatigue_daily.csv')
    ap.add_argument('--out',type=Path,default=HERE.parent/'outputs/data_audit/time_windows')
    ap.add_argument('--sleep-delay-minutes',type=int,default=0)
    args=ap.parse_args()
    if args.sleep_delay_minutes<0: raise ValueError('Negative delay')
    ref=pd.read_csv(args.reference,parse_dates=['date']).set_index(['participant','date']).sort_index()
    if set(ref.index.get_level_values(0))!=DEV or not ref.index.is_unique or len(ref)!=1512 or (ref.fatigue<=2).sum()!=506: raise ValueError('Development reference mismatch')
    specs={}
    for col in ref:
        if not col.startswith('history_'): continue
        for suffix,w,op in [('lag1',1,'lag'),('last7',7,'last'),('mean7',7,'mean'),('mean28',28,'mean'),('sum7',7,'sum'),('sum28',28,'sum')]:
            if col.endswith('_'+suffix): specs[col]=(col[len('history_'):-len(suffix)-1],w,op); break
    bases=sorted({b for b,w,o in specs.values()}); rows=[]; checks=[]; special=[]
    for pid in sorted(DEV):
        print('Denetleniyor:',pid,flush=True)
        folder=args.data_root/pid; audit={'files':{}}
        daily,wellness,_,reports=p._read_wellness(folder/'pmsys/wellness.csv')
        series,morning,times=p._read_participant_series(folder,audit,True)
        series.update(wellness)
        injury=folder/'pmsys/injury.csv'
        if injury.exists(): series.update(p._read_injury_history(injury,audit))
        reporting_path=folder/'googledocs/reporting.csv'
        reporting=p._read_reporting(reporting_path,audit) if reporting_path.exists() else None
        raw={k:valid(v) for k,v in series.items()}
        if reporting is not None:
            latest=reporting.drop_duplicates('day',keep='last').set_index('day').sort_index()
            raw.update({k:valid(latest[k]) for k in latest if k.startswith('nutrition_')})
        delay=pd.Timedelta(minutes=args.sleep_delay_minutes)
        times={k:{d:t+delay for d,t in v.items()} for k,v in times.items()}
        target=daily.fatigue.dropna(); expected=ref.loc[pid].fatigue
        if not target.index.equals(expected.index) or not np.allclose(target,expected): raise ValueError(f'{pid}: labels differ')
        for day in target.index:
            eligible=dict(raw)
            for k,ts in times.items():
                s=raw[k]; eligible[k]=s.loc[[d for d in s.index if d not in ts or ts[d]<day]]
            if reporting is not None:
                eligible.update({k:valid(v) for k,v in p._reporting_as_of(reporting,day).items()})
            cache={}
            for b in bases:
                r=raw.get(b,EMPTY); e=eligible.get(b,EMPTY)
                for w in WINDOWS:
                    a=prior(r,day,w); v=prior(e,day,w); cache[b,w]=v
                    rows.append((pid,day,b,w,len(a),len(v),reason(r,e,day,w,b in raw),int(len(v)>0),float(v.mean()) if len(v) else np.nan, float(v.sum()) if len(v) else np.nan, float(v.iloc[-1]) if len(v) else np.nan))
            for col,(b,w,op) in specs.items():
                v=cache[b,w]; value=np.nan
                if len(v): value=float(v.iloc[-1] if op in ('last','lag') else v.mean() if op=='mean' else v.sum())
                actual=ref.at[(pid,day),col]
                checks.append((pid,col,int(pd.notna(actual)),int(pd.notna(value)),int(not np.isclose(actual,value,rtol=1e-9,atol=1e-8,equal_nan=True))))
            for col in [c for c in ref if c.startswith('morning_') and c.endswith('_delta28')]:
                b=col[len('morning_'):-len('_delta28')]; s=valid(morning.get(b,EMPTY)); ts=times.get(b,{}); t=reports.get(day)
                direct=ref.at[(pid,day),'morning_'+b]; v=prior(s,day,28)
                v=v.loc[[d for d in v.index if d not in ts or (t is not None and ts[d]<=t)]]
                val=float(direct-v.mean()) if pd.notna(direct) and len(v) else np.nan
                actual=ref.at[(pid,day),col]
                special.append((pid,day,col,len(v),'current_missing' if pd.isna(direct) else 'no_eligible_history' if not len(v) else 'available',int(not np.isclose(actual,val,rtol=1e-9,atol=1e-8,equal_nan=True))))
            col='history_srpe_acute_chronic_ratio'; a=cache.get(('srpe_load',3),EMPTY); c=cache.get(('srpe_load',28),EMPTY)
            val=float(a.sum()/(c.sum()/4)) if len(a) and len(c) and c.sum()>0 else np.nan
            special.append((pid,day,col,len(c),'no_acute_history' if not len(a) else 'no_chronic_history' if not len(c) else 'nonpositive_denominator' if c.sum()<=0 else 'available',int(not np.isclose(ref.at[(pid,day),col],val,rtol=1e-9,atol=1e-8,equal_nan=True))))
    detail=pd.DataFrame(rows,columns=['participant','date','base','window','raw_valid_days','eligible_days','reason','available','mean','sum','last'])
    compare=pd.DataFrame(checks,columns=['participant','feature','reference_present','recomputed_present','mismatch']).groupby(['participant','feature'],as_index=False).sum()
    sp=pd.DataFrame(special,columns=['participant','date','feature','eligible_history_days','reason','mismatch'])
    summary=detail.groupby(['base','window'],as_index=False).agg(days=('available','size'),available_days=('available','sum'),mean_observations=('eligible_days','mean'))
    summary['missing_fraction']=1-summary.available_days/summary.days
    reasons=detail.groupby(['base','window','reason']).size().rename('cells').reset_index()
    support=[]
    for (b,w),g in detail.groupby(['base','window']):
        for m in MINIMUMS:
            if w == "all" or m<=w: support.append((b,w,m,len(g),int((g.eligible_days>=m).sum())))
    support=pd.DataFrame(support,columns=['base','window','minimum_observations','days','available_days']); support['missing_fraction']=1-support.available_days/support.days
    args.out.mkdir(parents=True,exist_ok=True)
    for name,frame in [('window_daily_support',detail),('window_summary',summary),('window_missing_reasons',reasons),('minimum_support',support),('pipeline_comparison',compare),('special_features',sp)]: frame.to_csv(args.out/f'{name}.csv',index=False)
    report={'participants':len(DEV),'days':len(ref),'base_series':len(bases),'windows':WINDOWS,'all_window_policy':'All eligible observations strictly before target day; no future or current day; same participant only','delay_minutes':args.sleep_delay_minutes,'reference_sha256':hashlib.sha256(args.reference.read_bytes()).hexdigest(),'history_mismatches':int(compare.mismatch.sum()),'special_mismatches':int(sp.mismatch.sum()),'test_read':False,'limitations':['Uses current pipeline daily readers, not independent raw parsing','Raw means valid daily values after cleaning; absent series does not prove absent file','Reporting raw comparison uses latest valid submitted record per date; older eligible versions may differ','Actual sync and submission times unverified','All-history means, sums and last values are exploratory audit outputs, not model features yet','Does not change features or train models']}
    (args.out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2)); print('Outputs:',args.out)
    if report['history_mismatches'] or report['special_mismatches']: raise SystemExit('Reference mismatches: inspect comparison files')
if __name__=='__main__': main()
