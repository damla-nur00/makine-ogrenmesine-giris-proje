"""Development-only sleep timing audit. No raw health values in outputs.
Run from repository root; --participants p01 is a partial diagnostic only.
Timestamp ordering is not proof of Fitbit sync or survey submission availability.
"""
from pathlib import Path
import argparse, json, hashlib
from collections import Counter
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DEV={f'p{i:02d}' for i in range(1,17)}-{'p05','p12'}
SEALED={'p05','p12'}
SCORE=['overall_score','composition_score','revitalization_score','duration_score','deep_sleep_in_minutes','resting_heart_rate','restlessness']
SESSION=['minutesAsleep','minutesAwake','efficiency','minutesToFallAsleep','timeInBed']
STAGES=['deep','light','rem','wake']

def ts(v):
    try:
        t=pd.Timestamp(v)
        return None if pd.isna(t) else t
    except (ValueError,TypeError,OverflowError): return None

def utc(t):
    return t.tz_convert('UTC').tz_localize(None) if t is not None and t.tzinfo is not None else None

def wall(t):
    return t.tz_localize(None) if t is not None else None

def number(v):
    try: return float(v)
    except (TypeError,ValueError): return np.nan

def ident(v):
    return '' if pd.isna(v) else str(v).strip().removesuffix('.0')

def relation(a,b):
    if a is None or b is None: return 'unknown'
    return 'before' if a<b else 'equal' if a==b else 'after'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT/'01_veri_hazirlama')
    p.add_argument('--features',type=Path,default=ROOT/'outputs/fatigue_daily.csv')
    p.add_argument('--split',type=Path,default=ROOT/'outputs/split.json')
    p.add_argument('--out',type=Path,default=ROOT/'outputs/data_audit/sleep_timing_v2')
    p.add_argument('--participants',nargs='+',default=sorted(DEV))
    a=p.parse_args(); ids=set(a.participants)
    if not ids or not ids<=DEV: p.error('Only development participants allowed')
    split=json.loads(a.split.read_text(encoding='utf-8-sig'))
    if set(split['development'])!=DEV or set(split['test'])!=SEALED or split['high_fatigue_threshold']!=2: raise ValueError('Unexpected split')
    d=pd.read_csv(a.features,low_memory=False)
    if set(d.participant)!=DEV or len(d)!=1512 or (d.fatigue<=2).sum()!=506 or d.duplicated(['participant','date']).any(): raise ValueError('Unexpected development dataset')
    d['date']=pd.to_datetime(d.date).dt.normalize()
    required=['fitbit/sleep.json','fitbit/sleep_score.csv','pmsys/wellness.csv']
    missing=[f'{pid}/{f}' for pid in sorted(ids) for f in required if not (a.root/pid/f).is_file()]
    if missing: raise FileNotFoundError('Missing inputs: '+', '.join(missing))
    days=[]; pairs=[]; summaries=[]; comparisons=[]; schemas=[]; deltas=[]
    for pid in sorted(ids):
        base=a.root/pid
        sessions=json.loads((base/required[0]).read_text(encoding='utf-8-sig'))
        sc=pd.read_csv(base/required[1],dtype={'sleep_log_entry_id':str})
        w=pd.read_csv(base/required[2]); c=Counter()
        for source,fields in [('sleep',set().union(*(set(s) for s in sessions))),('score',sc.columns),('wellness',w.columns)]:
            for f in sorted(fields): schemas.append(dict(participant=pid,source=source,field=f,availability_name_hint=any(k in f.lower() for k in ('sync','upload','created','modified','submit','received'))))
        byid={}; scoreday={}; sessionday={}; reportday={}
        for _,r in sc.iterrows():
            t=ts(r.timestamp); u=utc(t); k=ident(r.sleep_log_entry_id)
            c['score_records']+=1; c['score_without_explicit_zone']+=int(u is None)
            if k in byid: c['duplicate_score_id']+=1
            if k and u is not None: byid[k]=(t,r)
            if u is not None:
                day=u.normalize()
                if day not in scoreday or u>=utc(scoreday[day][0]): scoreday[day]=(t,r)
        for s in sessions:
            c['sessions']+=1; end=ts(s.get('endTime')); start=ts(s.get('startTime')); e=utc(end)
            c['session_end_naive']+=int(end is not None and e is None); c['session_end_invalid']+=int(end is None)
            k=ident(s.get('logId')); match=byid.get(k); st=match[0] if match else None; su=utc(st)
            delta=(wall(end)-wall(st)).total_seconds() if end is not None and st is not None else None
            c['matched_session_score']+=int(match is not None); c['matched_wall_equal']+=int(delta==0); c['matched_wall_within_1s']+=int(delta is not None and abs(delta)<=1)
            c['matched_aware_end_after_score']+=int(e is not None and su is not None and e>su)
            c['matched_naive_wall_diff']+=int(end is not None and e is None and delta is not None and abs(delta)>1)
            day=ts(s.get('dateOfSleep')); day=wall(day).normalize() if day is not None else None
            if day is not None: sessionday.setdefault(day,[]).append(s)
            pairs.append(dict(participant=pid,session_number=c['sessions'],matched_score=match is not None,end_has_zone=e is not None,start_has_zone=utc(start) is not None,wall_end_minus_score_seconds=delta,utc_end_minus_score_seconds=(e-su).total_seconds() if e is not None and su is not None else None,session_date_matches_score_utc_date=day==su.normalize() if day is not None and su is not None else None))
        for _,r in w.iterrows():
            if not 1<=number(r.fatigue)<=5: continue
            t=ts(r.effective_time_frame); u=utc(t); c['valid_label_reports']+=1
            c['valid_report_without_explicit_zone']+=int(u is None)
            if u is not None: reportday.setdefault(u.normalize(),[]).append(u)
        # Reconstruct daily measurements from ALL raw sleep days, including unlabeled days.
        names = ['score_'+f for f in SCORE]+SESSION+['stage_'+f+'_minutes' for f in STAGES]
        history = {f:{} for f in names}
        for day, (_, row) in scoreday.items():
            for f in SCORE:
                v=number(row.get(f))
                if np.isfinite(v) and v>=0 and (f!='overall_score' or v<=100) and (f!='resting_heart_rate' or v>0):
                    history['score_'+f][day]=v
        for day, records in sessionday.items():
            candidates=[s for s in records if s.get('mainSleep') is True] or records
            chosen=max(candidates,key=lambda s: number(s.get('minutesAsleep')) if np.isfinite(number(s.get('minutesAsleep'))) else -np.inf)
            for f in SESSION+['stage_'+f+'_minutes' for f in STAGES]:
                v=number(chosen.get(f)) if not f.startswith('stage_') else number((chosen.get('levels') or {}).get('summary',{}).get(f.split('_')[1],{}).get('minutes'))
                if np.isfinite(v) and v>=0 and (f!='efficiency' or v<=100): history[f][day]=v
        for _,r in d[d.participant==pid].iterrows():
            day=r.date; reports=reportday.get(day,[]); report=min(reports) if reports else None
            ss=sessionday.get(day,[]); candidates=[s for s in ss if s.get('mainSleep') is True] or ss
            selected=max(candidates,key=lambda s: number(s.get('minutesAsleep'))) if candidates else None
            end=ts(selected.get('endTime')) if selected else None; e=utc(end)
            linked=byid.get(ident(selected.get('logId'))) if selected else None
            linked_t=linked[0] if linked else None; linked_u=utc(linked_t)
            score=scoreday.get(day); score_u=utc(score[0]) if score else None
            used_time=linked_u if linked_u is not None else e
            # Same-day score and session may be different sleep logs.
            same_log=ident(score[1].sleep_log_entry_id)==ident(selected.get('logId')) if score and selected else None
            equal_wall=linked_t is not None and end is not None and abs((wall(end)-wall(linked_t)).total_seconds())<=1
            score_rel=relation(score_u,report); end_rel=relation(e,report); proxy_rel=relation(used_time,report)
            n_score=sum(pd.notna(r.get('morning_sleep_score_'+f)) for f in SCORE)
            n_session=sum(pd.notna(r.get('morning_sleep_'+f)) for f in SESSION+['stage_'+s+'_minutes' for s in STAGES])
            status='no_session_features' if not n_session else 'explicit_end_before_report' if end_rel=='before' and proxy_rel=='before' else 'naive_end_matching_score_wall_proxy' if e is None and equal_wall and proxy_rel=='before' else 'needs_review'
            score_status='no_score_features' if not n_score else 'timestamp_before_report_sync_unknown' if score_rel=='before' else 'needs_review'
            days.append(dict(participant=pid,date=str(day.date()),valid_report_count=len(reports),session_count=len(ss),selected_session=selected is not None,matched_selected_score=linked is not None,score_and_session_same_log=same_log,session_end_zone_known=e is not None,linked_wall_equal_within_1s=equal_wall,score_timestamp_vs_report=score_rel,session_end_vs_report=end_rel,pipeline_session_proxy_vs_report=proxy_rel,score_minutes_before_report=(report-score_u).total_seconds()/60 if report is not None and score_u is not None else None,proxy_minutes_before_report=(report-used_time).total_seconds()/60 if report is not None and used_time is not None else None,morning_score_features_present=n_score,morning_session_features_present=n_session,session_status=status,score_status=score_status))
            for name in SCORE+SESSION+['stage_'+s+'_minutes' for s in STAGES]:
                is_score=name in SCORE; col='morning_sleep_'+('score_' if is_score else '')+name
                t=score_u if is_score else used_time
                if is_score: value=number(score[1].get(name)) if score else np.nan
                elif name.startswith('stage_'):
                    stage=name.split('_')[1]; value=number((selected or {}).get('levels',{}).get('summary',{}).get(stage,{}).get('minutes'))
                else: value=number((selected or {}).get(name))
                expected=np.isfinite(value) and t is not None and report is not None and t<=report
                actual=pd.notna(r.get(col)); match_value=bool(np.isclose(float(r[col]),value,rtol=1e-9,atol=1e-9)) if actual and expected else None
                comparisons.append(dict(participant=pid,feature=col,presence_match=actual==expected,value_match=match_value,actual_present=actual,expected_present=expected))
                # Explicit enumeration of preceding calendar dates, independent of pipeline rolling code.
                key=('score_' if is_score else '')+name
                prior=[history[key][day-pd.Timedelta(days=i)] for i in range(1,29) if day-pd.Timedelta(days=i) in history[key]]
                baseline=float(np.mean(prior)) if prior else np.nan
                hist_col='history_sleep_'+key+'_mean28'
                delta_col=col+'_delta28'
                expected_delta=value-baseline if expected and prior else np.nan
                actual_delta=number(r[delta_col]); actual_baseline=number(r[hist_col])
                deltas.append(dict(participant=pid,date=str(day.date()),feature=delta_col,history_days=len(prior),direct_present=expected,delta_present=np.isfinite(actual_delta),baseline_match=bool(np.isclose(actual_baseline,baseline,equal_nan=True,rtol=1e-9,atol=1e-9)),delta_match=bool(np.isclose(actual_delta,expected_delta,equal_nan=True,rtol=1e-9,atol=1e-9))))
        sub=pd.DataFrame([x for x in days if x['participant']==pid]); c['labeled_days']=len(sub); c['days_without_aware_report']=int((sub.valid_report_count==0).sum()); c['days_with_multiple_reports']=int((sub.valid_report_count>1).sum())
        for col in ['session_status','score_status']:
            for k,v in sub[col].value_counts().items(): c[k]=int(v)
        c['days_score_session_different_log']=int((sub.score_and_session_same_log==False).sum())
        summaries.append(dict(participant=pid,**c)); print(pid, 'days',len(sub),'matched',c['matched_session_score'],'wall_equal',c['matched_wall_equal'],flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('daily_timing_flags',days),('session_score_matches',pairs),('participant_timing_summary',summaries),('availability_fields',schemas)]: pd.DataFrame(rows).to_csv(a.out/(name+'.csv'),index=False,encoding='utf-8-sig')
    comp=pd.DataFrame(comparisons); comp['value_mismatch']=comp.value_match.eq(False); comp['presence_mismatch']=~comp.presence_match
    checks=comp.groupby(['participant','feature']).agg(days=('presence_match','size'),present=('actual_present','sum'),presence_mismatch=('presence_mismatch','sum'),value_mismatch=('value_mismatch','sum')).reset_index(); checks.to_csv(a.out/'pipeline_comparison.csv',index=False,encoding='utf-8-sig')
    delta=pd.DataFrame(deltas)
    delta['baseline_mismatch']=~delta.baseline_match
    delta['delta_mismatch']=~delta.delta_match
    delta.to_csv(a.out/'delta28_daily_checks.csv',index=False,encoding='utf-8-sig')
    delta.groupby(['participant','feature']).agg(days=('date','size'),baseline_mismatches=('baseline_mismatch','sum'),delta_mismatches=('delta_mismatch','sum'),delta_present=('delta_present','sum')).reset_index().to_csv(a.out/'delta28_comparison.csv',index=False,encoding='utf-8-sig')
    delta.loc[delta.delta_present].groupby(['feature','history_days']).size().rename('count').reset_index().to_csv(a.out/'delta28_history_support.csv',index=False,encoding='utf-8-sig')
    dd=pd.DataFrame(days)
    report={'participants':sorted(ids),'partial':ids!=DEV,'labeled_days':len(days),'sealed_test_read':False,'split_sha256':hashlib.sha256(a.split.read_bytes()).hexdigest(),'features_sha256':hashlib.sha256(a.features.read_bytes()).hexdigest(),'session_status':dd.session_status.value_counts().to_dict(),'score_status':dd.score_status.value_counts().to_dict(),'presence_mismatches':int(comp.presence_mismatch.sum()),'value_mismatches':int(comp.value_mismatch.sum()),'limitations':['No sync or actual availability is established by event timestamps.','Naive end and matching score wall-time agreement is evidence of timestamp convention, not proof of timezone.','Historical baselines independently reconstructed from raw daily records; event-time agreement does not establish actual availability.','First effective_time_frame is a proxy for report time, not verified submission time.','No model training or feature changes.']}
    report.update(delta28_checks=len(delta),delta28_baseline_mismatches=int(delta.baseline_mismatch.sum()),delta28_value_or_presence_mismatches=int(delta.delta_mismatch.sum()),delta28_present=int(delta.delta_present.sum()),delta28_present_history_lt7=int((delta.delta_present & (delta.history_days<7)).sum()))
    (a.out/'sleep_timing_summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8'); print(json.dumps(report,indent=2)); print('Outputs:',a.out)
if __name__=='__main__': main()
