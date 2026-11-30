"""One-time frozen PersonaFit evaluation. No fitting, tuning or threshold changes."""
import argparse, hashlib, json, sys
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
import joblib
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss, confusion_matrix, mean_absolute_error, mean_squared_error

TEST={'p05','p12'}
SCENARIOS={'history':0,'delay_0':0,'delay_15':15,'delay_30':30,'delay_60':60}

def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def save(p,obj): p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
def classification(g):
    y=g.high.to_numpy(int); q=g.value.to_numpy(float); raw=g.raw.to_numpy(float)
    tn,fp,fn,tp=confusion_matrix(y,g.alert,labels=[0,1]).ravel()
    div=lambda a,b: float(a/b) if b else np.nan
    both=len(np.unique(y))==2
    return dict(n=len(y),high_days=int(y.sum()),ap=float(average_precision_score(y,raw)) if both else np.nan,calibrated_ap=float(average_precision_score(y,q)) if both else np.nan,auc=float(roc_auc_score(y,raw)) if both else np.nan,calibrated_auc=float(roc_auc_score(y,q)) if both else np.nan,brier=float(brier_score_loss(y,q)),log_loss=float(log_loss(y,q,labels=[0,1])),recall=div(tp,tp+fn),specificity=div(tn,tn+fp),precision=div(tp,tp+fp),f1=div(2*tp,2*tp+fp+fn),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))
def regression(g):
    y=g.fatigue.to_numpy(float); p=g.value.to_numpy(float); hi=y<=2
    return dict(n=len(y),high_days=int(hi.sum()),mae=float(mean_absolute_error(y,p)),rmse=float(np.sqrt(mean_squared_error(y,p))),high_mae=float(np.abs(p[hi]-y[hi]).mean()) if hi.any() else np.nan,high_overestimate=float(np.maximum(p[hi]-y[hi],0).mean()) if hi.any() else np.nan)
def main():
    root=Path(__file__).resolve().parents[1]; p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models-dir',type=Path,default=root/'outputs/final_models'); p.add_argument('--data-root',type=Path,default=root/'01_veri_hazirlama'); p.add_argument('--split',type=Path,default=root/'outputs/split.json'); p.add_argument('--out-dir',type=Path,default=root/'outputs/sealed_test'); p.add_argument('--run-sealed-test',action='store_true'); a=p.parse_args()
    require(a.run_sealed_test,'Explicit --run-sealed-test required')
    m=read(a.models_dir/'manifest.json'); selections=read(a.models_dir/'final_selections.json'); ref=read(a.models_dir/'personal_reference.json')
    require(m['test_read'] is False and not TEST.intersection(m['development_participants']),'Invalid training manifest')
    require(sha(a.split)==m['split'] and set(read(a.split)['test'])==TEST,'Split mismatch')
    require(all(sha(a.models_dir/f)==v for f,v in m['artifacts'].items()),'Frozen artifact hash mismatch')
    require(set(s['scenario'] for s in selections)==set(SCENARIOS) and len(selections)==5,'Invalid scenario list')
    for k,v in m['versions'].items(): require(version(k)==v,f'Version mismatch: {k}, expected {v}, got {version(k)}')
    sys.path.insert(0,str(root/'01_veri_hazirlama')); sys.path.insert(0,str(root/'02_yorgunluk_tahmini'))
    from pmdata_pipeline import build_daily_dataset
    from fatigue_models import add_personal_features
    from train_final_models import raw, calibrated
    require(sha(Path(__file__).with_name('train_final_models.py'))==m['script'],'Training script changed')
    # Load only locally generated, hash-verified trusted joblib files.
    bundles={}
    for s in selections:
        b=joblib.load(a.models_dir/s['artifact'])
        require(b['features']==s['features'] and b['threshold']==s['threshold'] and b['scenario']==s['scenario'] and b['case']==s['case'] and b['model']==s['model'] and b['params']==s['params'] and b['weight']==s['weight'],'Bundle metadata mismatch')
        require(np.allclose(b['calibrator'].coef_,s['calibration_coef']) and np.allclose(b['calibrator'].intercept_,s['calibration_intercept']),'Calibration mismatch')
        bundles[s['scenario']]=b
    require(all((a.data_root/x/'pmsys/wellness.csv').is_file() for x in TEST),'Missing sealed participant data')
    out=a.out_dir; require(not out.exists() or not any(out.iterdir()),'Output exists: do not repeat sealed evaluation')
    out.mkdir(parents=True,exist_ok=True)
    save(out/'test_started.json',dict(manifest_sha256=sha(a.models_dir/'manifest.json'),split_sha256=sha(a.split),test_participants=sorted(TEST),status='started'))
    frames={}; audits={}; keys=['participant','date','fatigue']
    for delay in sorted(set(SCENARIOS.values())):
        d,au=build_daily_dataset(a.data_root,include_reporting=True,participants=TEST,sleep_delay_minutes=delay)
        require(set(d.participant)==TEST and not d.duplicated(keys[:2]).any() and d.fatigue.between(1,5).all(),'Invalid sealed features')
        d=add_personal_features(d); d['date']=pd.to_datetime(d.date).dt.strftime('%Y-%m-%d'); d=d.sort_values(keys[:2]).reset_index(drop=True)
        require(not frames or d[keys].equals(frames[0][keys]),'Scenario alignment mismatch')
        frames[delay]=d; audits[str(delay)]=au
    predictions=[]; base=frames[0]
    def record(name,task,d,s,q,threshold=None):
        g=d[keys].copy(); g['scenario']=name; g['task']=task; g['high']=(g.fatigue<=2).astype(int); g['raw']=s; g['value']=q; g['threshold']=threshold; g['alert']=q>=threshold if task=='classification' else q<=2.5; predictions.append(g)
    for sc,b in bundles.items():
        d=frames[SCENARIOS[sc]]; require(set(b['features'])<=set(d.columns)-set(keys),'Missing or forbidden input feature')
        s=raw(b,d); q=calibrated(b['calibrator'],s); require(np.isfinite(q).all(),'Invalid probabilities'); record(sc,'classification',d,s,q,b['threshold'])
    s=base[ref['risk_feature']].fillna(ref['risk_fallback']).to_numpy(float); q=expit(ref['risk_calibration_coef']*s+ref['risk_calibration_intercept']); record('personal_high_rate','classification',base,s,q,ref['risk_threshold'])
    s=base[ref['score_feature']].fillna(ref['score_fallback']).to_numpy(float); record('personal_median','regression',base,s,s)
    pred=pd.concat(predictions,ignore_index=True); require(not pred.duplicated(['scenario','participant','date']).any(),'Duplicate predictions')
    rows=[]; persons=[]
    for (sc,task),g in pred.groupby(['scenario','task']):
        fn=classification if task=='classification' else regression
        rows.append(dict(scenario=sc,task=task,**fn(g)))
        for person,h in g.groupby('participant'): persons.append(dict(scenario=sc,task=task,participant=person,**fn(h)))
    pred.to_csv(out/'test_predictions.csv',index=False); pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False); pd.DataFrame(persons).to_csv(out/'participant_metrics.csv',index=False)
    save(out/'summary.json',dict(test_participants=sorted(TEST),days=len(base),high_days=int((base.fatigue<=2).sum()),predictions=len(pred),model_fits=0,threshold_changes=0,primary='history',morning_conditional=True,manifest_sha256=sha(a.models_dir/'manifest.json'),limitations=['Only two held-out participants','Prior observed self-reports allowed; not cold start','Morning sync availability hypothetical','No clinical safety or causal exercise effect established'],artifacts={f.name:sha(f) for f in out.glob('*.csv')}))
    print('Sealed evaluation complete:',out)
if __name__=='__main__': main()
