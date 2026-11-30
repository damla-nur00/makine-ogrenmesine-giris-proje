"""Exploratory threshold and apparent calibration audit of saved OOF predictions.
No base models are retrained. Results are NOT independent validation.
"""
import argparse, json, zipfile, io, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss
ROOT = Path(__file__).resolve().parents[1]

def table(y,s,ts,reverse=False):
    pred = s[:,None] <= ts if reverse else s[:,None] >= ts
    tp=(pred & y[:,None]).sum(0); fp=(pred & ~y[:,None]).sum(0)
    fn=y.sum()-tp; tn=(~y).sum()-fp
    r=tp/y.sum(); sp=tn/(~y).sum(); pr=np.divide(tp,tp+fp,out=np.zeros(len(ts),float),where=(tp+fp)>0)
    return pd.DataFrame(dict(threshold=ts,tp=tp,fp=fp,fn=fn,tn=tn,recall=r,precision=pr,specificity=sp,f1=2*tp/np.maximum(2*tp+fp+fn,1),balanced_accuracy=(r+sp)/2,fnr=1-r))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'outputs/optimization_v1')
    p.add_argument('--zip',type=Path); p.add_argument('--config',type=Path)
    p.add_argument('--split',type=Path,default=ROOT/'outputs/split.json')
    p.add_argument('--out-dir',type=Path,default=ROOT/'outputs/decision_thresholds')
    a=p.parse_args(); config=json.loads((a.config or a.source/'config.json').read_text()); split=json.loads(a.split.read_text()); out=a.out_dir; out.mkdir(parents=True,exist_ok=True)
    assert hashlib.sha256(a.split.read_bytes()).hexdigest()==config['split'], 'Split hash mismatch'
    z=zipfile.ZipFile(a.zip) if a.zip else None
    def read(f,j):
        name=f'checkpoints/{f}_{j}.csv'
        return pd.read_csv(io.BytesIO(z.read(name)) if z else a.source/name,float_precision='round_trip')
    sweeps=[]; choices=[]; cal=[]; reference=None
    for k,j in enumerate(config['jobs']):
        chunks=[]
        for f in split['folds']:
            d=read(f['fold'],j['id']); assert (d.fold==f['fold']).all() and (d.job_id==j['id']).all() and set(d.participant)==set(f['validation']); chunks.append(d)
        d=pd.concat(chunks).sort_values(['participant','date']).reset_index(drop=True)
        assert not d.duplicated(['participant','date']).any() and not set(d.participant)&set(split['test']) and (d.high==(d.fatigue<=2)).all() and np.isfinite(d.value).all()
        keys=d[['participant','date','fatigue','high','fold']]
        if reference is None: reference=keys.copy()
        else: assert keys.equals(reference)
        y=d.high.to_numpy(bool); s=d.value.to_numpy(float); rev=j['task']=='regression'; meta={k:j[k] for k in ['id','model','task','case','scenario','variant','high_weight']}
        variants={'raw':s}
        if not rev:
            assert ((s>=0)&(s<=1)).all()
            q=np.clip(s,1e-6,1-1e-6); x=np.log(q/(1-q)).reshape(-1,1)
            lr=LogisticRegression(C=1,max_iter=1000).fit(x,y); variants['sigmoid_apparent']=lr.predict_proba(x)[:,1]
            for method,v in variants.items():
                cal.append(dict(**meta,method=method,raw_is_probability=bool(d.probability.all()),ap=average_precision_score(y,v),auc=roc_auc_score(y,v),brier=brier_score_loss(y,v),logloss=log_loss(y,np.clip(v,1e-6,1-1e-6)),mean_score=v.mean(),prevalence=y.mean(),calibration_slope=float(lr.coef_[0,0]) if method!='raw' else np.nan,calibration_intercept=float(lr.intercept_[0]) if method!='raw' else np.nan))
        for method,v in variants.items():
            fixed=np.array([2,2.25,2.5,2.75,3]) if rev else np.arange(0,101)/100
            sweeps.append(table(y,v,fixed,rev).assign(**meta,method=method))
            u=table(y,v,np.unique(np.r_[v,2.5 if rev else .5]),rev)
            for target in [.7,.8,.9]:
                best=u[u.recall>=target].sort_values(['specificity','precision','f1'],ascending=False).iloc[0].to_dict()
                choices.append(dict(**meta,method=method,target_recall=target,**best))
        if (k+1)%100==0: print(f'{k+1}/{len(config["jobs"])}',flush=True)
    if z:z.close()
    pd.concat(sweeps,ignore_index=True).to_csv(out/'threshold_grid.csv',index=False)
    pd.DataFrame(choices).to_csv(out/'recall_targets.csv',index=False)
    pd.DataFrame(cal).to_csv(out/'calibration.csv',index=False)
    summary=dict(jobs=len(config['jobs']),checkpoint_files=len(config['jobs'])*len(split['folds']),rows_per_job=len(reference),high_days=int(reference.high.sum()),participants=sorted(reference.participant.unique()),base_fits=0,calibration_fits=len(cal)//2,test_read=False,limitations=['Thresholds selected and scored on same OOF labels; optimistic exploratory results','Sigmoid calibration fitted and evaluated on same pooled OOF predictions; apparent metrics only','OOF models share training participants across folds; leave-fold-out calibration alone would not remove leakage','SVM raw sigmoid decision scores are not probabilities','Final calibration and thresholds require inner grouped predictions within each outer training split','Sleep delays are scenarios, not tunable deployment parameters'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
