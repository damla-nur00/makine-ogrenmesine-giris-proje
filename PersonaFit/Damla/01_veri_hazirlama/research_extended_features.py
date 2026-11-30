"""Development-only descriptive audit; no feature selection or model training."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
DEV={f'p{i:02}' for i in range(1,17)}-{'p05','p12'}

def stats(a,b):
    m=np.isfinite(a)&np.isfinite(b); a=a[m]; b=b[m]; n=len(a)
    if n<10 or np.ptp(a)==0 or np.ptp(b)==0: return n,np.nan,np.nan
    return n,np.corrcoef(a,b)[0,1],np.corrcoef(pd.Series(a).rank(),pd.Series(b).rank())[0,1]

def main():
    root=Path(__file__).resolve().parents[1]/'outputs'/'extended_features_v3'
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,default=root/'fatigue_extended.csv'); p.add_argument('--out',type=Path,default=root.parent/'extended_feature_research'); args=p.parse_args()
    d=pd.read_csv(args.input); assert set(d.participant)==DEV and len(d)==1512 and not d.duplicated(['participant','date']).any()
    assert d.fatigue.between(1,5).all() and (d.fatigue<=2).sum()==506
    x=d.drop(columns=['participant','date','fatigue']).astype(float); assert x.shape[1]==2806 and not np.isinf(x.to_numpy()).any()
    y=d.fatigue.to_numpy(float); z=(y<=2).astype(float); out=args.out; out.mkdir(parents=True,exist_ok=True)
    rows=[]; persons=[]; duplicates=[]; hashes={}; groups=d.groupby('participant').indices
    for c in x:
        a=x[c].to_numpy(); n,r,s=stats(a,y); _,rh,sh=stats(a,z)
        ax=[]; yy=[]; zz=[]
        for pid,ix in groups.items():
            nn,rr,ss=stats(a[ix],y[ix]); _,hh,hs=stats(a[ix],z[ix]); persons.append((c,pid,nn,rr,ss,hh,hs))
            ix=ix[np.isfinite(a[ix])]
            if len(ix):
                ax.extend(a[ix]-a[ix].mean()); yy.extend(y[ix]-y[ix].mean()); zz.extend(z[ix]-z[ix].mean())
        _,wr,ws=stats(np.array(ax),np.array(yy)); _,wh,whs=stats(np.array(ax),np.array(zz))
        rows.append(dict(feature=c,valid=n,missing_fraction=1-n/len(d),unique=x[c].nunique(),pearson=r,spearman=s,high_pearson=rh,high_spearman=sh,within_pearson=wr,within_centered_rank=ws,within_high_pearson=wh,within_high_centered_rank=whs))
        h=hashlib.sha256(pd.util.hash_pandas_object(x[c],index=False).values.tobytes()).hexdigest()
        if h in hashes and x[c].equals(x[hashes[h]]): duplicates.append((c,hashes[h]))
        else: hashes[h]=c
    r=pd.DataFrame(rows); r.to_csv(out/'correlations.csv',index=False)
    pd.DataFrame(persons,columns=['feature','participant','valid','pearson','spearman','high_pearson','high_spearman']).to_csv(out/'participant_correlations.csv',index=False)
    pd.DataFrame(duplicates,columns=['feature','identical_to']).to_csv(out/'duplicate_features.csv',index=False)
    # Pairwise complete Pearson using matrix products; no imputation.
    v=x.to_numpy(); mask=np.isfinite(v).astype(float); a=np.nan_to_num(v,nan=0.); a-=np.divide(a.sum(0),mask.sum(0),out=np.zeros(a.shape[1]),where=mask.sum(0)>0)*mask
    n=mask.T@mask; sums=a.T@mask; sq=(a*a).T@mask; cross=a.T@a
    with np.errstate(divide='ignore',invalid='ignore'):
        cov=cross-sums*sums.T/n; var=sq-sums*sums/n; corr=cov/np.sqrt(np.maximum(var,0)*np.maximum(var.T,0))
    i,j=np.where(np.triu((n>=30)&(np.abs(corr)>=.95)&(var>1e-12)&(var.T>1e-12),1)); names=x.columns.to_numpy()
    pd.DataFrame({'feature_a':names[i],'feature_b':names[j],'n':n[i,j].astype(int),'pearson':np.clip(corr[i,j],-1,1)}).to_csv(out/'high_feature_correlations.csv',index=False)
    r['window']=r.feature.str.extract(r'__(?:mean|sum|last|count)_?(all|\d+)',expand=False).fillna('legacy_or_other')
    r.groupby('window').agg(features=('feature','size'),mean_missing=('missing_fraction','mean'),mean_abs_within=('within_pearson',lambda s:s.abs().mean())).to_csv(out/'window_summary.csv')
    summary=dict(rows=len(d),participants=len(DEV),features=x.shape[1],high_days=int(z.sum()),all_missing=int((r.valid==0).sum()),constant_including_empty=int((r.unique<=1).sum()),duplicate_columns=len(duplicates),high_correlation_pairs=len(i),input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),models_trained=0,limitations=['Descriptive only; no selection on full development data for CV','Within centered rank is rank correlation of centered values, not mean participant Spearman','Minimum 10 paired observations for target correlation; 30 for feature pairs','Actual availability remains conditional on existing pipeline assumptions'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
