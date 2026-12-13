"""PersonaFit V2: gecmis kayitlarla yorgunluk tahmini, katilimci bazli test."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor, GradientBoostingRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error,r2_score

def features(df):
    parts=[]
    for person,g in df.groupby('kisi_id'):
        g=g.copy(); g['tarih']=pd.to_datetime(g.tarih); g=g.set_index('tarih').sort_index()
        if g.index.has_duplicates: raise ValueError(f'Tekrarlanan tarih: {person}')
        g=g.reindex(pd.date_range(g.index.min(),g.index.max(),freq='D')); g['kisi_id']=person
        f=pd.DataFrame(index=g.index)
        for c in ['sleep_duration_h','sleep_quality']: f[c]=g[c]
        for c in ['adim','kalori','nabiz','nabiz_maks','dinlenik_nabiz','fatigue','mood','readiness','soreness','stress','sleep_duration_h','sleep_quality']:
            past=g[c].shift(1)
            f[c+'_lag1']=past
            for n in [3,7]: f[f'{c}_ort{n}']=past.rolling(n,min_periods=1).mean()
            if c in ['nabiz','dinlenik_nabiz','fatigue']:
                base=past.rolling(28,min_periods=3).mean(); f[c+'_sapma']=past-base; f[c+'_gecmis_ort']=base
        f['kisi_id']=person; f['fatigue']=g.fatigue; f['tarih']=g.index
        parts.append(f)
    return pd.concat(parts,ignore_index=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='sonuclar/pmdata/gunluk_veriler.csv'); p.add_argument('--output',default='sonuclar/yorgunluk_modeli_v2'); a=p.parse_args()
    df=features(pd.read_csv(a.data)).dropna(subset=['fatigue']).reset_index(drop=True)
    cols=[c for c in df if c not in ['kisi_id','tarih','fatigue']]; X=df[cols]; y=df.fatigue; groups=df.kisi_id
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(X,y,groups))
    imp=lambda m:make_pipeline(SimpleImputer(strategy='median',add_indicator=True),m)
    models={'Baseline':(imp(DummyRegressor(strategy='mean')),{}),'Ridge':(make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),Ridge()),{'ridge__alpha':[1,10,100]}),'Random Forest':(imp(RandomForestRegressor(n_estimators=100,random_state=42,n_jobs=1)),{'randomforestregressor__min_samples_leaf':[5,15,30]}),'Extra Trees':(imp(ExtraTreesRegressor(n_estimators=100,random_state=42,n_jobs=1)),{'extratreesregressor__min_samples_leaf':[5,15,30]}),'Gradient Boosting':(imp(GradientBoostingRegressor(random_state=42)),{'gradientboostingregressor__max_depth':[1,2],'gradientboostingregressor__n_estimators':[50,100]}),'HistGradientBoosting':(HistGradientBoostingRegressor(random_state=42),{'max_leaf_nodes':[7,15],'l2_regularization':[1,10]})}
    results=[]; fitted={}; preds=df.iloc[te][['kisi_id','tarih','fatigue']].copy()
    for name,(model,grid) in models.items():
        search=GridSearchCV(model,grid,cv=GroupKFold(4),scoring='neg_mean_squared_error',n_jobs=1); search.fit(X.iloc[tr],y.iloc[tr],groups=groups.iloc[tr]); fitted[name]=search.best_estimator_
        pred=np.clip(search.predict(X.iloc[te]),1,5); preds[name]=pred
        r=dict(model=name,CV_RMSE=float(np.sqrt(-search.best_score_)),MAE=float(mean_absolute_error(y.iloc[te],pred)),RMSE=float(np.sqrt(mean_squared_error(y.iloc[te],pred))),R2=float(r2_score(y.iloc[te],pred)),params=search.best_params_); results.append(r); print(r,flush=True)
    best=min(results,key=lambda r:r['CV_RMSE'])['model']; out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    report=dict(secilen_model=best,egitim_satir=len(tr),test_satir=len(te),egitim_kisileri=sorted(groups.iloc[tr].unique()),test_kisileri=sorted(groups.iloc[te].unique()),girdiler=cols,sonuclar=results,notlar='Test kisilerinin yalnizca tahmin gununden onceki gercek gecmis kayitlari kullanilir. Soguk baslangic testi degildir.')
    joblib.dump(dict(model=fitted[best],features=cols,name=best),out/'yorgunluk_modeli.joblib'); preds.to_csv(out/'test_tahminleri.csv',index=False); pd.DataFrame(results).to_csv(out/'model_karsilastirma.csv',index=False); (out/'metrikler.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8'); print('Secilen:',best)
if __name__=='__main__': main()
