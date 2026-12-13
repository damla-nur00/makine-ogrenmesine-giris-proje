from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import streamlit as st
from yorgunluk_modeli_v2 import features
ROOT=Path(__file__).resolve().parent/'sonuclar'
@st.cache_data
def read_data(path,mtime):
    d=pd.read_csv(path); d['tarih']=pd.to_datetime(d['tarih']); return d
@st.cache_resource
def read_model(path,mtime):
    return joblib.load(path)
def panel():
    st.subheader('Gerçek PMData ve yorgunluk tahmini')
    p=ROOT/'pmdata/gunluk_veriler.csv'; m=ROOT/'yorgunluk_modeli_v2/yorgunluk_modeli.joblib'
    if not p.exists() or not m.exists():
        st.error('Günlük CSV veya yerel V2 model dosyası bulunamadı.'); return
    d=read_data(str(p),p.stat().st_mtime)
    person=st.selectbox('PMData katılımcısı',sorted(d.kisi_id.unique()))
    g=d[d.kisi_id==person].sort_values('tarih'); dates=g.tarih.dt.strftime('%Y-%m-%d').tolist()
    day=pd.Timestamp(st.selectbox('Kayıt tarihi',dates,index=len(dates)-1)); r=g[g.tarih==day].iloc[0]
    for col,(key,label,unit) in zip(st.columns(4),[('adim','Adım',''),('kalori','Kalori',' kcal'),('nabiz','Ortalama nabız',' bpm'),('dinlenik_nabiz','Dinlenik nabız',' bpm')]):
        v=r[key]; col.metric(label,'Eksik' if pd.isna(v) else f'{v:.1f}{unit}')
    st.caption('Günlük ölçümler gün sonu özetidir; sabah tahmininin girdisi olarak aynı günün aktivitesi kullanılmaz.')
    h=g[g.tarih<=day].tail(7).set_index('tarih')
    st.subheader('Son 7 kayıt günü')
    a,b,c=st.columns(3)
    with a:
        st.markdown('**Adım sayısı**'); st.bar_chart(h[['adim']],height=190)
    with b:
        st.markdown('**Uyku (saat)**'); st.bar_chart(h[['uyku_saat']],height=190)
    with c:
        st.markdown('**Günlük nabız (bpm)**'); st.line_chart(h[['nabiz','dinlenik_nabiz']],height=190)
    st.caption('Gün içi dakika bazlı nabız bu günlük CSV içinde yoktur.')
    st.caption('Uyku grafiği Fitbit ölçümüdür. Eksik kayıtlar sıfır olarak doldurulmaz.')
    f=features(g[g.tarih<=day]); row=f[f.tarih==day]
    if row.empty: st.warning('Tahmin girdisi yok.'); return
    # Only load the model produced locally by the user's V2 training script.
    ck=read_model(str(m),m.stat().st_mtime); x=row[ck['features']]
    if x.notna().sum(axis=1).iloc[0]==0: st.warning('Tahmin için yeterli girdi yok.'); return
    if pd.isna(r.sleep_duration_h) or pd.isna(r.sleep_quality): st.warning('Bugünkü uyku anketi eksik; model eksik girdileri eğitim medyanıyla işler.')
    if pd.isna(row.iloc[0]['fatigue_lag1']): st.warning('Önceki gün yorgunluk kaydı eksik; tahmin daha belirsiz olabilir.')
    pred=float(np.clip(ck['model'].predict(x)[0],1,5)); a,b=st.columns(2)
    a.metric('Tahmini Wellness puanı',f'{pred:.2f}/5'); b.metric('Gerçek Wellness puanı','Eksik' if pd.isna(r.fatigue) else f'{r.fatigue:.0f}/5')
    st.caption(f"Model: {ck['name']}. Geçmiş kayıtlar ve seçili günün uyku anketi kullanılır. Bu gösterim bağımsız test değildir.")
    from karar_destek_v5 import show
    show(pred, bool(pd.notna(r.sleep_duration_h) and pd.notna(r.sleep_quality) and pd.notna(row.iloc[0]['fatigue_lag1'])))
