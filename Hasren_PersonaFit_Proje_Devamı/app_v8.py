import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from html import escape
from pmdata_panel_v5 import read_data, read_model, ROOT as DATA, features
from karar_destek_v5 import compare
from dashboard_utils import DIRS, results, simulate, ROOT
st.set_page_config(page_title='PersonaFit V8',page_icon='⚡',layout='wide')
st.markdown("""<style>.stApp{background:#edf0f5;color:#192334}.block-container{padding:1.5rem 2rem;max-width:1600px} [data-testid=stSidebar]{background:#202a3d}[data-testid=stSidebar] *{color:#e8eef8!important}[data-testid=stSidebar] [role=radiogroup] label{padding:6px;border-radius:5px}[data-testid=stSidebar] [role=radiogroup] label:has(input:checked){background:#304565}.stButton button{background:#3769ef;color:white;border:0}h1{font-size:1.65rem!important}h2{font-size:1.15rem!important}h3{font-size:1rem!important}.pfcard{background:white;border:1px solid #e1e6ee;border-radius:7px;padding:12px;min-height:82px}.pfvalue{font-size:1.12rem;font-weight:700}.pflabel{font-size:.78rem;color:#64748b}.pfgrid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:7px}.pfpanel{padding:12px;border-radius:7px;min-height:180px;font-size:.94rem;line-height:1.45}.pfpanel h4{font-size:1rem;margin:0 0 8px}.pfpanel p{margin:6px 0}[data-testid=stVerticalBlockBorderWrapper]{background:#fafbfc;border-radius:8px}</style>""",unsafe_allow_html=True)
st.sidebar.title('⚡ PersonaFit')
st.sidebar.caption('Kişiselleştirilmiş Egzersiz Öneri Sistemi')
pages=['Ana Sayfa','Kullanıcı ve Veri','Gerçek PMData','Günlük Öneri','60 Günlük Simülasyon','Model Karşılaştırma','Hakkında']
icons=['🏠','👤','📊','🏃','📅','📈','ℹ️']
page=st.sidebar.radio('Menü',pages,format_func=lambda p:icons[pages.index(p)]+'  '+p)
st.sidebar.markdown('---\n**Veri Seti: PMData**\n\n16 katılımcı • Akademik prototip')
st.title('Kişiselleştirilmiş Egzersiz Önerisi' if page=='Ana Sayfa' else page)
st.caption({'Gerçek PMData':'Geçmiş giyilebilir cihaz ölçümleri ve anket kayıtları.','Kullanıcı ve Veri':'Katılımcı özeti ve veri yeterliliği.','60 Günlük Simülasyon':'Bağımsız deneysel simülasyon.','Model Karşılaştırma':'Doğrulama ve eğitim sonuçları.','Hakkında':'Akademik araştırma prototipi.'}.get(page,'Geçmiş ölçümler ve bağımsız deneysel simülasyon • Tıbbi öneri değildir.'))
if page=='Hakkında':
    st.markdown("""<div style="background:#202a3d;color:#fff;padding:28px;border-radius:12px"><h2 style="color:#fff">⚡ PersonaFit</h2><h3 style="color:#fff">Akıllı ve Kişiselleştirilmiş Egzersiz Öneri Sistemi</h3><p>Giyilebilir teknoloji • Makine öğrenmesi • Takviyeli öğrenme</p></div>""",unsafe_allow_html=True)
    st.subheader('🎯 Projenin amacı')
    st.write('PersonaFit, fiziksel aktivite, nabız, uyku ve yorgunluk verilerini değerlendirerek kişiselleştirilmiş egzersiz önerileri oluşturmayı amaçlar. Kondisyon gelişimini desteklemeyi ve egzersiz yükü ile toparlanma arasındaki dengeyi gözetmeyi hedefler.')
    st.subheader('Veri seti ve veri analizi')
    st.write('PMData veri seti, giyilebilir cihaz ölçümleri ve günlük Wellness anketlerinden oluşur. Adım, kalori, nabız, uyku ve yorgunluk bilgileri değerlendirilir.')
    for col,(label,value) in zip(st.columns(4), [('Katılımcı','16'),('Günlük kayıt','2.398'),('Karar algoritması','4'),('Simülasyon','60 gün')]):
        with col:
            with st.container(border=True): st.metric(label,value)
    st.subheader('Kullanılan algoritmalar')
    for col,items in zip(st.columns(2), [[('Ridge Regression','Wellness ve yorgunluk düzeyi tahmini.'),('Q-Learning','Deneyimlerden öğrenerek egzersiz seçimi.')],[('Deep Q-Network (DQN)','Sinir ağı tabanlı egzersiz kararları.'),('Random ve Rule-Based','Karşılaştırma için rastgele ve kural tabanlı referans yöntemler.')]]):
        with col:
            for name,desc in items:
                with st.container(border=True):
                    st.markdown('**'+name+'**'); st.write(desc)
    st.subheader('Fizyolojik yük ve toparlanma')
    for col,(name,desc) in zip(st.columns(3), [('ATL','Kısa süreli antrenman yükü.'),('CTL','Uzun vadeli antrenman yükü ve kondisyon göstergesi.'),('TSB','Antrenman yükü ve toparlanma dengesi.')]):
        with col:
            with st.container(border=True): st.markdown('**'+name+'**'); st.write(desc)
    st.subheader('Güvenlik ve karar destek mekanizması')
    st.write('Wellness tahmini ve kural tabanlı güvenlik filtresi, eksik veri ve simülasyonda belirlenen risk koşullarında egzersiz yoğunluğunu sınırlandırmayı amaçlar.')
    st.subheader('Sistemin çalışma prensibi')
    def flow_step(label):
        st.markdown(f'<div style="background:white;border:1px solid #dce3ed;border-radius:8px;padding:12px;text-align:center;color:#192334">{escape(label)}</div>',unsafe_allow_html=True)
    def arrow(): st.markdown('<div style="text-align:center;color:#527bc6">↓</div>',unsafe_allow_html=True)
    left,right=st.columns(2)
    for col,steps in [(left,['PMData ölçümleri','Veri ön işleme','Ridge Regression — Wellness tahmini']),(right,['Bağımsız simülasyon','Fizyolojik yük hesabı','RL ajanı — egzersiz seçimi'])]:
        with col:
            for step in steps: flow_step(step); arrow()
    flow_step('Wellness kontrolü ve güvenlik filtresi'); arrow(); flow_step('Deneysel egzersiz önerisi')
    st.subheader('Kullanılan teknolojiler')
    st.markdown('Python · Streamlit · PyTorch · Scikit-learn · Pandas · NumPy · Altair')
    st.subheader('Proje kapsamı ve kullanım amacı')
    st.write('PersonaFit, giyilebilir teknolojilerden elde edilen verileri makine öğrenmesi ve takviyeli öğrenme yöntemleriyle birleştiren akademik bir karar destek sistemidir. Gerçek PMData ölçümleri ve bağımsız deneysel simülasyon ortamı kullanılarak farklı egzersiz stratejileri değerlendirilmektedir.')
    st.caption('PersonaFit akademik araştırma ve geliştirme amacıyla tasarlanmıştır; tıbbi teşhis veya tedavi amacı taşımaz. Güvenlik eşikleri klinik olarak doğrulanmış değildir.')
    st.stop()
with st.sidebar.expander('Simülasyon ayarları',expanded=page=='Kullanıcı ve Veri'):
    profile=st.selectbox('Profil',['Az aktif','Orta','Sporcu'],key='pf_profile')
    model=st.selectbox('Algoritma',list(DIRS),key='pf_model')
    day=st.slider('Simülasyon günü',1,60,1,key='pf_day')
    seed=st.number_input('Rastgelelik tohumu',0,999999,100000,key='pf_seed')
@st.cache_data(show_spinner='Simülasyon hesaplanıyor…')
def run(profile,seed): return {m:simulate(m,profile,seed) for m in DIRS}
def fmt(v,n=1,unit=''):
    return 'Eksik' if pd.isna(v) else f'{v:,.{n}f}'.replace(',','@').replace('.',',').replace('@','.')+unit

def actual():
    p=DATA/'pmdata/gunluk_veriler.csv'; m=DATA/'yorgunluk_modeli_v2/yorgunluk_modeli.joblib'
    if not p.exists() or not m.exists(): st.error('Yerel CSV veya model bulunamadı.'); st.stop()
    d=read_data(str(p),p.stat().st_mtime)
    a,b,c=st.columns([2,2,1]); person=a.selectbox('Kullanıcı seçin',sorted(d.kisi_id.unique()),key='pf_person')
    g=d[d.kisi_id==person].sort_values('tarih'); dates=g.tarih.dt.strftime('%Y-%m-%d').tolist()
    date=b.selectbox('Tarih seçin',dates,index=len(dates)-1,format_func=lambda x:pd.Timestamp(x).strftime('%d.%m.%Y'),key='pf_date_'+person)
    c.write(''); c.write(''); clicked=c.button('Öneriyi yenile',type='primary') if page in ('Ana Sayfa','Günlük Öneri') else False
    dt=pd.Timestamp(date); row=g[g.tarih==dt].iloc[0]; f=features(g[g.tarih<=dt]); x=f[f.tarih==dt]; ck=read_model(str(m),m.stat().st_mtime)
    pred=None; complete=False
    if not x.empty and x[ck['features']].notna().sum(axis=1).iloc[0]>0:
        pred=float(np.clip(ck['model'].predict(x[ck['features']])[0],1,5)); complete=bool(pd.notna(row.sleep_duration_h) and pd.notna(row.sleep_quality) and pd.notna(x.iloc[0]['fatigue_lag1']))
    return row,g[g.tarih<=dt].tail(7),pred,complete,clicked

def cards(row,pred):
    vals=[('❤️ Dinlenik nabız',fmt(row.dinlenik_nabiz,1,' bpm')),('💓 Ortalama nabız',fmt(row.nabiz,1,' bpm')),('👣 Adım sayısı',fmt(row.adim,0)),('🔥 Kalori',fmt(row.kalori,0,' kcal')),('🌙 Uyku süresi',fmt(row.uyku_saat,1,' saat')),('🔋 Wellness tahmini',fmt(pred,2,' / 5'))]
    st.markdown('<div class="pfgrid">'+''.join(f'<div class="pfcard"><div class="pflabel">{escape(k)}</div><div class="pfvalue">{escape(v)}</div></div>' for k,v in vals)+'</div>',unsafe_allow_html=True)

def decision(pred,complete,clicked):
    if pred is None: return 'Karar yok','Yeterli tahmin girdisi bulunamadı.','Eksik veriler nedeniyle birleşik karar hesaplanmadı.'
    if model not in ('Q-Learning','DQN'): return 'Karar yok','Birleşik Wellness desteği Q-Learning ve DQN için mevcut.','Random ve Rule-Based bağımsız simülasyonda kullanılabilir.'
    try: z=compare(model,profile,int(seed),day,pred,complete)
    except Exception as e: return 'Karar hesaplanamadı','Simülasyon hatası.',str(e)
    final=z['İki katman sonrası']; reason=('Temel anket girdilerinden en az biri eksik olduğu için deneysel kural dinlenmeyi seçer.' if not complete else 'Wellness puanı 2 veya altında olduğu için dinlenme kuralı uygulanır.' if pred<=2 else 'Wellness puanı 2 ile 3 arasında olduğu için yalnız hafif aktivite veya dinlenmeye izin verilir.' if pred<3 else 'Wellness puanı en az 3 olduğu için ek yoğunluk kısıtı uygulanmaz.')
    return final, f'{model} ajanının ilk seçimi: {z["Ajan seçimi"]}. Birleşik karar: {final}.', f'Tahmini Wellness: {fmt(pred,2," / 5")}. {reason}'

def exercise_detail(name):
    from q_learning import sim
    for action in sim.AKSIYONLAR:
        if action['ad']==name:
            duration=next((action[k] for k in ('sure','sure_dk','dakika','duration','duration_min') if k in action),None)
            intensity={'dinlenme':'Dinlenme','hafif':'Hafif','orta':'Orta','yuksek':'Yüksek'}.get(action['sinif'],action['sinif'])
            return f'Yoğunluk: {intensity}'+(f' · Süre: {duration} dk' if duration is not None else '')
    return ''

def panelbox(title,body,bg):
    st.markdown(f'<div class="pfpanel" style="background:{bg}"><h4>{escape(title)}</h4>{body}</div>',unsafe_allow_html=True)

def charts(h):
    h=h.copy(); h['Tarih']=h.tarih.dt.strftime('%d.%m'); order=h.Tarih.tolist(); a,b,c=st.columns(3)
    for col,title,keys in [(a,'Son 7 kayıt günü – Adım ve kalori',['adim','kalori']),(b,'Uyku ve kayıtlı Wellness',['uyku_saat','fatigue']),(c,'Günlük nabız değişimi',['nabiz','dinlenik_nabiz'])]:
        with col:
            with st.container(border=True):
                st.markdown('**'+title+'**')
                labels={'adim':'Adım','kalori':'kcal','uyku_saat':'Uyku (saat)','fatigue':'Wellness (1–5)','nabiz':'Ortalama nabız','dinlenik_nabiz':'Dinlenik nabız'}
                base=alt.Chart(h).encode(x=alt.X('Tarih:N',sort=order,axis=alt.Axis(labelAngle=0,title=None)))
                if keys[0]=='nabiz':
                    chart=alt.Chart(h.rename(columns=labels)).transform_fold([labels[k] for k in keys],as_=['Ölçüm','bpm']).mark_line(point=True).encode(x=alt.X('Tarih:N',sort=order,axis=alt.Axis(labelAngle=0,title=None)),y=alt.Y('bpm:Q',scale=alt.Scale(zero=False)),color=alt.Color('Ölçüm:N',legend=alt.Legend(orient='bottom'),scale=alt.Scale(range=['#2563a6','#75a9db'])))
                else:
                    chart=alt.layer(base.mark_bar(color='#6098ee',opacity=.75).encode(y=alt.Y(keys[0]+':Q',title=labels[keys[0]])),base.mark_line(color='#e49b43',point=True).encode(y=alt.Y(keys[1]+':Q',title=labels[keys[1]],scale=alt.Scale(domain=[1,5]) if keys[1]=='fatigue' else alt.Scale()))).resolve_scale(y='independent')
                st.altair_chart(chart.properties(height=205),use_container_width=True)
    st.caption('Günlük gerçek kayıtlar; eksik değerler sıfır değildir. Dakika bazlı nabız bu CSV’de yoktur. Wellness çizgisi gerçek anket kaydıdır.')

if page in ('Ana Sayfa','Gerçek PMData','Kullanıcı ve Veri','Günlük Öneri'):
    row,h,pred,complete,clicked=actual()
    if page=='Kullanıcı ve Veri':
        st.info('Katılımcı ve tarih gerçek PMData kaydını seçer. Sol menüdeki profil, algoritma ve gün bağımsız simülasyona aittir.')
        cards(row,pred)
        st.subheader('Katılımcı ve kayıt bilgileri')
        st.write(f'Katılımcı: **{row.kisi_id}** · Seçilen tarih: **{row.tarih:%d.%m.%Y}**')
        a,b,c=st.columns(3)
        a.metric('Son 7 kayıt günü',len(h)); b.metric('Adım kaydı bulunan gün',int(h.adim.notna().sum())); c.metric('Wellness kaydı bulunan gün',int(h.fatigue.notna().sum()))
        st.caption('Wellness ölçeği: 1 = çok yorgun, 5 = çok dinç. Simülasyon profili katılımcının gerçek kondisyon sınıfı değildir.')
        st.subheader('Veri yeterliliği — son 7 kayıt')
        for col,label in [('adim','Adım'),('kalori','Kalori'),('nabiz','Ortalama nabız'),('dinlenik_nabiz','Dinlenik nabız'),('uyku_saat','Uyku'),('fatigue','Wellness')]:
            n=int(h[col].notna().sum()); st.progress(n/len(h),text=f'{label}: {n}/{len(h)} kayıt')
        st.caption('Ayrıntılı zaman serileri ve ölçüm tablosu Gerçek PMData sayfasındadır.')
        st.stop()
    if page in ('Ana Sayfa','Günlük Öneri'):
        final,desc,reason=decision(pred,complete,clicked)
        a,b,c=st.columns([2,1.25,1.25])
        with a:
            st.markdown('**Günlük özet**'); cards(row,pred)
        with b: panelbox('Bugünkü deneysel öneri',f'<h4>{escape(final)}</h4><p>{escape(exercise_detail(final))}</p><p>{escape(desc)}</p>','#e3f3e9')
        with c: panelbox('Önerinin gerekçesi',f'<p>{escape(reason)}</p>','#f2eff9')
        st.caption('Gerçek Wellness tahmini bağımsız simülasyona uygulanır; gerçek kişiye ait ATL/CTL veya klinik öneri değildir. Eşikler doğrulanmamıştır.')
    else:
        cards(row,pred); st.write('Gerçek Wellness kaydı: '+fmt(row.fatigue,0,' / 5'))
    if not complete: st.warning('Temel anket girdileri eksik; tahmin varsa eğitim medyanıyla işlenir.')
    if page=='Günlük Öneri' and pred is not None and model in ('Q-Learning','DQN'):
        st.subheader('Karar süreci')
        try:
            z=compare(model,profile,int(seed),day,pred,complete)
            for col,key in zip(st.columns(4),['Ajan seçimi','Orijinal filtre','Wellness kuralı','İki katman sonrası']):
                with col:
                    with st.container(border=True): st.caption({'Orijinal filtre':'Güvenlik filtresi tek başına','İki katman sonrası':'Birleşik karar'}.get(key,key)); st.write('**'+z[key]+'**')
            st.caption('Orijinal filtre tek başına karşılaştırma içindir; birleşik karar Wellness kontrolü ve güvenlik filtresini birlikte kullanır.')
        except Exception as e: st.warning(str(e))
    if page in ('Ana Sayfa','Gerçek PMData'): charts(h)
    if page=='Gerçek PMData':
        st.subheader('Son kayıtların ayrıntıları')
        t=h[['tarih','adim','kalori','nabiz','dinlenik_nabiz','uyku_saat','fatigue']].copy()
        t['tarih']=t.tarih.dt.strftime('%d.%m.%Y')
        for k in t.columns[1:]: t[k]=t[k].map(lambda v: 'Kayıt yok' if pd.isna(v) else fmt(v,0 if k in ('adim','fatigue') else 2))
        st.dataframe(t.rename(columns={'tarih':'Tarih','adim':'Adım sayısı','kalori':'Kalori (kcal)','nabiz':'Ortalama nabız (bpm)','dinlenik_nabiz':'Dinlenik nabız (bpm)','uyku_saat':'Uyku (saat)','fatigue':'Wellness puanı'}),hide_index=True)
        st.caption('Eksik ölçümler boş bırakılır; tahmin ile gerçek anket puanı farklı göstergelerdir.')
    if page!='Ana Sayfa': st.stop()
try:
    traces=run(profile,int(seed)); df=traces[model]; r=df.iloc[day-1]
except Exception as e: st.error(f'Simülasyon hatası: {e}'); st.stop()
def daily():
    st.subheader('Günlük özet')
    cols=st.columns(4)
    for col,label,value in zip(cols,['Dinlenik nabız (sim.)','Uyku (sim.)','Kondisyon (CTL)','Yorgunluk yükü (ATL)'],[f'{r.dinlenik_nabiz:.0f} bpm',f'{r.uyku_saat:.1f} saat',f'{r.CTL_once:.1f}',f'{r.ATL_once:.1f}']): col.metric(label,value)
    x,y=st.columns(2)
    with x:
        with st.container(border=True):
            st.markdown('**Bugünkü öneri**'); st.success(f'{r.uygulanan} • {r.sure} dk'); st.write(f'Tahmini tepe nabız: {r.tahmini_tepe_nabiz:.0f} bpm'); st.write(f'Beklenen TRIMP: {r.beklenen_TRIMP:.1f}')
    with y:
        with st.container(border=True):
            st.markdown('**Önerinin gerekçesi**'); st.write(f'Ajan seçimi: {r.onerilen}. TSB: {r.TSB_once:.1f}.')
            if r.filtrelendi: st.warning('Güvenlik filtresi öneriyi değiştirdi. '+(r.gerekce or 'Simülasyon güvenlik kuralı uygulandı.'))
            else: st.write('Simülasyon filtresi öneriyi değiştirmedi.')
    st.caption('ATL, fizyolojik yük göstergesidir; denetimli yorgunluk tahmini değildir.')
def history():
    st.subheader('Son 7 simülasyon günü'); h=df.iloc[max(0,day-7):day].set_index('gun'); x,y=st.columns(2)
    with x:
        st.markdown('**Nabız değişimi (bpm)**'); data=h[['dinlenik_nabiz','tahmini_tepe_nabiz']].rename(columns={'dinlenik_nabiz':'Dinlenik nabız','tahmini_tepe_nabiz':'Tahmini tepe nabız'}); st.line_chart(data,height=220,x_label='Gün',y_label='bpm')
    with y:
        st.markdown('**Uyku süresi**'); st.bar_chart(h[['uyku_saat']].rename(columns={'uyku_saat':'Uyku'}),height=220,x_label='Gün',y_label='Saat')
    if len(h)<7: st.caption(f'Henüz {len(h)} günlük simülasyon geçmişi mevcut.')
    st.caption('Gerçek ölçümler için Gerçek PMData sayfasını kullan. Simülasyon adım veya kalori ölçümü üretmez.')
def simulation():
    st.subheader('60 günlük simülasyon sonucu')
    st.caption(f'Profil: {profile} · Algoritma: {model} · Seed: {seed}')
    a,b,c,d=st.columns(4)
    a.metric('Toplam ödül',fmt(df.odul.sum(),2)); b.metric('CTL değişimi',fmt(df.CTL.iloc[-1]-df.CTL_once.iloc[0],2)); c.metric('Filtre müdahalesi',int(df.filtrelendi.sum())); d.metric('Son motivasyon',fmt(df.motivasyon.iloc[-1],2))
    st.caption('CTL uzun vadeli yükü, ATL kısa vadeli yükü, TSB ise yük dengesini temsil eder. Grafikler bağımsız simülasyon sonuçlarıdır.')
    x,y=st.columns(2)
    with x:
        st.markdown('**Kondisyon (CTL) — dört algoritma**'); st.line_chart(pd.DataFrame({m:t.set_index('gun').CTL for m,t in traces.items()}),height=250,x_label='Gün',y_label='CTL')
    with y:
        st.markdown('**Yorgunluk yükü ve toparlanma**'); st.line_chart(df.set_index('gun')[['ATL','TSB']],height=250,x_label='Gün',y_label='Yük / denge')
    x,y=st.columns(2)
    with x:
        st.markdown('**Motivasyon**'); st.line_chart(df.set_index('gun')[['motivasyon']],height=220,x_label='Gün',y_label='Motivasyon')
    with y:
        st.markdown('**Uygulanan egzersizler**'); st.altair_chart(alt.Chart(df.uygulanan.value_counts().rename_axis('Egzersiz').reset_index(name='Gün sayısı')).mark_bar().encode(x='Gün sayısı:Q',y=alt.Y('Egzersiz:N',sort='-x')).properties(height=220),use_container_width=True)
    st.markdown('**Günlük öneri kayıtları**'); st.dataframe(df[['gun','onerilen','uygulanan','filtrelendi','odul','ATL','CTL','TSB']].round(2).rename(columns={'gun':'Gün','onerilen':'Önerilen','uygulanan':'Uygulanan','filtrelendi':'Filtrelendi','odul':'Ödül'}),hide_index=True)
def comparison():
    st.subheader('Model karşılaştırması — doğrulama kayıtları')
    try: val=results(); val=val[val.profil==profile]
    except Exception as e: st.error(f'Sonuçlar okunamadı: {e}'); return
    g=val.groupby('model'); table=g[['toplam_odul','kondisyon_kazanimi','onerilen_riskli_orani','riskli_oneri_orani']].mean(); table['odul_std']=g.toplam_odul.std(); table['pozitif_CTL_orani']=g.kondisyon_kazanimi.apply(lambda s:(s>0).mean())
    if table.empty: st.warning('Bu profil için doğrulama kaydı bulunamadı.'); return
    st.caption(f'Seçili profil: {profile} · Doğrulama kayıtları: {len(val)}')
    a,b,c=st.columns(3)
    a.metric('En yüksek ortalama ödül',str(table.toplam_odul.idxmax()),fmt(table.toplam_odul.max(),2))
    b.metric('En yüksek CTL artışı',str(table.kondisyon_kazanimi.idxmax()),fmt(table.kondisyon_kazanimi.max(),2))
    c.metric('En düşük filtre öncesi risk',str(table.onerilen_riskli_orani.idxmin()),fmt(100*table.onerilen_riskli_orani.min(),2,' %'))
    st.caption('Bu ölçütler farklı amaçları temsil eder; tek başına en iyi algoritmayı belirlemez.')
    display=table.copy()
    for k in ['onerilen_riskli_orani','riskli_oneri_orani','pozitif_CTL_orani']: display[k]=display[k].map(lambda v:f'%{100*v:.2f}')
    st.dataframe(display.rename(columns={'toplam_odul':'Toplam ödül','kondisyon_kazanimi':'Kondisyon değişimi','onerilen_riskli_orani':'Filtre öncesi risk','riskli_oneri_orani':'Filtre sonrası risk','odul_std':'Ödül std.','pozitif_CTL_orani':'Pozitif CTL oranı'}).round(2))
    x,y=st.columns(2)
    with x:
        st.markdown('**Ortalama toplam ödül**'); st.bar_chart(table[['toplam_odul']],height=240,y_label='Ödül')
    with y:
        st.markdown('**Filtre öncesi ve sonrası risk (%)**'); st.bar_chart(table[['onerilen_riskli_orani','riskli_oneri_orani']].mul(100).rename(columns={'onerilen_riskli_orani':'Önce','riskli_oneri_orani':'Sonra'}),height=240,y_label='%')
    st.markdown('**Kümülatif ödül — seçili simülasyon**'); st.line_chart(pd.DataFrame({m:t.set_index('gun').odul.cumsum() for m,t in traces.items()}),height=260,x_label='Gün',y_label='Ödül')
    st.caption('Pozitif CTL oranı: kondisyon artışı görülen bölüm oranı; klinik hedef değildir. Risk oranları simülasyon kurallarına göredir; filtre öncesi/sonrası oranları ayrı filtresiz deney yerine geçmez.')
    x,y=st.columns(2)
    for col,m in zip([x,y],['Q-Learning','DQN']):
        with col:
            st.markdown(f'**{m} — eğitim adaptasyonu**')
            try:
                h=pd.read_csv(ROOT/DIRS[m][0]/'egitim.csv').set_index('episode'); st.line_chart(h.toplam_odul.rolling(100,min_periods=100).mean().dropna(),height=240,x_label='Bölüm',y_label='Son 100 bölüm ödülü')
            except Exception as e: st.warning(f'Eğitim grafiği okunamadı: {e}')

    st.subheader('Wellness tahmin modeli — performans')
    path=DATA/'yorgunluk_modeli_v2/model_karsilastirma.csv'
    if path.exists():
        metrics=pd.read_csv(path); ridge=metrics.loc[metrics.model=='Ridge']
        if not ridge.empty:
            r=ridge.iloc[0]; a,b,c=st.columns(3)
            a.metric('MAE',fmt(r.MAE,3)); b.metric('RMSE',fmt(r.RMSE,3)); c.metric('R²',fmt(r.R2,3))
        st.dataframe(metrics[['model','CV_RMSE','MAE','RMSE','R2']].rename(columns={'model':'Model','CV_RMSE':'Çapraz doğrulama RMSE','R2':'R²'}).round(3),hide_index=True)
        st.caption('Ridge Regression çapraz doğrulama RMSE ölçütüne göre seçildi. MAE ve RMSE düşük, R² yüksek olduğunda tahmin performansı daha iyidir. Sonuçlar klinik doğrulama değildir.')
    else: st.info('Yerel Wellness model karşılaştırma CSV dosyası bulunamadı.')

if page=='Ana Sayfa':
    st.markdown('**60 günlük bağımsız simülasyon özeti**')
    a,b,c=st.columns([2,1,1])
    with a:
        st.line_chart(pd.DataFrame({m:t.set_index('gun').CTL for m,t in traces.items()}),height=240,x_label='Gün',y_label='CTL')
    with b:
        st.markdown('**Toplam ödül**'); t=pd.DataFrame({'Algoritma':list(traces),'Ödül':[v.odul.sum() for v in traces.values()]}); st.altair_chart(alt.Chart(t).mark_bar().encode(x=alt.X('Ödül:Q',title='Ödül'),y=alt.Y('Algoritma:N',title=None),color=alt.Color('Algoritma:N',legend=None),tooltip=['Algoritma:N','Ödül:Q']).properties(height=230),use_container_width=True)
    with c:
        st.markdown('**Uygulanan egzersizler**'); t=df.uygulanan.value_counts().rename_axis('Egzersiz').reset_index(name='Gün'); st.altair_chart(alt.Chart(t).mark_bar().encode(x='Gün:Q',y=alt.Y('Egzersiz:N',title=None,axis=alt.Axis(labelLimit=150)),tooltip=['Egzersiz:N','Gün:Q']).properties(height=230),use_container_width=True)
    st.caption('Bu grafikler bağımsız simülasyondur; Wellness katmanının 60 günlük etkisini ölçmez.')
elif page=='60 Günlük Simülasyon': simulation()
elif page=='Model Karşılaştırma': comparison()
