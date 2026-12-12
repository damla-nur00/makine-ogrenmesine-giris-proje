# 03 · Nabız yanıtı modeli (denetimli öğrenme)
# ============================================
#
# Modelin cevapladığı soru: *"Bu kişi şu an bu kadar hareket ediyorsa, ve son dakikalarda bu kadar
# hareket ettiyse, nabzı kaç olur?"*
#
# RL ajanı bir öneri yaptığında (örneğin "30 dakika koşu"), simülatörün bu önerinin kişiyi ne kadar
# yoracağını hesaplaması gerekir. Zincir şöyle:
#
# öneri (30 dk koşu) → adım profili → [NABIZ MODELİ] → dakikalık nabız → TRIMP → ATL / CTL / TSB
#
#
#
#
# 1. Eğitim tablosu: girdiler, hedef ve veri sızıntısı kuralları
# 2. Hedefin seçimi: neden "dinlenik nabzın üstüne çıkış"?
# 3. Katılımcı bazlı ayrım: 14 geliştirme + 2 test kişisi; doğrulama düzeni (7 katlı çapraz
#    doğrulama)
# 4. Model karşılaştırması ve hiperparametre seçimi
# 5. Test sonuçları ve örnek bir gün
# 6. Çapraz doğrulama: test sonucu şansa mı bağlı?
# 7. Ablation deneyleri: hangi bilgi işe yarıyor?
# 8. Sınırlılıklar ve olası sorular


# %%
import sys
sys.stdout.reconfigure(encoding="utf-8")   # Türkçe karakterler için


def goster(tablo):
    """Tabloyu (ya da değeri) ekrana yazdırır."""
    if tablo is None:
        return
    print(tablo.to_string() if hasattr(tablo, "to_string") else tablo)
    print()


import json
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

MAVI, TURUNCU, GRI, GRI_BAR = "#257de0", "#f47230", "#666666", "#c9d6e3"
plt.rcParams.update({
    "figure.dpi": 110, "font.size": 10, "axes.grid": True, "grid.color": "#e6e6e6",
    "axes.edgecolor": "#e6e6e6", "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.axisbelow": True,
    "xtick.color": GRI, "ytick.color": GRI, "axes.labelcolor": GRI,
})

import nabiz_modeli as nm


# 1. Eğitim tablosu
# -----------------
#
# Her satır = bir katılımcının bir dakikası. Yalnızca saatin takılı olduğu, yani nabzın ölçüldüğü
# dakikalar alındı.


# %%
tablo = pd.read_pickle("analiz/dakikalik_tablo.pkl")
print(f"{len(tablo):,} dakika, {tablo['participant_id'].nunique()} katılımcı".replace(",", "."))
goster(tablo.groupby("participant_id").size().rename("dakika sayısı").to_frame().T)


# Girdiler ve hedef
# -----------------
#
# | Grup | Sütun | Açıklama |
# |---|---|---|
# | Hedef | `nabiz` | O dakikanın ortalama nabzı (5–15 saniyede bir yapılan ölçümlerin ortalaması). Model bunun dinlenik nabzın üstündeki kısmını öğreniyor (Bölüm 2). |
# | Hareket | `adim` | Bu dakikanın adım sayısı |
# | | `adim_5dk`, `adim_15dk`, `adim_30dk`, `adim_60dk` | Son 5/15/30/60 dakikanın toplam adımı. Nabız harekete gecikmeli tepki verir ve hareket bitince yavaş düşer; bu sütunlar bu geçmişi taşır. |
# | Egzersiz | `egzersiz_turu` | yok / yürüyüş / koşu / bisiklet / diğer (`exercise.json`'dan) |
# | | `egzersiz_dakikasi` | Egzersizin kaçıncı dakikası (egzersiz yoksa 0) |
# | Bağlam | `uykuda` | O dakika uyku kaydının içinde mi (`sleep.json`'dan) |
# | | `saat`, `hafta_sonu` | Günün saati, hafta sonu mu |
#
# Bilerek kullanılmayan bilgiler (veri sızıntısı)
# -----------------------------------------------
# | Kullanılmayan | Neden |
# |---|---|
# | Kalori | Fitbit kaloriyi ölçmüyor, nabız ve adımdan tahmin ediyor; yani kalori nabız bilgisini kısmen içeriyor. Asıl önemlisi, simülatörde bir öneri yapılırken o seansın kalorisi henüz bilinmiyor: seans yapılmadı, Fitbit kaloriyi ancak nabzı ölçtükten sonra hesaplıyor. Model yalnızca karar anında bilinen bilgileri girdi olarak alabilir. |
# | Önceki dakikaların nabzı | Model "nabız bir önceki dakikaya yakındır" ezberini öğrenirdi (R² ≈ 0,95 çıkardı). Ama simülatörde gelecekteki nabzı bilmiyoruz; elimizde yalnızca önerilen aktivite var. |
#
# Kural: Girdi olarak yalnızca simülatörün de bilebileceği şeyleri kullanıyoruz: ne kadar hareket
# edildiği, hangi egzersiz, günün hangi saati.


# Eksik adım kayıtları
# --------------------
# Bazı dakikalarda nabız ölçülmüş ama adım kaydı yok. Bu dakikalarda adım = 0 kabul edildi, çünkü
# nabız 0 adımlı dakikalardan bile düşük ve çoğu gece: kişi uyuyor ya da dinleniyor (kanıtı notebook
# 01, Bölüm 4). Aşağıdaki tablo aynı kontrolü her katılımcı için gösteriyor:


# %%
import yuk_analizi as ya
from pathlib import Path
satir = []
for pid in [f"p{i:02d}" for i in range(1, 17)]:          # bütün katılımcılar
    s = pd.DataFrame(json.load(open(f"{pid}/fitbit/steps.json"))).drop_duplicates("dateTime")
    adim = pd.Series(pd.to_numeric(s["value"]).values, index=pd.to_datetime(s["dateTime"]))
    nabiz = ya.minute_hr(Path(pid) / "fitbit")
    kayit_yok = nabiz[~nabiz.index.isin(adim.index)]
    satir.append({"katılımcı": pid,
                  "adım kaydı YOK dakika oranı %": round(len(kayit_yok) / len(nabiz) * 100),
                  "nabız ort. – adım kaydı YOK": round(kayit_yok.mean(), 1),
                  "nabız ort. – adım = 0": round(nabiz[nabiz.index.isin(adim[adim == 0].index)].mean(), 1),
                  "nabız ort. – adım > 0": round(nabiz[nabiz.index.isin(adim[adim > 0].index)].mean(), 1),
                  "kayıt yok dakikaların gece (22–06) oranı %": round(((kayit_yok.index.hour >= 22) | (kayit_yok.index.hour < 6)).mean() * 100)})
goster(pd.DataFrame(satir))


# Yorum:
# - p12 dışındaki herkeste adım kaydı olmayan dakikalarda nabız, adım = 0 dakikalarından daha düşük
#   (p01'de ~3, diğerlerinde ~12–18 atım). Bu dakikaları atsaydık model uyku ve dinlenmeyi neredeyse
#   hiç görmeyecekti.
# - p01'de neredeyse hiç kayıtsız dakika yok; diğer 15 kişide dakikaların %25–60'ında adım kaydı
#   yok.
#
# İstisna: p12. p12'de adım kaydı olmayan dakikaların nabzı daha yüksek (86'ya karşı 77). Veri
# temizliğinde bunun iki nedenini bulduk:
# - Şüpheli gece ölçümleri: p12 saati gece genelde takmamış (notebook 01, Bölüm 10), ama 22 gecede
#   takmış. Bunların 21'inde 00–06 arası, hareket ve uyku kaydı olmadan nabız ~100. Bu gecelerin
#   anketi doldurulan 11'inde p12 5–7 saat uyuduğunu bildirmiş. Uyuyan birinde 6 saat ~100 nabız
#   beklenmez; bu ölçümler büyük ihtimalle hatalı. Fitbit'in ölçüm güven değeri de p12'de bütün
#   kişilerden düşük: ölçümlerin yalnızca %2'si en yüksek güvende, diğer kişilerde %26–40.
# - Adım kaybı: 29 Aralık'tan başlayan ~2,8 günlük (4.044 dakika) aralıkta adım ve mesafe kaydı yok,
#   ama nabız ölçülmüş ve 152'ye kadar çıkıyor. Kişi hareket etmiş, ama adımlar kaydedilmemiş.
#
# Bu iki bölümde "adım = 0" varsayımı ve gece nabızları her dakika için doğru değil. Bunları
# eğitimden çıkarmanın modeli iyileştirip iyileştirmediği aşağıda ölçülüyor.


# Veri temizliği kontrolü: p12'nin şüpheli dakikaları çıkarılmalı mı?
# -------------------------------------------------------------------
#
# p12 test kişisi değil, 14 geliştirme kişisinden biri; yani ~108 bin dakikası modelin eğitiminde.
# Şüpheli dakikalar modele yanlış bir şey öğretebilir, örneğin "hareket yokken nabız 100 olabilir".
# Bu dakikaları eğitimden çıkarmanın modeli iyileştirip iyileştirmediğini ölçtük. Üç sürümü
# karşılaştırdık:
#
# | Sürüm | Eğitim verisi |
# |---|---|
# | p12 ile (mevcut) | p12'nin bütün dakikaları eğitimde |
# | p12 hiç yok | p12 eğitimden tamamen çıkarıldı |
# | p12 var, şüpheli dakikalar çıkarılmış | p12 kaldı; yalnızca gece 00–06 arası adım kaydı olmayan dakikalar ve 2,8 günlük boşluk çıkarıldı (~108 bin dakikanın ~10,7 bini) |
#
# Nasıl ölçtük?
# - p12 ve test kişileri (p07, p16) dışındaki 13 kişide katılımcı bazlı 7 katlı çapraz doğrulama
#   yapıldı. Katlar Bölüm 3'teki katların aynısı; p12'nin katında yalnızca p04 ölçülüyor.
# - Her katta model üç sürümün eğitim verisiyle ayrı ayrı eğitildi ve aynı kişilerde ölçüldü.
#   Sürümler arasındaki tek fark eğitimde p12'nin ne kadarının olduğu.
# - Test kişilerine bakılmadı. Bu bir seçim sorusu; test kişileri yalnızca en sondaki ölçüm için
#   (Bölüm 3).
# - Model: Random Forest, ayarları Bölüm 4'teki gibi.
#  Sonuçlar `analiz/p12_deneme_cv.csv` dosyasından okunuyor. Dosya yoksa aşağıdaki hücre hesabı
#  yeniden yapar.*


# %%
import os
from sklearn.metrics import mean_absolute_error as mae
from sklearn.model_selection import GroupKFold
P12_DOSYA = "analiz/p12_deneme_cv.csv"
SURUMLER = ["p12 ile (mevcut)", "p12 hiç yok", "p12 var, şüpheli dakikalar çıkarılmış"]

if os.path.exists(P12_DOSYA):
    p12_deneme = pd.read_csv(P12_DOSYA)
else:
    t = tablo.dropna(subset=["ATL_onceki", "CTL_onceki"])
    bilgi_ = json.load(open("modeller/nabiz_modeli_bilgi.json"))["ayrim"]
    k13 = np.array(sorted(k for k in bilgi_["egitim"] + bilgi_["dogrulama"] if k != "p12"))
    H = list(nm.HAREKET_BAGLAM); nm.kullan(H)
    p12 = t[t["participant_id"] == "p12"]
    s = pd.DataFrame(json.load(open("p12/fitbit/steps.json"))).drop_duplicates("dateTime")
    gece_kayitsiz = (p12["zaman"].dt.hour < 6) & ~p12["zaman"].isin(set(pd.to_datetime(s["dateTime"])))
    bosluk = (p12["zaman"] >= "2019-12-29 09:44") & (p12["zaman"] < "2020-01-01 09:08")
    ek = {SURUMLER[0]: p12, SURUMLER[1]: p12.iloc[:0], SURUMLER[2]: p12[~(gece_kayitsiz | bosluk)]}
    satirlar = []
    gel = t[t["participant_id"].isin(list(k13) + ["p12"])]          # 14 geliştirme kişisi
    for _, (tr, te) in nm.katlar(gel):                                 # Bölüm 3'teki 7 kat; p12 ölçümden çıkarılıyor
        egit_k = [k for k in np.unique(gel["participant_id"].iloc[tr]) if k != "p12"]
        olcum_k = [k for k in np.unique(gel["participant_id"].iloc[te]) if k != "p12"]
        egit = t[t["participant_id"].isin(egit_k)]
        de = t[t["participant_id"].isin(olcum_k)]
        y = nm.egitim_hedefi(de).to_numpy(); egz = (de["egzersiz_turu"] != "yok").to_numpy(); kim = de["participant_id"].to_numpy()
        for surum in SURUMLER:
            orn = pd.concat([egit, ek[surum]]).sample(n=400_000, random_state=42)
            p = nm.rf_pipeline(100, 0.5).fit(orn[H], nm.egitim_hedefi(orn)).predict(de[H])
            for k in olcum_k:
                m = kim == k
                satirlar.append({"kişi": k, "sürüm": surum, "MAE": mae(y[m], p[m]), "MAE egzersiz": mae(y[m & egz], p[m & egz])})
    p12_deneme = pd.DataFrame(satirlar)
    p12_deneme.to_csv(P12_DOSYA, index=False)

ozet_p12 = p12_deneme.groupby("sürüm")[["MAE", "MAE egzersiz"]].mean().reindex(SURUMLER)
ozet_p12["fark (tümü)"] = ozet_p12["MAE"] - ozet_p12.loc[SURUMLER[0], "MAE"]
ozet_p12["fark (egzersiz)"] = ozet_p12["MAE egzersiz"] - ozet_p12.loc[SURUMLER[0], "MAE egzersiz"]
ozet_p12.columns = ["MAE (tümü)", "MAE (egzersiz)", "fark (tümü)", "fark (egzersiz)"]
ozet_p12.index.name = "Random Forest, 13 kişi, 7 katlı CV"
goster(ozet_p12.round(2))


# %%
# Kişi kişi: genel hata (MAE, atım/dk) ve mevcut modele göre fark
kisi_p12 = p12_deneme.pivot_table(index="kişi", columns="sürüm", values="MAE")[SURUMLER]
kisi_p12.columns = ["p12 ile (mevcut)", "p12 hiç yok", "şüpheliler çıkarılmış"]
kisi_p12["fark: hiç yok"] = kisi_p12["p12 hiç yok"] - kisi_p12["p12 ile (mevcut)"]
kisi_p12["fark: şüpheliler çıkarılmış"] = kisi_p12["şüpheliler çıkarılmış"] - kisi_p12["p12 ile (mevcut)"]
goster(kisi_p12.round(2))


# - Etki çok küçük. p12'yi tamamen çıkarmak genel hatayı ~0,09 atım, yalnızca şüpheli dakikaları
#   çıkarmak ~0,07 atım düşürüyor (~%1).
# - Kazancın çoğu şüpheli dakikalardan geliyor. p12'nin yalnızca ~%10'unu çıkarmak, tamamını
#   çıkarmanın kazancının çoğunu veriyor. Yani sorun p12'nin kendisi değil, o hatalı dakikalar.
# - İyileşme birkaç kişide toplanıyor: p03, p05 ve p13'te ~0,2–0,4 atım. Diğer 10 kişide fark çok
#   küçük (en fazla ~0,1).
# - Egzersiz sırasında değişiklik yok denecek kadar az (12,11 → 12,10 / 12,06). Simülatör için
#   önemli olan bu dakikalar, çünkü yük (TRIMP) neredeyse tamamen oradan geliyor.
# - Ridge'de etki daha da küçük: p12'yi tamamen çıkarmak genel hatayı −0,03 değiştiriyor, egzersiz
#   sırasında +0,14, yani daha kötü.
#
#  Bütün veri eğitimde tutuldu. Şüpheli dakikaları çıkarmak hatayı yalnızca ~%1 azaltıyor; egzersiz
#  dakikalarında fark yok denecek kadar az ve simülatörün ürettiği yük (TRIMP) neredeyse tamamen bu
#  dakikalardan geliyor. Bir kişinin verisini elle ayıklamak, bu kadar küçük bir kazanç için seçim
#  yanlılığı riski taşıyor.


# 2. Hedefin seçimi: "dinlenik nabzın üstüne çıkış"
# -------------------------------------------------
#
# İlk denemede hedef doğrudan nabız idi ve girdilere kişi bilgileri (yaş, cinsiyet, maks. nabız,
# dinlenik nabız) de eklenmişti. Sorun şuydu: eğitimde yalnızca 12 kişi var. Random Forest bu
# bilgileri hareketin etkisini öğrenmek için değil, kişiyi tanımak için kullandı ("yaşı 23 ve maks.
# nabzı 199 olan kişi = p16"). Bu yüzden gördüğü kişilerde iyi, yeni kişilerde belirgin kötü sonuç
# verdi.
#
# Çözüm: Model, nabzın kişinin dinlenik nabzının ne kadar üstüne çıktığını öğrenir:
#
# $$\text{hedef} = \text{nabız} - \text{dinlenik nabız} \qquad\qquad \text{tahmin edilen nabız} =
# \text{model çıktısı} + \text{dinlenik nabız}$$
#
# Böylece:
# - Model kişiyi değil, hareketin etkisini öğrenir. "500 adımlık 5 dakika nabzı ~X atım yükseltir."
# - Kişiselleştirme dinlenik nabız üzerinden gelir. Dinlenik nabzı 47 olan biriyle 68 olan birinin
#   tahmini farklı olur.
# - Simülatörde kullanımı kolay. Kullanıcı profili için yalnızca dinlenik nabız yeterli.
#
# Dört farklı versiyonun ayrıntılı karşılaştırması ("ezber testi") 03b notebook'unda: seçilen
# versiyon yeni kişilerde en iyiye çok yakın (fark 0,06 atım) ve gördüğü/görmediği kişiler
# arasındaki fark en küçük. Bölüm 7'deki deney B de kişi bilgisini geri eklemenin yalnızca küçük ve
# tutarsız bir kazanç getirdiğini gösteriyor.


# 3. Katılımcı bazlı ayrım (künye 5.2)
# ------------------------------------
#
# Aynı kişinin verisi hem eğitimde hem testte olamaz. Olsaydı model o kişiyi "tanır" ve sonuç
# olduğundan iyi görünürdü. Bu yüzden veri kişi bazında ayrıldı:
# - Test (2 kişi): Rastgele seçildi (`seed = 42`). Hiçbir eğitimde ve hiçbir seçimde kullanılmıyor;
#   yalnızca en sonda, son modelle bir kez ölçülüyor (Bölüm 5).
# - Geliştirme (14 kişi): Model karşılaştırması, hiperparametre seçimi ve girdi denemeleri bu 14
#   kişide 7 katlı çapraz doğrulamayla yapılıyor: her katta model 12 kişiyle eğitilip kalan 2 kişide
#   ölçülüyor, böylece her kişi bir kez "yeni kişi" oluyor. Son model bu 14 kişinin hepsiyle
#   eğitiliyor.
#
# Künye 12 / 2 / 2 ayrımı öngörüyordu (12 eğitim, 2 doğrulama, 2 test). Test kümesi künyedeki gibi 2
# kişi; ama seçimler 2 kişilik tek bir doğrulama kümesiyle değil, 7 katlı çapraz doğrulamayla
# yapıldı. Nedeni aşağıdaki karşılaştırmada.


# %%
bilgi = json.load(open("modeller/nabiz_modeli_bilgi.json"))
gelistirme_kisileri = sorted(bilgi["ayrim"]["egitim"] + bilgi["ayrim"]["dogrulama"])
ayrim = pd.DataFrame([
    {"küme": "geliştirme", "katılımcılar": ", ".join(gelistirme_kisileri),
     "kullanım": "Model, ayar ve girdi seçimi (7 katlı çapraz doğrulama); son model bu 14 kişiyle eğitilir"},
    {"küme": "test", "katılımcılar": ", ".join(bilgi["ayrim"]["test"]), "kullanım": "Yalnızca en sonda, son modelle bir kez"},
])
ayrim["kişi"] = [len(gelistirme_kisileri), len(bilgi["ayrim"]["test"])]
ayrim["dakika"] = [tablo["participant_id"].isin(k).sum() for k in (gelistirme_kisileri, bilgi["ayrim"]["test"])]
with pd.option_context("display.max_colwidth", 120):
    goster(ayrim)


# Hangi doğrulama düzeni? 12-2-2 mi, 7 katlı mı?
# ----------------------------------------------
# Seçim (hangi model, hangi ayar, hangi girdiler) için üç düzeni aynı adaylarla karşılaştırdık.
# Hepsinde yalnızca 14 geliştirme kişisi var; test kişileri (p07, p16) hiçbir yerde kullanılmadı.
#
# | Düzen | Eğitim | Ölçüm | Kaç eğitim? |
# |---|---|---|---|
# | 12-2-2 (künyedeki) | 12 kişi | sabit 2 kişi (p11, p12) | 1 |
# | 7 katlı | 12 kişi | her katta 2 kişi; her kişi bir kez | 7 |
# | 14 katlı | 13 kişi | her katta 1 kişi; her kişi bir kez | 14 |
#
# Adaylar: 7 model (Bölüm 4), 3 Random Forest ayarı, 3 Ridge `alpha` değeri ve girdi denemeleri B–E
# (Bölüm 7). Her kişinin hatası ayrı hesaplanıp kişilerin ortalaması alındı.
#
# Son satır, kararın kişilere ne kadar bağlı olduğunu gösteriyor: 7 katlının her katı aslında bir
# 12-2-2 bölünmesi; "o kat tek başına doğrulama kümesi olsaydı hangi model seçilirdi?" sorusunun
# cevabı.
#
# *(Sonuçlar `analiz/nabiz_dogrulama_duzeni.csv` dosyasından okunuyor; dosya `python
#  dogrulama_duzeni.py` ile üretilir, ~1,5 saat sürer.)*


# %%
duzen = pd.read_csv("analiz/nabiz_dogrulama_duzeni.csv")      # python dogrulama_duzeni.py ile üretilir (~1,5 saat)
DUZENLER = ["12-2-2 (p11, p12)", "7 katlı", "14 katlı"]
RF_AYAR = {"Random Forest": "leaf 100, mf 0,5", "RF leaf=20, mf=0.5": "leaf 20, mf 0,5", "RF leaf=100, mf=1.0": "leaf 100, mf 1,0"}
RIDGE_ALPHA = {"Ridge": "0,1", "Ridge alpha=10": "10", "Ridge alpha=1000": "1000"}
ADLAR = {"Yapay sinir ağı (MLP)": "MLP", "HistGradientBoosting": "HistGB", "Random Forest": "RF", "KNN (k=50)": "KNN"}
kisa = lambda m: ADLAR.get(m, m)

def ort(x, olcut="MAE"):
    return x.groupby("aday")[olcut].mean()      # önce kişi kişi hata, sonra kişilerin ortalaması

karar = {}
for z in DUZENLER:
    x = duzen[duzen["düzen"] == z]
    mo = x[x["grup"] == "model"]
    r = {"değerlendirilen kişi": x["kişi"].nunique(),
         "eğitimdeki kişi": {"12-2-2 (p11, p12)": 12, "7 katlı": 12, "14 katlı": 13}[z],
         "eğitim sayısı (her aday için)": x["kat"].nunique(),
         "en iyi model: tümü": kisa(ort(mo).idxmin()),
         "en iyi model: egzersiz": kisa(ort(mo, "MAE egzersiz").idxmin()),
         "RF'nin sırası: tümü / egzersiz (7 model)": f"{int(ort(mo).rank()['Random Forest'])}. / {int(ort(mo, 'MAE egzersiz').rank()['Random Forest'])}.",
         "Ridge'in sırası: tümü (7 model)": f"{int(ort(mo).rank()['Ridge'])}.",
         "en iyi RF ayarı": RF_AYAR[ort(x[x['aday'].isin(RF_AYAR)]).idxmin()],
         "en iyi Ridge alpha": RIDGE_ALPHA[ort(x[x['aday'].isin(RIDGE_ALPHA)]).idxmin()]}
    A, Ae = ort(mo)["Random Forest"], ort(mo, "MAE egzersiz")["Random Forest"]
    for k, ad in (("B)", "B) + kişi bilgisi"), ("C)", "C) + ATL/CTL"), ("D)", "D) yalnızca anlık adım"), ("E)", "E) egzersiz bilgisi yok")):
        v = x[x["aday"] == "RF " + k]
        r[f"{ad}: A'ya göre fark (tümü / egz.)"] = f"{v['MAE'].mean() - A:+.2f} / {v['MAE egzersiz'].mean() - Ae:+.2f}"
    kazanan = mo.groupby(["kat", "aday"])["MAE"].mean().unstack().idxmin(axis=1).map(kisa).value_counts()
    r["tek bir kat doğrulama olsaydı seçilecek model"] = ", ".join(f"{m} ({n})" for m, n in kazanan.items())
    karar[z] = r
karar = pd.DataFrame(karar)
karar.columns.name = "düzen"
with pd.option_context("display.max_colwidth", 70, "display.width", 250):
    goster(karar)


# Okuma:
# - 12-2-2 güvenilmez. Yalnızca 2 kişiye bakıyor ve diğer düzenlerden çok farklı kararlar veriyor:
#   genel olarak en iyi model Ridge (diğer iki düzende 7 modelin en kötüsü), egzersizde en iyi model
#   MLP; girdi denemesi C'yi (ATL/CTL) de faydalı gösteriyor. Nedeni büyük ölçüde p12: Ridge, RF'den
#   yalnızca p12'de daha iyi (Bölüm 4), ve doğrulama kümesinin yarısı p12.
# - Karar, doğrulamaya hangi iki kişinin düştüğüne bağlı. 7 katlının katlarından her biri tek başına
#   doğrulama kümesi olsaydı 4 farklı model seçilirdi (son satır).
# - 7 katlı ve 14 katlı aynı kararları veriyor: model, ayarlar ve girdi denemelerinin hepsinde yön
#   aynı; kişi bazında Random Forest hataları ortalamada ~0,01 atım farklı. 7 katlı bunu yarı
#   maliyetle yapıyor.
#
# Karar: Bütün seçimler 14 geliştirme kişisinde 7 katlı çapraz doğrulamayla yapıldı; 2 test kişisi
# yalnızca en sonda kullanıldı.
#
# *Not:* İki düzende de Ridge için `alpha = 1000` çok az daha iyi görünüyor (≤ 0,01 atım). Fark
#  ihmal edilebilir ve Ridge simülatörde kullanılmadığı için `alpha = 0,1`'de bırakıldı (Bölüm 4).


# 4. Modeller ve hiperparametre seçimi
# ------------------------------------
#
# | Model | Rolü | Nasıl çalışır |
# |---|---|---|
# | Eğitim ortalaması | Naif baseline | Her dakika için eğitimdeki ortalama nabzı söyler. Modeller bunu geçemiyorsa hiçbir şey öğrenmemiş demektir. |
# | Ridge | Doğrusal baseline (künye 4.2) | Girdilerin ağırlıklı toplamı. Basit ve yorumlanabilir. |
# | Random Forest | Ana model (künye 4.2) | Yüzlerce karar ağacının ortalaması. Doğrusal olmayan ilişkileri yakalar (örneğin koşuda nabzın bir yerden sonra artmayı bırakması). |
#
# Künyede Ridge ve Random Forest var. Son modeli seçmeden ve teste geçmeden önce bu ikisini başka
# algoritmalarla da karşılaştırdık.


# Model karşılaştırması: 7 aday, 14 kişi
# --------------------------------------
# Soru: Random Forest'tan daha iyi bir model var mı? Son modeli seçmeden önce 7 algoritmayı aynı
# koşullarda karşılaştırdık:
# - Kişiler: Test kişileri (p07, p16) hariç 14 kişi; test kişilerine yalnızca en sonda, seçilen son
#   modelle bakılıyor (Bölüm 5).
# - Düzen: 7 katlı çapraz doğrulama. Her katta model 12 kişiyle eğitilip kalan 2 kişide ölçülüyor;
#   her kişi bir kez "yeni kişi" oluyor.
# - Girdiler ve hedef hepsinde aynı (10 girdi, hedef = nabız − dinlenik nabız).
#
# | Model | Ne tür bir model? | Eğitim verisi |
# |---|---|---|
# | Ridge | Doğrusal model (künye) | bütün veri |
# | Random Forest | Çok sayıda karar ağacının ortalaması (künye) | 400 bin dakika |
# | Extra Trees | Random Forest'a benzer, ağaçlar daha rastgele bölünüyor | 400 bin dakika |
# | HistGradientBoosting | Ağaçlar sırayla, bir öncekinin hatasını düzelterek kuruluyor | bütün veri |
# | LightGBM | Gradient boosting'in hızlı bir uygulaması (03b, Deneme 3 ile aynı ayar) | bütün veri |
# | Yapay sinir ağı (MLP) | İki gizli katman (64, 32 nöron) | 400 bin dakika |
# | KNN (k = 50) | En benzer 50 dakikanın ortalaması | 100 bin dakika (çok yavaş olduğu için) |
#
# Random Forest burada aşağıda seçilen ayarla (`min_samples_leaf = 100, max_features = 0,5`)
# kullanıldı; diğer modellerde yaygın, makul ayarlar kullanıldı.
#
# İki ölçüt: ortalama hata (MAE, tümü) ve egzersiz sırasındaki hata. İkincisi simülatör için daha
# önemli, çünkü yük (TRIMP) neredeyse tamamen egzersiz dakikalarından geliyor.
#
# *(Sonuç `analiz/nabiz_model_karsilastirma_cv.csv` dosyasından okunuyor; dosya yoksa hesap ~40
#  dakika sürer.)*


# %%
import os
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error as mae
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor
MK_DOSYA = "analiz/nabiz_model_karsilastirma_cv.csv"

def boru(model, olcek):
    return Pipeline([("on_isleme", nm.on_isleme(StandardScaler() if olcek else "passthrough")), ("model", model)])

def lightgbm_tahmin(a, b):
    X, Xd = a[nm.GIRDILER].copy(), b[nm.GIRDILER].copy()
    X["egzersiz_turu"] = X["egzersiz_turu"].astype(str).astype("category")
    Xd["egzersiz_turu"] = pd.Categorical(Xd["egzersiz_turu"].astype(str), categories=X["egzersiz_turu"].cat.categories)
    m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=200, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, objective="l1", random_state=nm.SEED, verbose=-1)
    return m.fit(X, nm.egitim_hedefi(a)).predict(Xd) + b["dinlenik_nabiz"].to_numpy()

ADAYLAR = {   # ad: (eğitim verisi, model)
    "Ridge": ("tümü", lambda: nm.ridge_pipeline(0.1)),
    "Random Forest": (400_000, lambda: nm.rf_pipeline(100, 0.5)),
    "Extra Trees": (400_000, lambda: boru(ExtraTreesRegressor(n_estimators=100, min_samples_leaf=100, max_features=0.5,
                                                              n_jobs=-1, random_state=nm.SEED), False)),
    "HistGradientBoosting": ("tümü", lambda: boru(HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1,
                                                                                min_samples_leaf=200, random_state=nm.SEED), False)),
    "LightGBM": ("tümü", None),
    "Yapay sinir ağı (MLP)": (400_000, lambda: boru(MLPRegressor(hidden_layer_sizes=(64, 32), early_stopping=True,
                                                                 max_iter=50, random_state=nm.SEED), True)),
    "KNN (k=50)": (100_000, lambda: boru(KNeighborsRegressor(n_neighbors=50, n_jobs=-1), True)),
}

if os.path.exists(MK_DOSYA):
    mk = pd.read_csv(MK_DOSYA)
else:
    t = tablo.dropna(subset=["ATL_onceki", "CTL_onceki"])
    t = t[~t["participant_id"].isin(["p07", "p16"])]          # test kişileri hiç kullanılmıyor
    nm.kullan(list(nm.HAREKET_BAGLAM))
    satirlar = []
    for kat, (tr, te) in enumerate(GroupKFold(7).split(t, groups=t["participant_id"]), 1):
        a, b = t.iloc[tr], t.iloc[te]
        egz = (b["egzersiz_turu"] != "yok").to_numpy()
        for ad, (n, yap) in ADAYLAR.items():
            veri = a if n == "tümü" else a.sample(n=n, random_state=nm.SEED)
            p = (lightgbm_tahmin(veri, b) if ad == "LightGBM"
                 else nm.tahmin_et(yap().fit(veri[nm.GIRDILER], nm.egitim_hedefi(veri)), b))
            for kisi in b["participant_id"].unique():
                s = (b["participant_id"] == kisi).to_numpy()
                satirlar.append({"kat": kat, "kişi": kisi, "model": ad, "MAE": mae(b["nabiz"][s], p[s]),
                                 "MAE egzersiz": mae(b["nabiz"][s & egz], p[s & egz])})
    mk = pd.DataFrame(satirlar)
    mk.to_csv(MK_DOSYA, index=False)

ozet_mk = mk.groupby("model")[["MAE", "MAE egzersiz"]].mean()
for olcut, sutun in (("MAE", "en iyi olduğu kat: tümü"), ("MAE egzersiz", "en iyi olduğu kat: egzersiz")):
    kazanan = mk.groupby(["kat", "model"])[olcut].mean().unstack().idxmin(axis=1).value_counts()
    ozet_mk[sutun] = [int(kazanan.get(m, 0)) for m in ozet_mk.index]
ozet_mk.columns = ["MAE (tümü)", "MAE (egzersiz)", "en iyi olduğu kat: tümü (7'de)", "en iyi olduğu kat: egzersiz (7'de)"]
ozet_mk.index.name = "model (14 kişi, 7 katlı CV)"
goster(ozet_mk.sort_values("MAE (tümü)").round(2))


# %%
# Kişi kişi, Random Forest'a göre fark (atım/dk; negatif = o model RF'den iyi)
SIRA_MK = ozet_mk.sort_values("MAE (tümü)").index
for olcut, baslik in (("MAE", "Tümü"), ("MAE egzersiz", "Egzersiz sırasında")):
    pv = mk.pivot_table(index="kişi", columns="model", values=olcut)[SIRA_MK]
    fark = pv.sub(pv["Random Forest"], axis=0).drop(columns="Random Forest")
    print(f"{baslik}: RF'den 0,1 atımdan fazla iyi / kötü olduğu kişi sayısı  ->  " +
          ", ".join(f"{m}: {int((fark[m] < -0.1).sum())}/{int((fark[m] > 0.1).sum())}" for m in fark.columns))
goster(fark.round(2).rename_axis("egzersiz sırasında, RF'ye göre fark", axis=1))


# Okuma:
# - İlk beş model neredeyse aynı (MAE 7,24–7,34; en iyiyle Random Forest arasındaki fark ~0,1 atım,
#   yani ~%1). Kişiler arasındaki fark ise ~1,2 atım. Hatayı belirleyen şey algoritma değil, kişi.
#   03b'de de aynı sonuca varmıştık: kalan hata büyük olasılıkla adım verisinde olmayan bilgiden
#   geliyor.
# - LightGBM genel olarak biraz daha iyi, ama egzersiz sırasında daha kötü (12,16'ya karşı 11,96);
#   egzersiz dakikalarında 14 kişinin 9'unda RF'den kötü. 03b'deki Deneme 3 ile aynı sonuç.
# - Random Forest egzersiz sırasında en düşük hatayı veriyor ve 7 katın 3'ünde bu ölçütte en iyi.
# - Ridge ve KNN belirgin şekilde geride. Ridge en çok egzersizde zorlanıyor (14,0): nabzın harekete
#   tepkisi doğrusal değil.
#
# Son model: Random Forest. Gerekçeler:
# 1. Simülatör için en önemli ölçütte, egzersiz sırasındaki hatada, en iyisi.
# 2. Genel hatada en iyiye çok yakın (fark ~0,1 atım).
# 3. Künyede yazan model (4.2), hızlı eğitiliyor ve anlatması kolay.
#
# Ridge, doğrusal karşılaştırma modeli olarak yanında tutuluyor. Aşağıda iki modelin ayarları
# seçiliyor; seçilen son model en sonda bir kez test kümesinde ölçülüyor (Bölüm 5).


# Hiperparametre seçimi
# ---------------------
# Hiperparametreler de 14 geliştirme kişisinde 7 katlı çapraz doğrulamayla seçildi (Bölüm 3); test
# kişileri kullanılmadı. Aşağıdaki değerler her kişinin hatasının 14 kişi üzerinden ortalaması.
# Random Forest hızlı eğitilsin diye 400 bin satırlık rastgele bir örneklemle eğitildi (2 milyon
# satırın tamamı sonucu belirgin değiştirmiyor, eğitimi ise çok yavaşlatıyor).


# %%
hp = pd.read_csv("analiz/nabiz_hiperparametre_cv.csv")     # nabiz_modeli.py egit ile üretilir
kat_mae = hp.groupby(["kat", "model", "ayar"])["MAE"].mean()
kazanan = kat_mae.groupby("kat").idxmin().map(lambda x: (x[1], x[2])).value_counts()
ozet_hp = hp.groupby(["model", "ayar"])[["MAE", "MAE egzersiz"]].mean()
ozet_hp["en iyi olduğu kat (7'de)"] = [kazanan.get(i, 0) for i in ozet_hp.index]
ozet_hp.columns = ["MAE (tümü)", "MAE (egzersiz)", "en iyi olduğu kat (7'de)"]
goster(ozet_hp.sort_values("MAE (tümü)").round(2))


# Metrikler (künye 7.1):
# - MAE (ortalama mutlak hata): Tahmin ortalamada kaç atım/dk yanılıyor. En kolay yorumlanan metrik.
# - RMSE: MAE'ye benzer, ama büyük hataları daha çok cezalandırır.
# - R²: Nabızdaki değişimin ne kadarının açıklandığı. 1 = mükemmel, 0 = ortalamayı söylemekten iyi
#   değil.
#
#
# Seçilen ayarlar: Random Forest `min_samples_leaf = 100, max_features = 0,5`; Ridge `alpha = 0,1`.
# Ridge'de üç `alpha` değeri pratikte aynı sonucu veriyor (fark ≤ 0,01 atım; 1000 çok az önde). 10
# girdiye karşı milyonlarca satır olduğu için düzenlileştirmenin etkisi yok; Ridge simülatörde
# kullanılmadığı için 0,1'de bırakıldı.


# %%
# Kişi kişi MAE (atım/dk): üç Random Forest ayarı ve Ridge
kisi_hp = hp.pivot_table(index="kişi", columns="ayar", values="MAE")
kisi_hp = kisi_hp[["min_samples_leaf=100, max_features=0.5", "min_samples_leaf=20, max_features=0.5",
                   "min_samples_leaf=100, max_features=1.0", "alpha=0.1"]]
kisi_hp.columns = ["RF seçilen (leaf 100, mf 0,5)", "RF leaf 20, mf 0,5", "RF leaf 100, mf 1,0", "Ridge (alpha 0,1)"]
kisi_hp["Ridge − RF seçilen"] = kisi_hp["Ridge (alpha 0,1)"] - kisi_hp["RF seçilen (leaf 100, mf 0,5)"]
p12siz = kisi_hp.drop(index="p12")[["RF seçilen (leaf 100, mf 0,5)", "Ridge (alpha 0,1)"]].mean()
print(f"p12 hariç 13 kişinin ortalaması: Random Forest {p12siz.iloc[0]:.2f}, Ridge {p12siz.iloc[1]:.2f}")
goster(kisi_hp.round(2))


# Okuma:
# - Seçilen Random Forest ayarı 14 kişinin hepsinde en iyi RF ayarı (`min_samples_leaf = 100,
#   max_features = 0,5`).
# - RF ayarları arasındaki fark küçük (~0,04–0,05 atım; hiçbir kişide 0,1 atımı geçmiyor). Random
#   Forest bu ayarlara pek duyarlı değil.
# - Random Forest, Ridge'den iyi: 7 katın 6'sında kazanıyor, egzersiz sırasında fark daha da büyük
#   (~12,0'a karşı ~14,0).
# - Ridge'in RF'den iyi olduğu tek kişi p12 (son sütun yalnızca orada negatif). p12'nin şüpheli
#   dakikaları (gece ~100 nabız, Bölüm 1) RF'yi Ridge'den daha çok yanıltıyor. 12-2-2 düzeninde
#   doğrulama kümesinin yarısı p12 olduğu için orada Ridge en iyi görünüyordu (Bölüm 3).


# 5. Test sonuçları
# -----------------
#
# Seçilen model ve ayarlarla modeller 14 geliştirme kişisinin verisiyle eğitildi ve test kümesinde
# (p07, p16; modelin hiç görmediği iki kişi) değerlendirildi.


# Doğruluk nasıl kontrol ediliyor?
# --------------------------------
# Veride her dakikanın gerçek nabzı var: Fitbit'in 5–15 saniyede bir ölçtüğü nabızların dakika
# ortalaması. Gerçek artış basit bir çıkarma:
#
# `gerçek artış = o dakikanın gerçek nabzı − kişinin dinlenik nabzı`
#
# Kontrol bu gerçek değerlerle yapılıyor:
# 1. Model p07 ve p16 hariç kişilerle eğitildi. Bu iki kişinin hiçbir dakikasını görmedi.
# 2. Model, bu iki kişinin 389.341 dakikası için *(Bölüm 3'teki 391.143'ten farkı: her kişinin ilk
#    günü "dünkü yorgunluk" boş olduğu için hesaplardan çıkarıldı)* yalnızca adım ve bağlam
#    bilgisine bakarak nabız tahmin etti.
# 3. Her dakikada tahmin, saatin ölçtüğü gerçek nabızla karşılaştırıldı.
#
# Gerçek bir örnek: p07, 31 Ocak 2020'deki koşu. Koşudan hemen önceki bir dakika ve koşudan üç
# dakika.


# %%
test = pd.read_pickle("analiz/nabiz_test_tahminleri.pkl")
g = test[(test["participant_id"] == "p07") & (test["zaman"] >= "2020-01-31")]
bas = int(np.flatnonzero(g["egzersiz_turu"].to_numpy() != "yok")[0])   # kosunun ilk dakikasi
ornek = g.iloc[[bas - 3, bas + 1, bas + 13, bas + 37]]
goster(pd.DataFrame({
    "saat": ornek["zaman"].dt.strftime("%H:%M").to_numpy(),
    "egzersiz": ornek["egzersiz_turu"].astype(str).replace({"yok": "koşu öncesi", "kosu": "koşu"}).to_numpy(),
    "adım/dk": ornek["adim"].to_numpy(),
    "gerçek nabız": ornek["nabiz"].to_numpy(),
    "gerçek artış": (ornek["nabiz"] - ornek["dinlenik_nabiz"]).to_numpy(),
    "model tahmini (nabız)": ornek["tahmin_rf"].to_numpy(),
    "tahmin edilen artış": (ornek["tahmin_rf"] - ornek["dinlenik_nabiz"]).to_numpy(),
    "hata (tahmin − gerçek)": (ornek["tahmin_rf"] - ornek["nabiz"]).to_numpy(),
}).pipe(lambda d: d.astype({k: float for k in d.columns[2:]})).round(1))


# Okuma: p07'nin dinlenik nabzı 58. Koşu sırasında gerçek nabız ~130–140 (dinlenik nabzın ~75–83
# atım üstü). Model ~139–152 tahmin etmiş, yani bu koşuda nabzı ~9–19 atım fazla tahmin etmiş.
# Muhtemelen p07 bu tempoda ortalama bir kişiden daha az zorlanıyor.
#
# MAE, bu farkların (eksi işareti atılarak) bütün test dakikalarındaki ortalaması. Aşağıdaki tabloda
# Random Forest için 6,9 atım: model hiç görmediği iki kişinin nabzını dakika başına ortalama ~7
# atım hatayla tahmin ediyor. Karşılaştırma için, her dakikaya aynı ortalama değeri söyleyen naif
# tahminin hatası 11,4 atım.
#
# *Artış ya da nabız üzerinden ölçmek aynı sonucu veriyor. İkisi arasındaki fark sabit bir sayı
#  (dinlenik nabız) ve bu sayı hata hesabında birbirini götürüyor.*


# %%
sonuc = pd.read_csv("analiz/nabiz_modeli_sonuclari.csv")
genel = sonuc[sonuc["kume"] == "test"][["model", "MAE", "RMSE", "R2"]].set_index("model")
goster(genel)


# Hatayı yüzde ve aralık olarak okumak
# ------------------------------------
# MAE'nin "atım/dk" birimi sezgisel olsa da, iyi mi kötü mü olduğunu anlamak için bağlama ihtiyaç
# var. Test kümesinde nabız ortalaması ~71, aralığı 30–192. Aynı hatayı üç farklı şekilde ifade
# edelim:
# - MAPE (ortalama yüzde hata): Tahmin, gerçek nabzın ortalama yüzde kaçı kadar yanılıyor?
# - ±5 / ±10 atım içinde: Tahminlerin yüzde kaçı gerçeğe bu kadar yakın?


# %%
test = pd.read_pickle("analiz/nabiz_test_tahminleri.pkl")
satirlar = []
for ad, kol in (("Eğitim ortalaması (naif)", "tahmin_ortalama"), ("Ridge", "tahmin_ridge"), ("Random Forest", "tahmin_rf")):
    hata = (test["nabiz"] - test[kol]).abs()
    satirlar.append({"model": ad, "MAE (atım/dk)": round(hata.mean(), 2),
                     "MAPE (%)": round((hata / test["nabiz"]).mean() * 100, 1),
                     "±5 atım içinde (%)": round((hata <= 5).mean() * 100),
                     "±10 atım içinde (%)": round((hata <= 10).mean() * 100),
                     "R²": round(1 - (hata ** 2).sum() / ((test["nabiz"] - test["nabiz"].mean()) ** 2).sum(), 3)})
yuzde = pd.DataFrame(satirlar).set_index("model")
naif_mae = yuzde.loc["Eğitim ortalaması (naif)", "MAE (atım/dk)"]
yuzde["naife göre hata azalması (%)"] = ((1 - yuzde["MAE (atım/dk)"] / naif_mae) * 100).round(0)
print(f"Test kümesinde nabız: ortalama {test['nabiz'].mean():.1f}, standart sapma {test['nabiz'].std():.1f}, "
      f"aralık {test['nabiz'].min():.0f}–{test['nabiz'].max():.0f}")
goster(yuzde)


# Sunumda böyle söylenebilir: *"Random Forest, modelin hiç görmediği kişilerde nabzı ortalama 6,9
# atım/dk (yaklaşık %10) hatayla tahmin ediyor. Tahminlerin %79'u gerçeğe ±10 atım yakın. Her dakika
# için ortalamayı söyleyen naif tahmine göre hata %40 daha az."*
#
# Bu hatanın bir kısmı modelin göremediği etkilerden geliyor (stres, kahve, merdiven, sıcaklık); bir
# kısmı da saatin kendi ölçüm hatası. Simülatör için önemli olan tek tek dakikalar değil, bir
# seansın toplam yükü (TRIMP); dakika hataları seans boyunca kısmen birbirini götürür.


# %%
durumlar = ["test / egzersiz sirasinda", "test / gunluk yasam", "test / uykuda"]
alt = sonuc[sonuc["kume"].isin(durumlar)].copy()
alt["durum"] = alt["kume"].str.replace("test / ", "")
goster(alt.pivot_table(index="durum", columns="model", values="MAE").reindex(
    ["egzersiz sirasinda", "gunluk yasam", "uykuda"])[["Egitim ortalamasi (naif)", "Ridge", "Random Forest"]].round(1))


# Yorum:
# - İki model de naif baseline'ı açıkça geçiyor. MAE 11,4 → Random Forest 6,9 atım/dk; R² 0 → 0,70.
# - Random Forest, Ridge'den iyi. Fark en çok egzersiz sırasında (15,2 → 13,1). Nabız-hareket
#   ilişkisi doğrusal olmadığı için beklenen bir sonuç: koşuda nabız bir noktadan sonra artmayı
#   bırakıyor.
# - Egzersiz sırasında hata daha büyük (~13 atım/dk). Aynı adım sayısında bile nabız kişiden kişiye,
#   havaya ve yokuşa göre değişiyor. Ama naif baseline'ın 54'lük hatasına göre büyük bir iyileşme.
#
# Simülatör için en önemli kısım egzersiz sırasındaki tahmin, çünkü TRIMP'in neredeyse tamamı o
# dakikalardan geliyor.
#
# Örnek bir gün: modelin hiç görmediği bir kişi (p07)
# ---------------------------------------------------


# %%
test = pd.read_pickle("analiz/nabiz_test_tahminleri.pkl")
GUN = "2020-01-31"
g = test[(test["participant_id"] == "p07") & (test["zaman"].dt.strftime("%Y-%m-%d") == GUN)].set_index("zaman")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True, gridspec_kw={"height_ratios": [2.3, 1]})
ax1.plot(g.index, g["nabiz"], color="#b0b0b0", lw=1, label="gerçek nabız")
ax1.plot(g.index, g["tahmin_rf"].rolling(5, center=True, min_periods=1).mean(), color=TURUNCU, lw=2, label="Random Forest tahmini")
ax1.plot(g.index, g["tahmin_ridge"].rolling(5, center=True, min_periods=1).mean(), color=MAVI, lw=1.5, ls="--", label="Ridge tahmini")
egz = g[g["egzersiz_turu"] != "yok"]
for tur, grp in egz.groupby((egz.index.to_series().diff() != pd.Timedelta("1min")).cumsum()):
    ax1.axvspan(grp.index[0], grp.index[-1], color=GRI_BAR, alpha=0.5, lw=0)
    ax1.text(grp.index[0], 182, grp["egzersiz_turu"].iloc[0], color=GRI, fontsize=9)
ax1.set_ylabel("nabız"); ax1.set_ylim(35, 192)
ax1.set_title(f"p07 · {GUN}: gerçek ve tahmin edilen nabız (gri alan = egzersiz)")
ax1.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 0.93))
ax2.bar(g.index, g["adim"], width=1 / 1440, color=MAVI)
ax2.set_ylabel("adım / dk"); ax2.set_title("Modelin gördüğü tek bilgi: hareket")
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
plt.tight_layout(); plt.show()
print(f"Bu gün için MAE — Random Forest: {np.abs(g['nabiz'] - g['tahmin_rf']).mean():.1f}, Ridge: {np.abs(g['nabiz'] - g['tahmin_ridge']).mean():.1f}")


# Okuma:
# - Model nabzın ne zaman yükselip düştüğünü doğru yakalıyor. Gece düşük nabız, egzersizlerde
#   yükseliş, egzersiz bitince kademeli iniş.
# - Model bu kişiyi hiç görmedi. Elindeki tek bilgiler adımlar, egzersiz türü, saat ve kişinin
#   dinlenik nabzı.
# - Sapmalar da var, ve bunları açıkça söylemek gerekiyor:
#   - Koşuda model nabzı ~10 atım/dk fazla tahmin ediyor (~150'ye karşı gerçek ~138). Bu kişi aynı
#     tempoda ortalama bir katılımcıdan daha düşük nabızla koşuyor; model bunu bilemez, çünkü kişiyi
#     değil yalnızca dinlenik nabzını görüyor.
#   - Gece tahmin ~56 ama gerçek ~52. Bu kişinin uyku nabzı dinlenik nabzının (58) altında.
#   - Adımsız nabız yükselişlerini (örneğin 10:00 civarı) model kaçırıyor. Bunlar merdiven, stres ya
#     da kahve gibi adım sayısına yansımayan etkiler olabilir.
#
# (Tahmin çizgileri okunabilirlik için 5 dakikalık hareketli ortalamayla yumuşatıldı; metrikler ham
# tahminlerden hesaplandı.)


# 6. Çapraz doğrulama: test sonucu şansa mı bağlı? (künye 7.2)
# ------------------------------------------------------------
#
# Test kümesinde yalnızca 2 kişi var. Başka iki kişi seçilseydi sonuç farklı çıkabilirdi. Bunu 14
# geliştirme kişisinde 7 katlı çapraz doğrulamayla kontrol ediyoruz (Bölüm 3'teki düzen):
# - Her katta model 12 kişiyle eğitiliyor, kalan 2 kişide ölçülüyor; her kişi bir kez ölçülüyor.
# - Test kişileri (p07, p16) hiçbir katta yok, ne eğitimde ne ölçümde.
# - Her kişinin hatası ayrı hesaplanıyor; tabloda 14 kişinin ortalaması ± standart sapması var.
#
# Grafikte test kişilerinin (son modelle ölçülen) hataları da gösteriliyor: test sonucu, çapraz
# doğrulamadaki kişilerin hata aralığına düşüyor mu?


# %%
cv = pd.read_csv("analiz/nabiz_capraz_dogrulama.csv")     # 14 geliştirme kişisi, 7 kat; test kişileri yok
secilen = cv[cv["deney"].str.startswith("A)")]
print("Katlar (her katta modelin görmediği, ölçülen kişiler):")
for k, s in secilen.groupby("kat"):
    print(f"  kat {k}: {', '.join(sorted(s['kisi'].unique()))}")
ozet = secilen.groupby("model")[["MAE", "RMSE", "R2", "MAE_egzersiz"]].agg(["mean", "std"]).round(2)
ozet.columns.names = ["metrik", "14 kişi:"]
goster(ozet.loc[["Egitim ortalamasi (naif)", "Ridge", "Random Forest"]])


# %%
fig, ax = plt.subplots(figsize=(8.5, 3.4))
modeller = ["Egitim ortalamasi (naif)", "Ridge", "Random Forest"]
renk = {"Egitim ortalamasi (naif)": "#b0b0b0", "Ridge": MAVI, "Random Forest": TURUNCU}
for i, m in enumerate(modeller):
    v = secilen[secilen["model"] == m]["MAE"]
    ax.scatter(v, [i] * len(v), color=renk[m], s=40, edgecolor="white", zorder=3,
               label="çapraz doğrulama: bir kişi" if i == 0 else None)
    ax.errorbar(v.mean(), i, xerr=v.std(), fmt="|", color="#191919", ms=18, capsize=5, zorder=4)
    ax.text(v.mean(), i + 0.3, f"{v.mean():.2f} ± {v.std():.2f}", ha="center", fontsize=9)
    t = sonuc[(sonuc["model"] == m) & sonuc["kume"].isin(["test / p07", "test / p16"])]["MAE"]
    ax.scatter(t, [i] * len(t), marker="D", s=55, facecolor="none", edgecolor="#191919", zorder=5,
               label="test kişileri (p07, p16), son model" if i == 0 else None)
ax.set_yticks(range(3), ["Naif (ortalama)", "Ridge", "Random Forest"]); ax.set_ylim(-0.5, 2.8)
ax.set_xlabel("MAE (atım/dk) — düşük daha iyi"); ax.grid(axis="y", visible=False)
ax.legend(frameon=False, loc="lower right", fontsize=8)
ax.set_title("7 katlı çapraz doğrulama (14 kişi) ve test kişileri")
plt.tight_layout(); plt.show()


# Yorum:
# - Random Forest, 14 kişinin 13'ünde Ridge'den iyi (ortalama MAE 7,33'e karşı 7,63; egzersiz
#   sırasında 11,96'ya karşı 14,02). Tek istisna p12 (Bölüm 4).
# - Hata kişiye bağlı: Random Forest'ın hatası kişiden kişiye 5,8 (p01) ile 11,1 (p12) arasında; p12
#   dışındaki 13 kişide 5,8–7,6.
# - Test sonucu şans eseri değil: Test kişilerinin hatası (p07 7,4; p16 6,3) bu aralığın içinde.
#   Model yeni kişilerde genelde ~7 atım/dk hata yapıyor. Çapraz doğrulama ortalaması (7,33) testten
#   (6,87) biraz yüksek, çünkü burada her kişi eşit ağırlıkta ve hatası yüksek p12 de var; ayrıca
#   her kat 12 kişiyle eğitiliyor, son model 14 kişiyle.
# - R² kişi başına hesaplandığında daha düşük (RF ortalama ≈ 0,61; p12'de ≈ 0). Kişi başına R²,
#   yalnızca o kişinin kendi nabız dalgalanmasıyla kıyaslıyor; testteki 0,69 ise iki kişinin
#   dakikaları birlikte hesaplanmış değer. Naif tahminin kişi başına R²'sinin negatif olması da
#   bundan: eğitimdeki ortalama, o kişinin kendi ortalamasından farklı.


# 7. Ablation deneyleri: hangi bilgi işe yarıyor? (künye 7.3)
# -----------------------------------------------------------
#
# Her deneyde girdilerden bir kısım çıkarıldı ya da eklendi, aynı 7 katlı çapraz doğrulamayla
# ölçüldü (14 geliştirme kişisi; test kişileri yok). Her kişinin hatası ayrı hesaplanıp ortalaması
# alındı.


# %%
abl = cv[cv["model"] != "Egitim ortalamasi (naif)"].groupby(["deney", "model"])[["MAE", "MAE_egzersiz"]].mean().unstack("model")
abl.columns = [f"{m}: {'MAE (tümü)' if o == 'MAE' else 'MAE (egzersiz)'}" for o, m in abl.columns]
abl = abl[["Random Forest: MAE (tümü)", "Random Forest: MAE (egzersiz)", "Ridge: MAE (tümü)", "Ridge: MAE (egzersiz)"]]
abl["RF, A'ya göre: tümü"] = abl["Random Forest: MAE (tümü)"] - abl["Random Forest: MAE (tümü)"].iloc[0]
abl["RF, A'ya göre: egzersiz"] = abl["Random Forest: MAE (egzersiz)"] - abl["Random Forest: MAE (egzersiz)"].iloc[0]
# Random Forest: kaç kişide A'dan 0,1 atımdan fazla iyi / kötü?
rf_kisi = cv[cv["model"] == "Random Forest"].pivot_table(index="kisi", columns="deney", values="MAE_egzersiz")
fark = rf_kisi.sub(rf_kisi.iloc[:, 0], axis=0)
print("Egzersiz sırasında, A'ya göre 0,1 atımdan fazla iyileşen / kötüleşen kişi (14'te): " +
      ", ".join(f"{d[:2]} {int((fark[d] < -0.1).sum())}/{int((fark[d] > 0.1).sum())}" for d in fark.columns[1:]))
goster(abl.round(2))


# Deneylerin anlamı:
#
# | Deney | Sonuç (Random Forest) | Yorum |
# |---|---|---|
# | A) Seçilen | ≈ 7,3 (egzersizde ≈ 12,0) | Referans |
# | B) + kişi bilgisi (yaş, cinsiyet, maks. nabız) | Biraz iyileşti (≈ −0,06; egzersizde ≈ −0,25), ama kişiden kişiye tutarsız | Yeni kişilerde küçük bir iyileşme var, ama birkaç kişide hata artıyor (yukarıdaki satır). 12 kişiyle eğitimde bu bilgiler modele kişiyi ezberleme imkânı da veriyor (Bölüm 2; notebook 03b, Deneme 1). Ayrıca maks. nabız 3 kişide ölçülmemiş, formülle tahmin. Kazanç küçük ve tutarsız olduğu için eklenmedi. |
# | C) + önceki gün ATL/CTL | Genel hata kötüleşti (≈ +0,13); egzersizde küçük ve tutarsız iyileşme (≈ −0,13; 7 kişide iyi, 6 kişide kötü) | Dünkü yorgunluk bugünkü dakikalık nabzı belirgin etkilemiyor. Yorgunluk projede ayrıca Banister modeliyle izleniyor (notebook 02), nabız modelinin içine konmasına gerek yok. |
# | D) Yalnızca bu dakikanın adımı | Belirgin kötüleşti (≈ +1,9; egzersizde ≈ +4,1) | Geçmiş hareket çok önemli. Nabız harekete gecikmeli tepki veriyor ve yavaş düşüyor. |
# | E) Egzersiz bilgisi yok | Kötüleşti, özellikle egzersizde (≈ +1,4) | Egzersiz türü ve egzersizin kaçıncı dakikası olduğu, egzersiz sırasındaki tahmini belirgin iyileştiriyor. Simülatörde öneri türü (yürüyüş/koşu) zaten bilindiği için bu bilgiyi tutuyoruz. |
#
# Random Forest hangi girdiye ne kadar dayanıyor?
# -----------------------------------------------
# Permütasyon önemi: Bir girdinin değerleri rastgele karıştırılınca hatanın ne kadar arttığına
# bakılır. Çok artıyorsa model o girdiye çok dayanıyordur.


# %%
onem = pd.read_csv("analiz/nabiz_ozellik_onemi.csv").sort_values("MAE_artisi")
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.barh(onem["girdi"], onem["MAE_artisi"], color=TURUNCU, height=0.6)
for y, v in enumerate(onem["MAE_artisi"]):
    ax.text(v + 0.03, y, f"{v:.2f}", va="center", fontsize=9)
ax.set_xlabel("karıştırılınca MAE ne kadar artıyor (atım/dk)"); ax.grid(axis="y", visible=False)
ax.set_title("Random Forest: girdilerin önemi (test kümesi)")
plt.tight_layout(); plt.show()


# Okuma:
# - En önemli girdi son 5 dakikanın adımı. Nabız anlık değil, kısa süreli hareket birikimine tepki
#   veriyor.
# - Uykuda olmak ikinci sırada. Uykuda nabız, hareketsiz uyanık hâle göre belirgin düşük.
# - Son 60 dakikanın adımı da önemli. Uzun bir yürüyüşün ardından nabız hemen dinlenik seviyeye
#   inmiyor.
# - Egzersiz türünün önemi düşük. Adım bilgisi bunun çoğunu zaten taşıyor.


# 8. Sınırlılıklar, olası sorular ve sonraki adım
# -----------------------------------------------
#
# Sınırlılıklar
# -------------
# - Bisiklet gibi adım üretmeyen aktiviteler. Model bisiklette yalnızca egzersiz türü etiketinden
#   bilgi alabiliyor, bu yüzden bisiklette zayıf. Bisiklet simülatörde tutuldu, ama model tahmini
#   gerçek bisiklet seanslarına göre ayarlandı (notebook 04, Bölüm 2).
# - Yalnızca 16 kişi. Model kişiler arası farkı yalnızca dinlenik nabız üzerinden yakalıyor; yaş ya
#   da kondisyon etkisini ayrıca öğrenemiyor.
# - Hava, yokuş ve stres gibi etkenler veride yok. Egzersizdeki ~13 atım/dk hatanın bir kısmı
#   buradan geliyor.
# - p12'nin veri kalitesi. Gece nabız ölçümleri şüpheli ve ~2,8 gün adım kaydı yok (Bölüm 1). Bu
#   dakikaları eğitimden çıkarmanın etkisi ölçüldü: hata yalnızca ~0,07 atım (~%1) azalıyor ve
#   egzersiz dakikaları etkilenmiyor. Bu yüzden bütün veri tutuldu.
#
# Olası sorular
# -------------
# - "Neden önceki dakikanın nabzını kullanmadınız? R² çok daha yüksek olurdu." Simülatörde
#   gelecekteki nabzı bilmiyoruz; yalnızca önerilen aktiviteyi biliyoruz. O girdiyle model gerçek
#   kullanımda çalışmazdı (veri sızıntısı).
# - "Random Forest neden Ridge'den iyi?" Nabız ile hareket arasındaki ilişki doğrusal değil: nabız
#   belli bir yoğunluktan sonra tavana yaklaşıyor ve harekete gecikmeli tepki veriyor. Ağaç
#   modelleri bu tür ilişkileri yakalayabiliyor.
# - "Kişi bilgisini neden kullanmadınız?" Ablation deneyi B: yeni kişilerde yalnızca küçük ve
#   tutarsız bir iyileşme getiriyor; 12 kişiyle model bu bilgileri kişiyi ezberlemek için de
#   kullanabiliyor ve maks. nabız 3 kişide tahmin. Kişiselleştirme dinlenik nabız üzerinden
#   yapılıyor.
# - "Neden 12-2-2 değil de 7 katlı çapraz doğrulama?" 2 kişilik doğrulama kümesi seçimi tek bir
#   kişiye (p12) bağlı bırakıyordu; 7 katlıda her kişi bir kez ölçülüyor ve kararlar 14 katlıyla
#   aynı (Bölüm 3).
# - "Model iyi mi?" Görmediği kişilerde ortalama ~7 atım/dk hata, R² ≈ 0,7. Simülatör için yeterli:
#   amaç tek tek atımları değil, bir egzersiz seansının toplam yükünü (TRIMP) gerçekçi üretmek.
#
# Sonraki adım: simülatör (notebook 04)
# -------------------------------------
# Simülatör, RL ajanının önerisini (örneğin "orta tempo 30 dk koşu") dakikalık bir adım profiline
# çevirecek. Bu notebook'taki Random Forest o profil için nabız eğrisi üretecek; eğriden TRIMP
# hesaplanacak ve ATL / CTL / TSB güncellenecek (notebook 02).
