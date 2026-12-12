# 02 · Nabızdan yorgunluk ve kondisyon hesabı (Banister modeli)
# =============================================================
#
# 1. Banister modeli: Temel fikir
# 2. TRIMP: Bir dakikanın ve bir günün antrenman yükü
# 3. ATL / CTL / TSB: Yorgunluk, kondisyon ve form
# 4. 16 katılımcıya uygulama
# 5. Doğrulama: Hesaplanan yorgunluk, öz bildirimle tutarlı mı?
# 6. Projedeki yeri, sınırlılıklar ve olası sorular
#
# Ağır hesaplar `yuk_analizi.py` dosyasındadır. Bu notebook o fonksiyonları çağırır ve sonuçları
# açıklar.


# Neden yorgunluğu nabızdan hesaplıyoruz?
# ---------------------------------------
#
# Anketteki yorgunluk puanı (`wellness.csv` → `fatigue`, 1–5) var, ama doğrudan kullanılamıyor:
# - Az ve düzensiz: 16 kişide toplam ~1.750 gün; bazı kişiler günlerin ancak yarısında doldurmuş.
# - Bazı kişilerde neredeyse hiç değişmiyor: p02 ve p03 neredeyse her gün "3" demiş (notebook 01,
#   Bölüm 11).
# - Öznel: Bir kişinin "3"ü başka birinin "3"üyle aynı değil.
#
#
#
# egzersiz → nabız → yük (TRIMP) → yorgunluk (ATL), kondisyon (CTL), form (TSB)
#
# | Halka | Ne |
# |---|---|
# | egzersiz → nabız | Yapılan hareketin nabzı ne kadar yükselttiği. Gerçek veride saatten ölçülüyor; simülatörde nabız modeli tahmin ediyor. |
# | nabız → yük (TRIMP) | Nabzın yüksekliği ve süresinden günlük antrenman yükü |
# | yük → ATL, CTL, TSB | Günlük yüklerden yorgunluk, kondisyon ve form |
#
# Bu hesap her gün (saat takılıysa) ve herkes için aynı formülle yapılıyor. Anket atılmadı;
# hesaplanan yorgunluğun kişinin hissettiğiyle uyuşup uyuşmadığını doğrulamak için kullanılıyor.


# %%
import sys
sys.stdout.reconfigure(encoding="utf-8")   # Türkçe karakterler için


def goster(tablo):
    """Tabloyu (ya da değeri) ekrana yazdırır."""
    if tablo is None:
        return
    print(tablo.to_string() if hasattr(tablo, "to_string") else tablo)
    print()


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

MAVI, TURUNCU, GRI_BAR = "#257de0", "#f47230", "#c9d6e3"
plt.rcParams.update({
    "figure.dpi": 110, "font.size": 10, "axes.grid": True, "grid.color": "#e6e6e6",
    "axes.edgecolor": "#e6e6e6", "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.axisbelow": True,
    "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#666666",
})
import matplotlib.dates as mdates
from pathlib import Path

import yuk_analizi as ya


# 1. Banister modeli (1975)
# -------------------------
#
# Eric Banister'ın temel gözlemi: bir antrenman vücutta aynı anda iki zıt etki bırakır.
#
# | Etki | Ne yapar | Ne kadar sürer |
# |---|---|---|
# | Kondisyon (fitness) | Performansı artırır | Yavaş oluşur, yavaş kaybolur (haftalar) |
# | Yorgunluk (fatigue) | Performansı düşürür | Hızlı oluşur, hızlı geçer (günler) |
#
# $$\text{Performans}(t) = P_0 + k_1 \cdot \text{Kondisyon}(t) - k_2 \cdot \text{Yorgunluk}(t)$$
#
# Burada P₀ başlangıçtaki performans; k₁ ve k₂ kondisyonun ve yorgunluğun performansa ne kadar etki
# ettiğini gösteren katsayılar. τ₁ kondisyonun, τ₂ yorgunluğun ne kadar sürede söndüğünü gösterir.
#
# - k₁ < k₂ (yorgunluğun etkisi daha büyük): Bir antrenman yorgunluğu kondisyondan daha çok artırır.
#   Bu yüzden ağır antrenmanın ertesi günü performans düşer.
# - τ₂ < τ₁ (kondisyon yorgunluktan yavaş söner): Yorgunluk kondisyondan daha çabuk geçer. Bu yüzden
#   birkaç gün dinlendikten sonra performans başlangıçtakinden yüksek olur. Antrenmanın işe
#   yaramasının nedeni budur.
#
# Modelin girdisi, her gün vücuda binen yük miktarıdır. Bu yükü TRIMP ile ölçüyoruz.


# 2. TRIMP: Antrenman yükü
# ------------------------
#
# TRIMP (*TRaining IMPulse*, antrenman dürtüsü) da Banister'ın önerisidir. Bir dakikanın ne kadar
# yorucu olduğunu nabız söyler.
#
# 2.1 Nabız rezervi oranı (HRr)
# -----------------------------
# Aynı nabız herkes için aynı zorluk değildir: 140 nabız genç bir sporcu için hafif, 60 yaşında biri
# için ağır olabilir. Bu yüzden nabız kişinin kendi aralığına göre ölçeklenir:
#
# $$HR_r = \frac{HR_{\text{anlık}} - HR_{\text{dinlenik}}}{HR_{\text{maks}} - HR_{\text{dinlenik}}}
# \qquad (0 = \text{tamamen dinlenik},\; 1 = \text{maksimum})$$
#
# 2.2 Dakika başına yük
# ---------------------
# $$\text{Erkek: } TRIMP = HR_r \cdot 0{,}64 \cdot e^{1{,}92 \cdot HR_r} \qquad \text{Kadın: } TRIMP
# = HR_r \cdot 0{,}86 \cdot e^{1{,}67 \cdot HR_r}$$
#
# $e^{(\dots)}$ terimi neden var? Yüksek yoğunlukta kanda laktat birikir ve vücut orantısız biçimde
# yorulur. Katsayılar laboratuvarda ölçülen laktat eğrisinden gelir. Bu yüzden yük nabızla doğrusal
# değil, üstel artar.
#
# Kişiye özel değerler:
# - Maks. nabız: `participant-overview.xlsx` dosyasından. Makaleye göre bu değer katılımcılarda
#   ölçülmüştür (*"measured max heart rate"*), yaş formülüyle tahmin edilmemiştir.
# - Dinlenik nabız: Fitbit'in günlük dinlenik nabız değerlerinin medyanı (13 kişi; p04, p12 ve p13
#   için aşağıdaki nota bakın).


# %%
parametreler = pd.read_csv("analiz/katilimci_parametreleri.csv")
goster(parametreler[["participant_id", "cinsiyet", "yas", "maks_nabiz", "maks_nabiz_kaynak",
              "dinlenik_nabiz", "dinlenik_nabiz_kaynak"]])


# > Not:
# - p07, p12 ve p15'in maks. nabzı kayıtlı değil. Bunlar için yaşa dayalı Tanaka formülü kullanıldı:
#   $HR_{maks} = 208 - 0{,}7 \times \text{yaş}$.
# -  p12 ve p13'ün Fitbit günlük dinlenik nabız dosyası yok. p13 için Fitbit'in uyku skoru
#    dosyasındaki (`sleep_score.csv`) gecelik dinlenik nabızların ortancası kullanıldı (57,0).
# p04'ün dosyası var, ama yalnızca son 35 günü kapsıyor (nabız verisi olan günlerin %24'ü); bu kısa
# dönemin değeri (70,4) bütün dönemi temsil etmediği için p04'te de uyku skoru dosyası kullanıldı
# (67,0).
# p12'nin bu dosyada yalnızca 1 gecesi var; onun için gündüz (07–23) uyanık dakikalarının %5'lik
# değerlerinin günlük ortancası alındı (64,8).
#
# 2.3 Örnek: p01 için farklı nabızlarda 1 dakikanın yükü
# ------------------------------------------------------
# p01: erkek, dinlenik nabız ≈ 52, maks. nabız 182. Tablodaki nabızlar p01'in kendi verisinden: uyku
# ve gündüz değerleri saatin dakikalık nabzından, egzersiz değerleri Fitbit'in egzersiz
# kayıtlarındaki (`exercise.json`) seans ortalamalarından.


# %%
DINLENIK, MAKS = 52.2, 182
ESIK = ya.ESIK   # 0.30

def trimp_dakika(nabiz, dinlenik=DINLENIK, maks=MAKS, kadin=False):
    a, b = (0.86, 1.67) if kadin else (0.64, 1.92)
    hrr = np.clip((nabiz - dinlenik) / (maks - dinlenik), 0, 1)
    return hrr, np.where(hrr >= ESIK, hrr * a * np.exp(b * hrr), 0.0)

# p01'in gerçek nabızları
dk = pd.read_pickle("analiz/dakikalik_tablo.pkl")
dk = dk[dk["participant_id"] == "p01"]
gunduz = dk[(dk["saat"] >= 7) & (dk["saat"] < 23) & (dk["uykuda"] == 0)]
ex = pd.read_json("p01/fitbit/exercise.json")
seans = ex.groupby("activityName")["averageHeartRate"]

ornek = pd.DataFrame([
    ("uyku",           "uyku dakikalarının ortancası",                  dk.loc[dk["uykuda"] == 1, "nabiz"].median()),
    ("gündüz oturma",  "gündüz, adım = 0 dakikaları",                   gunduz.loc[gunduz["adim"] == 0, "nabiz"].median()),
    ("günlük hareket", "gündüz, dakikada 1–40 adım",                    gunduz.loc[gunduz["adim"].between(1, 39), "nabiz"].median()),
    ("yürüyüş",        f"{seans.size()['Walk']} yürüyüş seansının ortancası",       seans.median()["Walk"]),
    ("spor",           f"{seans.size()['Sport']} spor seansının ortancası",         seans.median()["Sport"]),
    ("koşu bandı",     f"{seans.size()['Treadmill']} koşu bandı seansının ortancası", seans.median()["Treadmill"]),
    ("koşu",           f"{seans.size()['Run']} koşu seansının ortancası",           seans.median()["Run"]),
    ("en sert koşu",   "p01'in en yüksek nabızlı koşu seansı",          seans.max()["Run"]),
], columns=["durum", "nabız nereden", "nabız"])
del dk, gunduz
ornek["nabız"] = ornek["nabız"].round(0)
ornek["HRr"], ornek["1 dakikanın yükü"] = trimp_dakika(ornek["nabız"])
ornek["HRr"] = ornek["HRr"].round(2)
ornek["1 dakikanın yükü"] = ornek["1 dakikanın yükü"].round(2)
ornek["yürüyüşe göre kat"] = (ornek["1 dakikanın yükü"] / ornek.loc[3, "1 dakikanın yükü"]).round(1)
goster(ornek)


# %%
nabizlar = np.arange(52, 183)
_, yuk = trimp_dakika(nabizlar)
hrr_dogrusal = np.clip((nabizlar - DINLENIK) / (MAKS - DINLENIK), 0, 1)

fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(nabizlar, yuk, color=TURUNCU, lw=2, label="TRIMP (üstel)")
ax.plot(nabizlar, hrr_dogrusal * 1.0, color=MAVI, lw=2, ls="--", label="Doğrusal olsaydı (yalnızca HRr)")
esik_nabiz = DINLENIK + ESIK * (MAKS - DINLENIK)
ax.axvline(esik_nabiz, color="#666666", lw=1)
ax.text(esik_nabiz + 1, 3.3, f"%30 eşiği ≈ {esik_nabiz:.0f} nabız\nbunun altı sayılmaz", color="#666666", fontsize=9)
ax.set_xlabel("nabız (atım/dk)"); ax.set_ylabel("1 dakikanın yükü")
ax.set_title("p01: nabız arttıkça 1 dakikanın yükü üstel artar")
ax.legend(frameon=False, loc="upper left"); plt.tight_layout(); plt.show()


# Ne görüyoruz?
# - Yük üstel artıyor: p01'in koşusunun (≈146) 1 dakikası, yürüyüşünün (≈98) 1 dakikasının ~4 katı;
#   en sert koşusunun 1 dakikası ~6 katı yük.
# - Pratik sonucu: 10 dakika en sert koşu (≈ 28) ile 1 saat yürüyüş (≈ 26) neredeyse aynı yükü
#   veriyor.
# - Uyku, oturma ve günlük hareketin yükü 0: Bu dakikalar %30 eşiğinin altında kalıyor (aşağıda,
#   2.4).
#
# 2.4 Bizim tasarım kararımız: %30 eşiği
# --------------------------------------
# Banister TRIMP'i antrenman seansları için tanımlamıştır. Biz ise saatin 24 saatlik verisini
# kullanıyoruz. Eşik olmasa, gün boyu oturarak geçen ~1000 dakikanın küçük yükleri birikir ve asıl
# antrenmanı gölgelerdi. Bu yüzden yalnızca HRr ≥ 0,30 olan dakikaları, yani en az tempolu yürüyüş
# seviyesini sayıyoruz.
#
#
# 2.5 Bir günün toplam yükü: p01'in gerçek bir günü
# -------------------------------------------------
# Ham nabız 5–15 saniyede bir ölçülür (dakikada ortalama ~7 ölçüm). Önce dakika ortalaması alınır,
# sonra her dakikanın yükü hesaplanıp toplanır. *(Bu hücre p01'in ham nabız dosyasını okur, ~20
# saniye sürebilir.)*


# %%
nabiz_dk = ya.minute_hr(Path("p01/fitbit"))          # dakika ortalaması nabız
GUN = "2020-02-06"                                     # p01'in en yüklü günü
gun = nabiz_dk.loc[GUN].to_frame("nabız")
gun["HRr"], gun["yük"] = trimp_dakika(gun["nabız"])

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
ax1.plot(gun.index, gun["nabız"], color=MAVI, lw=1)
ax1.axhline(esik_nabiz, color="#666666", lw=1, ls="--")
ax1.set_ylabel("nabız"); ax1.set_title(f"p01 · {GUN}: dakikalık nabız (kesikli çizgi = %30 eşiği)")
ax2.fill_between(gun.index, gun["yük"].cumsum(), color=TURUNCU, alpha=0.35, lw=0)
ax2.plot(gun.index, gun["yük"].cumsum(), color=TURUNCU, lw=2)
ax2.set_ylabel("birikmiş TRIMP"); ax2.set_title("Gün içinde biriken yük")
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
plt.tight_layout(); plt.show()

print(f"Eşik üstü dakika: {(gun['HRr'] >= ESIK).sum()}  |  Günlük TRIMP: {gun['yük'].sum():.1f}")


# Birikmiş yük eğrisi, nabzın kesikli çizginin üstüne çıktığı saatlerde dikleşiyor. Geri kalan
# zamanda yatay kalıyor, yani o dakikalar yük olarak sayılmıyor.


# 3. ATL, CTL ve TSB: Yorgunluk, kondisyon ve form
# ------------------------------------------------
#
# Bunlar Banister modelindeki "yorgunluk" ve "kondisyon" terimlerinin günlük hesaplanan hâlidir.
#
# Kova benzetmesi
# ---------------
# İki kovan var, ikisinin de dibinde delik var. Her gün o günün TRIMP'i iki kovaya da dökülür.
# - ATL kovası (yorgunluk): Deliği büyük. Hızlı dolar, hızlı boşalır; son ~7 günü hatırlar.
# - CTL kovası (kondisyon): Deliği küçük. Yavaş dolar, yavaş boşalır; son ~42 günü hatırlar.
#
# Formüller
# ---------
# $$ATL_t = ATL_{t-1} + \frac{TRIMP_t - ATL_{t-1}}{7} \qquad CTL_t = CTL_{t-1} + \frac{TRIMP_t -
# CTL_{t-1}}{42}$$
#
# "Bugünün yükü dünkü seviyeden ne kadar farklıysa, aradaki farkın 1/7'si (ya da 1/42'si) kadar
# yaklaş."
#
# $$TSB = CTL - ATL$$
#
# | TSB | Anlamı |
# |---|---|
# | Negatif | Kondisyonunun üstünde yorgunsun, dinlenmen gerekiyor |
# | Sıfıra yakın | Dengedesin |
# | Pozitif | Dinçsin, yüklenmeye hazırsın |
#
# Sayısal örnek: 3 gün ağır yüklenme, ardından 4 gün dinlenme
# -----------------------------------------------------------
# Başlangıçta kişi her gün ~60 yükle düzenli çalışıyor (ATL = CTL = 60).


# %%
yukler = [60] * 5 + [200, 200, 200, 0, 0, 0, 0] + [60] * 9
atl = ya.ewma(np.array(yukler, float), ya.TAU_ATL, start=60)
ctl = ya.ewma(np.array(yukler, float), ya.TAU_CTL, start=60)
senaryo = pd.DataFrame({"gün": range(1, len(yukler) + 1), "yük (TRIMP)": yukler,
                        "ATL (yorgunluk)": atl.round(1), "CTL (kondisyon)": ctl.round(1),
                        "TSB (form)": (ctl - atl).round(1)})
goster(senaryo.iloc[4:12])


# %%
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
ax1.bar(senaryo["gün"], senaryo["yük (TRIMP)"], color=GRI_BAR, label="günlük yük")
ax1.plot(senaryo["gün"], senaryo["ATL (yorgunluk)"], color=TURUNCU, lw=2, marker="o", ms=4, label="ATL – yorgunluk")
ax1.plot(senaryo["gün"], senaryo["CTL (kondisyon)"], color=MAVI, lw=2, marker="o", ms=4, label="CTL – kondisyon")
ax1.set_title("3 gün yüklenme + 4 gün dinlenme: yorgunluk hızlı gelir, hızlı gider")
ax1.legend(frameon=False, ncol=3, loc="upper right")
ax2.bar(senaryo["gün"], senaryo["TSB (form)"],
        color=[TURUNCU if v < 0 else MAVI for v in senaryo["TSB (form)"]])
ax2.axhline(0, color="#666666", lw=1)
ax2.set_title("TSB (form) = CTL − ATL"); ax2.set_xlabel("gün")
plt.tight_layout(); plt.show()


# Tablodan ve grafikten okunacaklar:
# - ATL 60'tan ~112'ye çıktı, 4 günlük dinlenmede tekrar ~60'a indi. Yorgunluk hızlı geliyor, hızlı
#   gidiyor.
# - CTL 60'tan ~70'e çıktı ve dinlenmeden sonra hâlâ ~63. Kazanılan kondisyon kalıcı.
# - TSB −42'den +3'e döndü. Kişi dinlenmeden sonra başlangıçtakinden daha formda.
#
# Bu, Banister modelinin söylediği şeyin ta kendisi: sporcuların yarış öncesi yüklenip sonra
# dinlenmesinin (*taper*) mantığı. RL ajanının öğreneceği denge de bu: CTL'yi yükselt, ama ATL'yi
# taşırıp TSB'yi çok negatife düşürme.


# 4. 16 katılımcıya uygulama
# --------------------------
#
# `yuk_analizi.py` her katılımcı için şunları yapar:
# 1. Ham nabzı dakika ortalamasına çevirir.
# 2. Her dakikanın TRIMP'ini hesaplar ve gün gün toplar.
# 3. ATL, CTL ve TSB'yi hesaplar.
# 4. Aynı günün wellness cevaplarını yanına ekler.
#
# Eksik günler: Saat günün yarısından azında takılıysa (12 saatten az ölçüm) o günün yükü bilinemez.
# Bu günler kişinin medyan yüküyle doldurulur ve `gun_gecerli = False` olarak işaretlenir. Başlangıç
# değeri: ATL ve CTL sıfırdan başlarsa ilk haftalarda kondisyon yapay olarak düşük görünür. Bu
# yüzden ikisi de kişinin ilk 14 geçerli gününün ortalamasıyla başlatılır.
#
# > Hesabı baştan yapmak için: `python yuk_analizi.py` . Aşağıda hazır çıktı okunuyor.


# %%
gunluk = pd.read_csv("analiz/gunluk_yuk.csv", parse_dates=["tarih"])
print(f"{len(gunluk)} katılımcı-gün, {gunluk['participant_id'].nunique()} katılımcı")
goster(gunluk[["participant_id", "tarih", "trimp", "yuksek_nabiz_dk", "ATL", "CTL", "TSB",
        "gun_gecerli", "wellness_fatigue", "wellness_soreness"]].head(8))


# %%
kapsam = parametreler.set_index("participant_id")[["gecerli_gun", "toplam_gun"]]
kapsam["geçerli oran (%)"] = (kapsam["gecerli_gun"] / kapsam["toplam_gun"] * 100).round(0)
goster(kapsam.sort_values("geçerli oran (%)").head(5))


# Dikkat: p13, p03 ve p12'de saatin takılı olmadığı çok gün var. Bu katılımcıların ATL/CTL değerleri
# daha az güvenilir. Doğrulama analizinde son 7 günün en az %70'i geçerli olan günler kullanılıyor.
#
# Bir katılımcının 5 ayı
# ----------------------
# Örnek olarak p01 (verisi en eksiksiz olan katılımcılardan biri):


# %%
d = gunluk[gunluk["participant_id"] == "p01"]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
ax1.bar(d["tarih"], d["trimp"], color=GRI_BAR, width=0.8, label="günlük TRIMP")
ax1.plot(d["tarih"], d["ATL"], color=TURUNCU, lw=2, label="ATL – yorgunluk (7 gün)")
ax1.plot(d["tarih"], d["CTL"], color=MAVI, lw=2, label="CTL – kondisyon (42 gün)")
ax1.set_title("p01: nabızdan hesaplanan yük, yorgunluk ve kondisyon"); ax1.legend(frameon=False, ncol=3, loc="upper left")
ax2.plot(d["tarih"], d["wellness_fatigue"], color=TURUNCU, marker="o", ms=3, lw=1, label="fatigue (yüksek = dinç)")
ax2.plot(d["tarih"], d["wellness_soreness"], color=MAVI, marker="o", ms=3, lw=1, label="soreness (yüksek = ağrısız)")
ax2.set_ylim(0.5, 5.5); ax2.set_title("Sabah wellness anketi (1–5)"); ax2.legend(frameon=False, ncol=2, loc="lower left")
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m.%Y"))
plt.tight_layout(); plt.show()


# 5. Doğrulama: Hesaplanan yorgunluk, öz bildirimle tutarlı mı?
# -------------------------------------------------------------
#
# Soru: *Dün akşama kadar biriken yük (ATL) yüksekse, kişi bu sabah kendini daha yorgun ya da ağrılı
# bildiriyor mu?*
#
# Zamanlama: Anket çoğunlukla sabah doldurulur. Bu yüzden d günündeki cevap, d−1 gününün sonundaki
# ATL ile karşılaştırılır. Aynı günün aktivitesi kullanılmaz, yani veri sızıntısı yoktur.
#
# Yöntem: her kişiye ayrı bakıyoruz. Herkes puan ölçeğini farklı kullanıyor: biri neredeyse hep "3",
# başka biri çoğunlukla "2" diyor. Bu yüzden kişileri bir araya koymadan, her kişi için ayrı ayrı
# şunu soruyoruz: *"Bu kişinin yükünün yüksek olduğu günlerde puanı daha düşük mü?"*
# - Her kişide dünkü ATL ile sabahki puan arasındaki Spearman korelasyonu (r) hesaplanıyor (sıralı
#   puanlar için uygun). r, −1 ile +1 arasında bir sayı; iki şeyin birlikte değişip değişmediğini
#   gösteriyor.
# - Yalnızca ATL'nin güvenilir olduğu günler kullanılıyor: ATL'yi oluşturan son 7 günün en az
#   %70'inde saat takılı olmalı. En az 10 günü olan kişiler alınıyor.
# - Beklenen yön: Puan yüksek = iyi (dinç, ağrısız). Yük arttıkça puan düşmeli, yani negatif r
#   bekliyoruz.
#
# Tablo nasıl okunur?
#
# | Sütun | Anlamı |
# |---|---|
# | Beklenen yönde kişi | Kaç kişide r negatif çıktı |
# | Kişilerin ortanca r'si | İlişkinin tipik gücü. Kaba ölçü: \|r\| ≈ 0,1 küçük, ≈ 0,3 orta, ≈ 0,5 ve üstü büyük |
# | İşaret testi p | Hiç ilişki olmasaydı kişilerin yaklaşık yarısı bir yöne, yarısı öbür yöne çıkardı (yazı-tura gibi). Bu kadar kişinin aynı yöne çıkmasının tesadüf olma olasılığı. 0,05'ten küçükse tesadüf değil. |
# | Tek başına anlamlı kişi | Kaç kişide ilişki tek başına da anlamlı (negatif ve p < 0,05). Kişi başına gün sayısı az olduğu için bu sayı düşük kalabilir. |


# %%
from scipy import stats
d = gunluk[gunluk["gecerli_7g_onceki"] >= 0.7]
SORULAR = {"wellness_soreness": "Kas ağrısı puanı", "wellness_fatigue": "Yorgunluk puanı"}

def kisi_bazli(y):
    """Her kişi için dünkü ATL ile sabahki puan arasındaki Spearman r ve p."""
    out = {}
    for pid, s in d.groupby("participant_id"):
        m = s["ATL_onceki"].notna() & s[y].notna()
        if m.sum() >= 10 and s.loc[m, y].nunique() > 1:
            out[pid] = stats.spearmanr(s.loc[m, "ATL_onceki"], s.loc[m, y])
    return pd.DataFrame({"r": {k: v[0] for k, v in out.items()}, "p": {k: v[1] for k, v in out.items()}})

KISI = {y: kisi_bazli(y) for y in SORULAR}
satir = []
for y, ad in SORULAR.items():
    k = KISI[y]
    negatif = int((k["r"] < 0).sum())
    p_isaret = stats.binomtest(negatif, len(k), 0.5).pvalue
    satir.append({"Bildirilen (bu sabah)": ad,
                  "Beklenen yönde kişi": f"{negatif} / {len(k)}",
                  "Kişilerin ortanca r'si": round(k["r"].median(), 2) + 0.0,
                  "İşaret testi p": f"{p_isaret:.5f}".rstrip("0") if p_isaret < 0.001 else round(p_isaret, 3),
                  "Tek başına anlamlı kişi": f"{int(((k['r'] < 0) & (k['p'] < 0.05)).sum())} / {len(k)}",
                  "Sonuç": "beklenen yönde, tesadüf değil" if p_isaret < 0.05 else "ilişki yok"})
print(f"Kullanılan gün sayısı: {d.dropna(subset=['ATL_onceki', 'wellness_fatigue']).shape[0]}")
print("Yorgunlukta ters yönde çıkan kişiler:", ", ".join(KISI["wellness_fatigue"].query("r >= 0").index))
goster(pd.DataFrame(satir).set_index("Bildirilen (bu sabah)"))


# %%
r_f, r_s = KISI["wellness_fatigue"]["r"], KISI["wellness_soreness"]["r"]
kisiler = sorted(set(r_f.index) | set(r_s.index)); yk = np.arange(len(kisiler))
fig, ax = plt.subplots(figsize=(8, 6))
ax.axvline(0, color="#666666", lw=1)
ax.scatter(r_f.reindex(kisiler), yk + 0.15, s=55, color=TURUNCU, edgecolor="white", zorder=3, label="yorgunluk puanı")
ax.scatter(r_s.reindex(kisiler), yk - 0.15, s=55, color=MAVI, edgecolor="white", zorder=3, label="kas ağrısı puanı")
ax.set_yticks(yk, kisiler); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlabel("Spearman r (dünkü ATL ↔ sabahki puan)   ·   0'ın solu = beklenen yön")
ax.set_title("Her kişide yük ile sabahki puanın ilişkisi", pad=28)
ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
plt.tight_layout(); plt.show()


# Nasıl okunur: Her satır bir kişi. Nokta 0 çizgisinin solundaysa, o kişide yük arttığında ertesi
# sabahki puan düşüyor (beklenen yön).
#
# Ne görüyoruz?
# - Kas ağrısı: en güçlü ve en tutarlı sonuç. 16 kişinin 16'sında beklenen yönde (mavi noktaların
#   hepsi solda). Dün yük arttıysa bu sabah daha fazla kas ağrısı bildiriliyor. Fiziksel yükün en
#   doğrudan yansıdığı his kas ağrısı olduğu için mantıklı.
# - Yorgunluk: zayıf ama tesadüf değil. 16 kişinin 13'ünde beklenen yönde (p = 0,02); 3 kişide ters
#   yön var.
# - Etki küçük (ortanca r ≈ −0,1 ile −0,2) ve tek tek kişilerde çoğu zaman anlamlı değil. Nedeni,
#   kişi başına gün sayısının az olması ve öz bildirimin çok az değişmesi (cevapların %60'ı "3",
#   notebook 01, Bölüm 11). Önemli olan, ilişkinin neredeyse her kişide aynı yönde olması.
#
# Sonucu şöyle özetleyebiliriz:
#   *"Nabızdan hesapladığımız yorgunluk yüksek olduğunda, kişiler ertesi sabah daha fazla kas ağrısı
#    (16 kişinin 16'sında) ve biraz daha fazla yorgunluk (16 kişinin 13'ünde) bildiriyor."*


# 6. Projedeki yeri
# -----------------
#
# | Kavram | Projedeki rolü |
# |---|---|
# | TRIMP | Simülatörde, önerilen aktivitenin (örneğin "30 dk koşu") günlük yüke dönüşmesi |
# | ATL | Künyedeki "tahmini yorgunluk"un yerini alır. RL durumunun bir parçası; arayüzdeki yorgunluk kartında gösterilir. |
# | CTL | "Kondisyon gelişimi". Ödül fonksiyonu bunun artmasını ödüllendirir. |
# | TSB | Güvenlik filtresi: çok negatifse yoğun egzersiz önerisi engellenir. |
#
# Sınırlılıklar
# -------------
# - 7 ve 42 günlük sabitler literatürdeki standart değerlerdir; bu katılımcılara özel
#   ayarlanmamıştır.
# - 3 katılımcının maks. nabzı formülle tahmin edilmiştir.
# - 3 katılımcının (p04, p12, p13) dinlenik nabzı Fitbit'in günlük dinlenik nabız dosyasından değil,
#   başka kaynaklardan bulunmuştur.
# - %30 eşiği bizim tasarım kararımızdır.
# - Saatin takılı olmadığı günlerde yük bilinmez; bu günler medyan değerle doldurulmuştur.
