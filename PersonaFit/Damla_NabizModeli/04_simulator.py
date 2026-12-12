# 04 · Simülatör: ExerciseEnv (Gymnasium)
# =======================================
#
#
# RL ajanı deneme yanılmayla öğrenir: binlerce kez "şunu önersem ne olur?" diye denemesi gerekir.
# Bunu gerçek insanlar üzerinde yapamayız. Bu yüzden sanal bir kullanıcı kuruyoruz
#
# - Bir adım = bir gün. Ajan her sabah bir öneri yapar; simülatör o günün sonucunu hesaplar.
# - Bir bölüm = 60 gün .
# - Ajan binlerce bölüm oynayarak iyi öneri stratejisini öğrenir.
#
# Bir gün simülatörde nasıl geçer?
# --------------------------------
#
# | Adım | Ne oluyor? | Nereden geliyor? |
# |---|---|---|
# | 1. Sabah | Ajan kişinin durumunu görür: yorgunluk (ATL), kondisyon (CTL), form (TSB), uyku, motivasyon… | Önceki günün sonucu |
# | 2. Öneri | Ajan 8 aksiyondan birini seçer (ör. "Hafif koşu") | RL ajanı |
# | 3. Güvenlik filtresi | Öneri riskliyse daha hafif bir aksiyonla değiştirilir | Notebook 05 |
# | 4. Kullanıcı yapıyor mu? | Her öneri yapılmaz; olasılık motivasyon, yorgunluk ve uykuya bağlı | Varsayım (Bölüm 7) |
# | 5. Seansın nabzı | Yapıldıysa nabız eğrisi kişinin dinlenik nabzının üstüne eklenir | Nabız modeli (notebook 03) |
# | 6. Günün yükü | Seansın yükü + günlük yaşamın yükü (yürümek, merdiven…) | TRIMP (notebook 02); günlük yaşam gerçek veriden |
# | 7. Yorgunluk ve kondisyon | ATL, CTL ve TSB yeni yüke göre güncellenir | Banister (notebook 02) |
# | 8. Ödül | Kondisyon arttıysa ve egzersiz yapıldıysa artı; aşırı yorgunluk ve riskli öneri için eksi | Bölüm 10 |
#
# Ertesi sabah 1. adıma dönülür; bu 60 gün boyunca tekrarlanır.
#
# Bu notebook'ta
# --------------
# 1. Aksiyonlar ve nabız eğrileri (nabız modeli)
# 2. Bisiklet kalibrasyonu
# 3. Seans bazında model hatası, yani simülatöre gerçekçi değişkenlik katmak
# 4. Üç kullanıcı profili
# 5. Günlük yaşam yükü, uyku, dinlenik nabız
# 6. Kalibrasyonun kaydedilmesi
# 7. Varsayımlar: motivasyon, tamamlama, ödül, risk
# 8. Bir gün adım adım
# 9. Kontrol: simülatör mantıklı davranıyor mu?
# 10. Ödül katsayılarının seçimi
# 11. Özet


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
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

MAVI, TURUNCU, GRI, GRI_BAR = "#257de0", "#f47230", "#666666", "#c9d6e3"
YESIL = "#00b894"
PROFIL_RENK = {"Az aktif": "#00b894", "Orta": "#257de0", "Sporcu": "#f47230"}
plt.rcParams.update({
    "figure.dpi": 110, "font.size": 10, "axes.grid": True, "grid.color": "#e6e6e6",
    "axes.edgecolor": "#e6e6e6", "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.axisbelow": True,
    "xtick.color": GRI, "ytick.color": GRI, "axes.labelcolor": GRI,
})

import simulator as sim


# %%
kisiler, bilgi = sim.egitim_kisileri()
print("Simülatörü kalibre eden kişiler:", ", ".join(kisiler))
print("Kullanılmayan test kişileri    :", ", ".join(bilgi["ayrim"]["test"]))
tablo = pd.read_pickle("analiz/dakikalik_tablo.pkl")      # notebook 03'teki dakikalık tablo
rf = joblib.load("modeller/nabiz_rf.joblib")               # notebook 03'teki Random Forest


# 1. Aksiyonlar: ajan neler önerebilir?
# -------------------------------------
#
#  *"Dinlenme, yürüyüş, bisiklet ve koşu gibi farklı egzersiz türleri ve yoğunlukları"*. Q-Learning
#   küçük bir seçenek listesiyle çalıştığı için aksiyonları sınırlı tuttuk. Adım değerleri, 14
#   geliştirme katılımcısının gerçek egzersiz kayıtlarından seçildi:


# %%
e = sim.oturumlar(tablo[tablo["participant_id"].isin(kisiler)])
adim_ozet = e.groupby("egzersiz_turu", observed=True)["adim"].quantile([0.25, 0.5, 0.75]).unstack().round(0)
adim_ozet.columns = ["alt çeyrek", "ortanca", "üst çeyrek"]
print("Gerçek egzersizlerde dakikadaki adım sayısı:")
goster(adim_ozet.loc[["yuruyus", "bisiklet", "kosu"]])


# Bir egzersiz türünün bütün dakikaları adım sayısına göre sıralanıyor. Alt çeyrek: dakikaların
# %25'i bundan az adımlı ("yavaş" dakikalar). Ortanca: tam ortadaki, tipik dakika. Üst çeyrek:
# dakikaların %25'i bundan fazla adımlı ("hızlı" dakikalar).
#
# Bu tablo ne işe yaradı? Aksiyonların adım değerleri buradan seçildi: "hafif" aksiyonlar alt
# tarafa, "yoğun" aksiyonlar üst tarafa yakın. Böylece aksiyonlar uydurma sayılar değil,
# katılımcıların gerçekte yürüdüğü ve koştuğu tempolar.
#
# | Aksiyon | Seçilen adım/dk | Tablodaki karşılığı |
# |---|---|---|
# | Hafif yürüyüş | 80 | Alt çeyreğe yakın (70) |
# | Tempolu yürüyüş | 110 | Üst çeyrek (111) |
# | Hafif bisiklet | 30 | Ortanca (32) |
# | Orta bisiklet | 60 | Üst çeyreğe yakın (70) |
# | Hafif koşu | 140 | Ortanca ile üst çeyrek arası |
# | Yoğun koşu | 165 | Üst çeyreğin biraz üstü (156) |
#
# - Koşunun alt çeyreği düşük (83): Koşu dakikalarının ~%38'inde adım 100'ün altında. Bu dakikalar
#   çoğunlukla seansın ortasında ve nabız da bu dakikalarda belirgin şekilde düşük (dinlenik nabzın
#   ~50 atım üstünde; hızlı dakikalarda ~91): kişi koşu sırasında yavaşlıyor, yürüyor ya da duruyor.
#   Bu yüzden hafif koşu ortancaya (114) değil, daha yukarıya (140) kondu.
# - Bisiklette adım düşük ve dağınık (6–70): Saat bisiklette yalnızca bilek hareketini sayıyor. Bu
#   yüzden bisiklet Bölüm 2'de ayrıca ayarlanıyor.
#
# Seçilen aksiyonların tamamı:


# %%
goster(pd.DataFrame(sim.AKSIYONLAR).rename(columns={"ad": "aksiyon", "tur": "tür", "sure": "süre (dk)",
                                            "adim": "adım/dk", "sinif": "yoğunluk sınıfı"}))


# - Uzun koşu (60 dk): Sporcu profilindeki kişiler gerçekte günde ~100–130 yük alıyor. Simülatörde
#   30 dakikalık koşu bu yükün yarısı kadar tutuyordu (günlük hayatla birlikte ~75); ajan her gün
#   koşu önerse bile sporcunun kondisyonu düşüyordu. Bu yüzden aynı tempoda 60 dakikalık bir koşu
#   eklendi. Süre gerçekçi: sporcuların gerçek koşularının ortancası 65 dakika.
#
# Sporcu profilindeki kişilerin gerçek günlük yükü (notebook 02'de saatin ölçtüğü nabızdan
# hesaplandı):


# %%
uye = json.load(open("modeller/simulator_kalibrasyon.json"))["profil_uyeleri"]
sporcu = sorted(p for p, g in uye.items() if g == "Sporcu")
gy = pd.read_csv("analiz/gunluk_yuk.csv")
gy = gy[gy["participant_id"].isin(sporcu) & (gy["gun_gecerli"] == 1)]
goster(gy.groupby("participant_id").agg(**{"gün sayısı": ("trimp", "size"),
                                     "günlük yük ortalaması": ("trimp", "mean"),
                                     "günlük yük ortancası": ("trimp", "median"),
                                     "ortalama CTL (kondisyon)": ("CTL", "mean")}).round(0).rename_axis("kişi"))


# Yoğunluk sınıfı (hafif / orta / yüksek) risk kurallarında kullanılıyor (Bölüm 7).
#
# Her aksiyonun nabız eğrisi
# --------------------------
# Her aksiyon için dakikalık bir adım profili oluşturuluyor:
# - 60 dakika dinlenme
# - seans
# - 30 dakika toparlanma
#
# Bu profil notebook 03'teki Random Forest'a veriliyor. Model, nabzın dinlenik nabzın ne kadar
# üstüne çıktığını tahmin ediyor.
#
# Önemli gözlem: Model yalnızca hareketi gördüğü için bu eğri herkes için aynı. Kişiye göre değişen
# tek şey, üstüne eklenen dinlenik nabız. Bu sayede eğrileri bir kez hesaplayıp kaydediyoruz;
# simülatör milyonlarca gün boyunca modeli tekrar çalıştırmak zorunda kalmıyor (hız).


# %%
egriler = sim.aksiyon_egrileri(rf)
fig, axes = plt.subplots(2, 4, figsize=(12, 5), sharey=True)
for ax, a in zip(axes.flat, sim.AKSIYONLAR[1:]):
    y = egriler[a["ad"]]
    x = np.arange(len(y))
    ax.axvspan(0, a["sure"], color=GRI_BAR, alpha=0.5, lw=0)
    ax.plot(x, y, color=TURUNCU, lw=2)
    ax.set_title(f"{a['ad']} ({a['sure']} dk)", fontsize=9)
    ax.set_xlabel("dakika")
axes[0, 0].set_ylabel("dinlenik nabız üstü\n(atım/dk)"); axes[1, 0].set_ylabel("dinlenik nabız üstü\n(atım/dk)")
axes.flat[-1].axis("off")
fig.suptitle("Nabız modelinin her aksiyon için tahmini (gri alan = seans)", x=0.01, ha="left", fontweight="bold")
plt.tight_layout(); plt.show()


# - Nabız seans başında hızla yükseliyor, seans boyunca bir platoda kalıyor ve seans bitince birkaç
#   dakika içinde iniyor.
# - Koşuda yükselme yürüyüşten çok daha fazla.
# - Sorun bisiklette: Hafif ve orta bisiklet neredeyse aynı eğriyi veriyor. Sıradaki bölüm bunu ele
#   alıyor.


# 2. Bisiklet kalibrasyonu
# ------------------------
#
# Bisiklette adım sayısı eforu iyi yansıtmıyor: hızlı pedal çevirmek bileği daha çok oynatmıyor.
# Model de bu yüzden hafif ve orta bisikleti ayırt edemiyor.  Gerçek bisiklet seanslarıyla kalibre
# ediyoruz:
# 1. Geliştirme kişilerinin gerçek bisiklet seanslarında nabzın dinlenik nabzın ortalama ne kadar
#    üstüne çıktığı ölçülüyor.
# 2. Hafif bisiklet = bu dağılımın %30'luk değeri, orta bisiklet = %70'lik değeri.
# 3. Modelin eğrisi bu hedefe ölçekleniyor. Eğrinin şekli (yükseliş, plato, iniş) modelden, seviyesi
#    gerçek veriden geliyor.


# %%
bisiklet = sim.bisiklet_hedefleri(tablo, kisiler)
model_once = {ad: float(egriler[ad][:next(a["sure"] for a in sim.AKSIYONLAR if a["ad"] == ad)].mean())
              for ad in ("Hafif bisiklet", "Orta bisiklet")}

fig, ax = plt.subplots(figsize=(9, 3.4))
ax.hist(bisiklet["dagilim"], bins=30, color=GRI_BAR)
ax.axvline(bisiklet["hafif"], color=YESIL, lw=2, label=f"hedef: hafif = {bisiklet['hafif']:.0f}")
ax.axvline(bisiklet["orta"], color=TURUNCU, lw=2, label=f"hedef: orta = {bisiklet['orta']:.0f}")
ax.axvline(model_once["Hafif bisiklet"], color=GRI, lw=1.5, ls="--",
           label=f"model (kalibrasyondan önce): hafif {model_once['Hafif bisiklet']:.0f}, orta {model_once['Orta bisiklet']:.0f}")
ax.set_xlabel("seans boyunca ortalama 'dinlenik nabız üstü' (atım/dk)"); ax.set_ylabel("seans sayısı")
ax.set_title(f"Gerçek bisiklet seansları ({bisiklet['seans_sayisi']} seans, geliştirme kişileri)")
ax.legend(frameon=False, loc="upper right", fontsize=9); plt.tight_layout(); plt.show()

egriler, katsayi = sim.bisikleti_kalibre_et(egriler, bisiklet)
print("Ölçek katsayıları:", {k: round(v, 2) for k, v in katsayi.items()})


# Bisiklette saat adımı az saydığı için nabız modeli hafif ve orta bisikleti ayırt edemiyordu;
# ikisine de ~50 diyordu. Gerçek 167 bisiklet seansına baktık: hafif seanslar ~40, yoğun seanslar
# ~60 atım dinlenik nabzın üstünde. Modelin eğrisinin şeklini koruyup yüksekliğini bu değerlere göre
# ayarladık


# Bisiklet simülatörde nasıl kullanılıyor?
# ----------------------------------------
#  Ajan "Hafif bisiklet" ve "Orta bisiklet" önerebiliyor; simülatör de bunların sonucunu yürüyüş ve
#  koşudaki gibi hesaplıyor.
#
# Fark yalnızca simülatörün "bu egzersizde nabız ne kadar yükselir?" sorusunun cevabını nereden
# aldığında:
#
# | Aksiyon | Nabız ne kadar yükselir? |
# |---|---|
# | Yürüyüş, koşu | Nabız modelinin (Random Forest) tahmininden, olduğu gibi |
# | Bisiklet | Eğrinin şekli modelden, yüksekliği gerçek bisiklet seanslarından |
#
# Örneğin hafif bisiklette:
# - Model "nabız dinlenik nabzın ~49 atım üstüne çıkar" diyordu.
# - Gerçek seanslara göre hafif bir bisiklet ~40 atım üstüne çıkarıyor.
# - Simülatörde bu yüzden modelin eğrisini 40'a çektik. Orta bisiklet için aynı şeyi 60'a göre
#   yaptık.
#
# Bundan sonrası bütün aksiyonlarda aynı: nabızdan günün yükü (TRIMP) hesaplanıyor, bu yük
# yorgunluğu (ATL) ve kondisyonu (CTL) değiştiriyor, ajan da bir ödül alıyor.


# 2b. Neden yalnızca bisikleti ayarladık? Gerçek seanslarla karşılaştırma
# -----------------------------------------------------------------------
#
# Yürüyüş ve koşu eğrilerini doğrudan nabız modelinden aldık; yalnızca bisikleti gerçek seanslara
# göre ayarladık. Bu bölüm bu farkın nedenini gerçek seans verisiyle gösteriyor.
#
# Gerçek seans nedir? Katılımcıların Fitbit'inde kayıtlı her egzersiz (yürüyüş, koşu, bisiklet…).
# Her seansın her dakikası için saatin ölçtüğü nabız ve adım var. Burada 14 geliştirme kişisinin
# seansları kullanılıyor; test kişileri (p07, p16) yine dışarıda.
#
# Karşılaştırma nasıl yapıldı? Her seansın gerçek nabzı, modelin aynı dakikalar için tahmin ettiği
# nabızla karşılaştırıldı. Model kopya çekmesin diye kişi bazlı çapraz tahmin kullanıldı:
# 1. 14 kişi, notebook 03'teki 7 kata bölündü (her katta 2 kişi).
# 2. Model her seferinde diğer 12 kişiyle eğitildi ve bu 2 kişinin seanslarını tahmin etti.
#
# Böylece her seans, o kişiyi hiç görmemiş bir modelle tahmin edildi.


# %%
seans_dk, seans = sim.seans_karsilastirmasi(tablo, kisiler)
TUR = {"yuruyus": "Yürüyüş", "kosu": "Koşu", "bisiklet": "Bisiklet"}
seans3 = seans[seans["tur"].isin(TUR)]
goster(pd.DataFrame({
    "seans sayısı": seans3.groupby("tur").size(),
    "kişi sayısı": seans3.groupby("tur")["kisi"].nunique(),
    "ortanca süre (dk)": seans3.groupby("tur")["sure"].median(),
    "ort. adım/dk": seans3.groupby("tur")["adim"].mean().round(0),
    "ort. nabız": seans3.groupby("tur")["nabiz"].mean().round(0),
}).rename(index=TUR).loc[list(TUR.values())])


# Gerçek seans verilerinden örnekler
# ----------------------------------
# Her türden rastgele 5 seans. Her satır gerçek bir egzersiz.
# - Nabız artışı: Seans boyunca ortalama nabız eksi kişinin dinlenik nabzı.
# - Model tahmini: Modelin aynı dakikalar için tahmin ettiği nabız artışı.
# - Hata: Tahmin eksi gerçek. Negatifse model nabzı düşük tahmin etmiş.


# %%
ornek = (seans3.groupby("tur").sample(5, random_state=1)
         .assign(tur=lambda d: d["tur"].map(TUR), baslangic=lambda d: d["baslangic"].dt.strftime("%Y-%m-%d %H:%M")))
ornek = ornek[["kisi", "baslangic", "tur", "sure", "adim", "nabiz", "dinlenik", "fark", "tahmin_fark", "hata"]]
ornek.columns = ["kişi", "başlangıç", "tür", "süre (dk)", "ort. adım/dk", "ort. nabız", "dinlenik nabız",
                 "nabız artışı (gerçek)", "model tahmini", "hata"]
goster(ornek.round(1).reset_index(drop=True))


# Dakika dakika üç gerçek seans
# -----------------------------
# Her tür için tipik bir seans seçildi: modelin hatası o türün ortanca hatasına en yakın olan, 20–45
# dakikalık bir seans.
# - Üst sıra: Saatin her dakika saydığı adım.
# - Alt sıra: Gerçek nabız artışı (mavi) ve modelin tahmini (turuncu, kesikli).


# %%
fig, axes = plt.subplots(2, 3, figsize=(13, 5.2), sharex="col", gridspec_kw={"height_ratios": [1, 1.4]})
for j, (tur, ad) in enumerate(TUR.items()):
    g = seans3[(seans3["tur"] == tur) & seans3["sure"].between(20, 45)]
    hedef = g["hata"].abs().median()
    sid = (g["hata"].abs() - hedef).abs().idxmin()
    d = seans_dk[seans_dk["seans"] == sid]
    x = np.arange(1, len(d) + 1)
    axes[0, j].bar(x, d["adim"], color=GRI_BAR, width=0.85)
    axes[0, j].set_title(f"{ad} · {d['participant_id'].iloc[0]} · {d['zaman'].iloc[0]:%Y-%m-%d %H:%M}", fontsize=10)
    axes[1, j].plot(x, d["fark"], color=MAVI, lw=2, label="gerçek")
    axes[1, j].plot(x, d["tahmin_fark"], color=TURUNCU, lw=2, ls="--", label="model")
    axes[1, j].set_xlabel("seansın dakikası")
axes[0, 0].set_ylabel("adım/dk"); axes[1, 0].set_ylabel("dinlenik nabız üstü\n(atım/dk)")
axes[1, 0].legend(frameon=False, loc="lower right")
plt.tight_layout(); plt.show()


# - Koşu: Model, nabzın seans başındaki hızlı yükselişini doğru yakalıyor. Adım ~160'ta sabitken
#   gerçek nabız seans boyunca yavaşça artmaya devam ediyor (~85'ten ~110'a); model ~87–97'de
#   kalıyor ve seansın sonuna doğru ~10–15 atım düşük tahmin ediyor. Uzun koşularda nabzın zamanla
#   yükselmesi beklenen bir durum; adım değişmediği için model bunu göremiyor.
# - Yürüyüş: Model ortalama seviyeyi yaklaşık tutturuyor (~40–45), ama gerçek nabız çok daha
#   dalgalı. 9–13. dakikalarda gerçek nabız ~67'ye çıkıyor, adım ise pek artmıyor (yokuş ya da
#   merdiven olabilir). 15. dakikada adım sıfıra düşünce gerçek nabız hızla iniyor, model daha yavaş
#   iniyor.
# - Bisiklet: Adım düşük ve düzensiz (10. dakikada neredeyse sıfır), ama gerçek nabız çoğunlukla
#   dinlenik nabzın ~75–85 atım üstünde; kişi pedal çevirmeye devam ediyor. Model adımı takip ettiği
#   için ~50–60'ta kalıyor ve gerçeği yakalayamıyor.


# Bütün seanslar: adım nabzı açıklıyor mu, model gerçeği yakalıyor mu?
# --------------------------------------------------------------------
# Grafikte her nokta bir gerçek seans.
# - Üst sıra: Seansın ortalama adımı ile gerçek nabız artışı. Adım arttıkça nabız da artıyor mu?
# - Alt sıra: Modelin tahmini ile gerçek değer. Noktalar kesikli çizgiye (tam isabet) ne kadar
#   yakın?
#
# *r = Spearman korelasyonu (−1 ile +1 arası).*


# %%
from scipy.stats import spearmanr
fig, axes = plt.subplots(2, 3, figsize=(13, 7.4))
for j, (tur, ad) in enumerate(TUR.items()):
    g = seans3[seans3["tur"] == tur]
    r1 = spearmanr(g["adim"], g["fark"])[0]
    r2 = spearmanr(g["tahmin_fark"], g["fark"])[0]
    ax = axes[0, j]
    ax.scatter(g["adim"], g["fark"], s=12, color=MAVI, alpha=0.35, edgecolor="none")
    ax.set_title(f"{ad} ({len(g)} seans)\nadım ↔ nabız artışı: r = {r1:.2f}", fontsize=10)
    ax.set_xlabel("ortalama adım/dk"); ax.set_ylim(-5, 140)
    ax = axes[1, j]
    ax.scatter(g["tahmin_fark"], g["fark"], s=12, color=TURUNCU, alpha=0.35, edgecolor="none")
    ax.plot([0, 140], [0, 140], color=GRI, lw=1, ls="--")
    ax.set_xlim(-5, 140); ax.set_ylim(-5, 140)
    ax.set_title(f"model ↔ gerçek: r = {r2:.2f}, ort. hata = {g['hata'].abs().mean():.1f}", fontsize=10)
    ax.set_xlabel("modelin tahmini (atım/dk)")
axes[0, 0].set_ylabel("gerçek nabız artışı\n(atım/dk)"); axes[1, 0].set_ylabel("gerçek nabız artışı\n(atım/dk)")
plt.tight_layout(); plt.show()


# %%
ozet_tur = seans3.groupby("tur").apply(lambda g: pd.Series({
    "seans sayısı": len(g),
    "adım ↔ nabız (r)": spearmanr(g["adim"], g["fark"])[0],
    "gerçek ort. artış": g["fark"].mean(),
    "model ort. artış": g["tahmin_fark"].mean(),
    "ort. sapma (model − gerçek)": g["hata"].mean(),
    "ort. mutlak hata": g["hata"].abs().mean(),
    "model ↔ gerçek (r)": spearmanr(g["tahmin_fark"], g["fark"])[0],
})).rename(index=TUR).loc[list(TUR.values())]
ozet_tur["seans sayısı"] = ozet_tur["seans sayısı"].astype(int)
goster(ozet_tur.round(2))


# | | Adım eforu gösteriyor mu? | Model gerçeği yakalıyor mu? | Karar |
# |---|---|---|---|
# | Koşu | Evet, güçlü (r ≈ 0,70) | Evet: sapma yok (≈ 0,0 atım), ort. hata ≈ 9,3, r ≈ 0,67 | Model olduğu gibi kullanılıyor |
# | Yürüyüş | Orta (r ≈ 0,41) | Ortalama doğru (sapma ≈ +0,7), ama seans seans sıralama zayıf (r ≈ 0,31) | Model olduğu gibi kullanılıyor |
# | Bisiklet | Hayır (r ≈ −0,12) | Hayır: ortalamada tutuyor (sapma ≈ +0,4), ama ort. hata ≈ 17 (yürüyüşün ~2 katı) ve r < 0: hangi seansın daha yoğun olduğunu ayırt edemiyor | Gerçek seanslara göre ayarlandı (Bölüm 2) |


# 3. Simülatöre gerçekçi değişkenlik: modelin seans bazında hatası
# ----------------------------------------------------------------
#
# Simülatör yükü nabız modeliyle hesaplıyor. Model sadece adıma bakıyor; havayı, yokuşu, uykuyu
# bilmiyor. Bu yüzden 30 dakikalık koşu için her gün aynı yükü söylüyordu: hep 48. Bu gerçekçi
# değil.
#
# Gerçek hayatta aynı 30 dakikalık koşu her gün aynı yükü vermez: hava, yokuş, gün içi yorgunluk
# değişir. Simülatör hep aynı yükü verirse ajan gerçekçi olmayan, fazla "kesin" bir dünyada öğrenir.
#
# Çözüm: Nabız modelinin seans bazında ne kadar yanıldığını ölçüp simülatöre bu kadar rastgelelik
# ekliyoruz.
#
# 1. 14 geliştirme kişisinin 2161 gerçek egzersiz seansı alındı.
#
# 2. Her seansın yükü iki şekilde hesaplandı:
# Gerçek yük: Saatin ölçtüğü gerçek nabızdan.
# Tahmin edilen yük: Nabız modelinin aynı seans için tahmininden. Model o kişiyi hiç görmemişti (7
# katlı düzen).
#
# 3. Her seans için oran = gerçek yük / tahmin edilen yük hesaplandı.
#
# Simülatörde her seansın yükü, beklenen yük × bu dağılımdan rastgele seçilen bir oran olarak
# hesaplanıyor.


# %%
seans_hata = sim.seans_hata_orani(seans_dk)      # Bölüm 2b'deki çapraz tahminler (7 kat)
oran = np.array(seans_hata["oranlar"])
fig, ax = plt.subplots(figsize=(9, 3.2))
ax.hist(np.clip(oran, 0, 4), bins=40, color=MAVI)
ax.axvline(1, color=GRI, lw=1.5, ls="--")
ax.set_xlabel("gerçek TRIMP / tahmin edilen TRIMP  (1 = tam isabet)"); ax.set_ylabel("seans sayısı")
ax.set_title(f"Nabız modelinin seans bazında hatası ({seans_hata['seans_sayisi']} seans, 14 kişi, 7 katlı çapraz tahmin)")
plt.tight_layout(); plt.show()
print(f"Ortanca oran: {seans_hata['medyan']:.2f}   |   seansların yarısı {np.percentile(oran, 25):.2f}–{np.percentile(oran, 75):.2f} arasında")


# - Ortanca ~1 (0,98). Model seans yükünü sistematik olarak fazla ya da az tahmin etmiyor.
# - Dağılım geniş. Seansların yarısı beklenen yükün 0,67–1,36 katı; bazı seanslar beklenenden yarı
#   yarıya hafif, bazıları iki kat ağır geçiyor. Simülatördeki "aynı aksiyon, farklı günlerde farklı
#   yük" değişkenliği buradan geliyor.
#
# Simülatörde nerede ve nasıl kullanılıyor?
# Bu 2161 oran kalibrasyon dosyasına kaydediliyor. Simülatör her gün, kişi egzersizi yaptıysa:
#
#
# seansın yükü = beklenen yük × (2161 orandan rastgele seçilen biri)
#
# Örnek (04, Bölüm 8): Orta profilden bir kullanıcıya "hafif koşu" önerildi. Beklenen yük 47,9 idi.
# Simülatör rastgele ~1,9 oranını seçti, gerçekleşen yük 91,7 oldu: o gün koşu beklenenden çok ağır
# geçti. Ertesi gün aynı koşu oranı 0,7 gelirse ~34 olur.
#
# Ajan bunu nasıl yaşıyor? Ajan öneriyi yaparken sadece beklenen yükü "biliyor" (aslında deneyimle
# öğreniyor). Gerçekleşen yükü ancak ertesi sabah yorgunluğa bakarak görüyor. Binlerce bölüm boyunca
# "bu öneri bazen beklenenden ağır geçiyor" bilgisini öğreniyor ve sınıra dayanan önerilerden
# kaçınıyor.


# 4. Üç kullanıcı profili
# -----------------------
#
# Geliştirme kişilerini ortalama kondisyonlarına (CTL) göre gruplayarak oluşturuyoruz:
# - Az aktif: CTL < 50
# - Orta: CTL 50–80
# - Sporcu: CTL > 80


# %%
profil_uyeleri, ctl = sim.profiller(kisiler)
sirali = ctl.sort_values()
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.bar(sirali.index, sirali.values, color=[PROFIL_RENK[profil_uyeleri[p]] for p in sirali.index], width=0.65)
for esik in (50, 80):
    ax.axhline(esik, color=GRI, lw=1, ls="--")
from matplotlib.patches import Patch
ax.set_ylabel("ortalama CTL (kondisyon)")
ax.legend(handles=[Patch(color=r, label=a) for a, r in PROFIL_RENK.items()], frameon=False, ncol=3, loc="upper left")
ax.set_title("Geliştirme kişilerinin kondisyonu ve profilleri"); plt.tight_layout(); plt.show()


# Her çubuk, o kişinin ortalama CTL'si (kondisyonu), yani notebook 02'de hesapladığımız günlük CTL
# değerlerinin ortalaması. Hesap zinciri şöyle:
#
# 1. Dakikalık nabız → günlük TRIMP. Her gün, nabzın ne kadar yükseldiğine göre o günün yükü
#    hesaplandı.
# 2. Günlük TRIMP → günlük CTL. Banister modeliyle son ~42 günün ağırlıklı ortalama yükü bulundu:
#    kişinin kondisyonu.
# 3. Günlük CTL → ortalama CTL. Kişinin geçerli günlerindeki (nabız kaydı yeterli olan) CTL
#    değerlerinin ortalaması alındı. Kişi başına 63–151 gün var.
#
# Sonuç olarak profiller:
#
# | Profil | Kural | Kişiler |
# |---|---|---|
# | Az aktif | CTL < 50 | p05, p09, p14 |
# | Orta | CTL 50–80 | p01, p03, p04, p06, p10, p11, p12, p13 |
# | Sporcu | CTL > 80 | p02, p08, p15 |
#
# Profillerdeki kişiler gerçek; grup sınırlarını (50 ve 80) biz belirledik. Örneğin "sporcu" uydurma
# bir kullanıcı değil, verideki en yüksek kondisyonlu üç kişi.


# Her simüle kullanıcı nasıl oluşturuluyor?
# -----------------------------------------
# Her bölümün başında:
# 1. Bir profil seçiliyor.
# 2. O profilden gerçek bir kişi rastgele seçiliyor (kaynak kişi).
# 3. Kaynak kişinin değerleri alınıyor ve küçük rastgele farklar ekleniyor:
#    - dinlenik nabız ± ~2
#    - maks. nabız ± ~3
#    - başlangıç kondisyonu %85–115
#
# Böylece ajan tek bir kişiyi değil, her profilden birçok farklı kişiyi görüyor.
#
# 5. Günlük yaşam yükü, uyku ve dinlenik nabız
# --------------------------------------------
#
# İnsanlar egzersiz yapmasa da gün içinde hareket eder: işe gitmek, merdiven, ev işi. Bu da TRIMP'e
# katkı yapar. Her kişi için egzersiz dışı dakikaların günlük TRIMP'i ve gece uyku süreleri veriden
# alınıyor. Simülatör her gün bu gerçek günlerden birini rastgele seçiyor.


# %%
kisi_param = sim.kisi_parametreleri(tablo, kisiler)
ozet = pd.DataFrame([{
    "kişi": p, "profil": profil_uyeleri[p], "dinlenik nabız": round(v["dinlenik_nabiz"]),
    "maks. nabız": round(v["maks_nabiz"]), "ort. CTL": round(v["CTL_ort"]),
    "günlük yaşam yükü (ort. TRIMP)": round(np.mean(v["yasam_yuku"]), 1),
    "uyku (ort. saat)": round(np.mean(v["uyku_saat"]), 1), "uyku kaynağı": v["uyku_kaynak"], "gün sayısı": len(v["yasam_yuku"]),
} for p, v in kisi_param.items()]).sort_values(["profil", "ort. CTL"]).set_index("kişi")
goster(ozet)


# Dikkat edilecekler:
# - Sporcuların günlük yaşam yükü düşük (~25), ama CTL'leri çok yüksek (105–139). Kondisyonları
#   neredeyse tamamen egzersizden geliyor. Bu yüzden simülatörde dinlenen bir sporcunun kondisyonu
#   hızla düşüyor; ajan için en zor profil bu.
#
#
# Dinlenik nabız ve form ilişkisi
# -------------------------------
# Sporda yorgunluğun klasik işaretlerinden biri, sabah dinlenik nabzın kişinin normalinin üstüne
# çıkmasıdır. Bu ilişki bizim veride var mı?


# %%
ri, nokta = sim.dinlenik_nabiz_iliskisi(kisiler)
kutu = pd.cut(nokta["TSB_onceki"], bins=[-80, -20, -10, 0, 10, 20, 80])
ort = nokta.groupby(kutu, observed=True)["sapma"].agg(["mean", "count"])
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.bar(range(len(ort)), ort["mean"], color=[TURUNCU if v > 0 else MAVI for v in ort["mean"]], width=0.6)
ax.set_xticks(range(len(ort)), [f"{i.left:.0f} – {i.right:.0f}\n(n={n})" for i, n in zip(ort.index, ort["count"])])
ax.axhline(0, color=GRI, lw=1)
ax.set_xlabel("önceki günün formu (TSB)"); ax.set_ylabel("dinlenik nabız sapması\n(kişinin ortalamasına göre)")
ax.set_title("Toplu bakış (12 kişi birlikte): form düştükçe ertesi sabah dinlenik nabız hafifçe yükseliyor"); plt.tight_layout(); plt.show()
print(f"Eğim: TSB'deki her 10 birimlik düşüş, dinlenik nabzı ~{-ri['egim'] * 10:.2f} atım artırıyor "
      f"(r = {ri['r']:.2f}, p = {ri['p']:.0e}, n = {ri['n']})")


# Yorum: İlişki beklenen yönde ve anlamlı, ama küçük: TSB −30'a düşse dinlenik nabız ortalama ~0,75
# atım artıyor. Simülatör bu eğimi ve etrafındaki doğal dalgalanmayı (~2,3 atım) kullanıyor.


# Kişi bazında test: bu ilişki herkeste var mı?
# ---------------------------------------------
# Yukarıdaki grafik 12 kişinin günlerini tek havuzda topluyor. Bu sonuç birkaç kişinin güçlü
# etkisinden de çıkıyor olabilir. Bu yüzden aynı ilişkiyi her kişi için ayrı ayrı test ediyoruz:
# kişinin kendi günlerinde, önceki günün formu (TSB) ile ertesi sabahki dinlenik nabız sapması
# arasındaki korelasyon.
#
# *Beklenen yön negatif (−): form düştükçe dinlenik nabız yükselmeli.*


# %%
kb = sim.dinlenik_nabiz_kisi_bazli(kisiler)

def kb_sonuc(r, p):
    if p >= 0.05:
        return "anlamsız"
    return "beklenen yönde, anlamlı" if r < 0 else "ters yönde, anlamlı"

kb_tablo = pd.DataFrame({
    "profil": [profil_uyeleri[k] for k in kb.index], "gün": kb["gun"],
    "r": kb["r"].round(2), "p değeri": kb["p"].map(lambda v: f"{v:.0e}" if v < 0.001 else f"{v:.2f}"),
    "TSB 30 düşerse dinlenik nabız (atım)": (-30 * kb["egim"]).round(2),
    "sonuç": [kb_sonuc(r, p) for r, p in zip(kb["r"], kb["p"])],
}).sort_values("r")
goster(kb_tablo)


# %%
from scipy.stats import binomtest
sirali = kb["r"].sort_values()
fig, ax = plt.subplots(figsize=(9, 3.6))
renk = [MAVI if p < 0.05 else GRI_BAR for p in kb.loc[sirali.index, "p"]]
ax.bar(sirali.index, sirali.values, color=renk, width=0.65)
ax.axhline(0, color=GRI, lw=1)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=MAVI, label="anlamlı (p < 0,05)"), Patch(color=GRI_BAR, label="anlamsız")],
          frameon=False, loc="lower right")
ax.set_ylabel("r (TSB ↔ dinlenik nabız)")
ax.set_title("Kişi bazında: ilişki yalnızca iki kişide belirgin"); plt.tight_layout(); plt.show()

negatif = int((kb["r"] < 0).sum())
print(f"Beklenen yönde (r < 0): {negatif}/{len(kb)} kişi   |   anlamlı olarak beklenen yönde: "
      f"{int(((kb['r'] < 0) & (kb['p'] < 0.05)).sum())} kişi   |   anlamlı olarak ters yönde: "
      f"{int(((kb['r'] > 0) & (kb['p'] < 0.05)).sum())} kişi")
print(f"İşaret testi ({negatif}/{len(kb)} tesadüf olabilir mi?): p = {binomtest(negatif, len(kb), 0.5).pvalue:.2f}")
for cikar in (["p09"], ["p09", "p08"]):
    ri2, _ = sim.dinlenik_nabiz_iliskisi([k for k in kisiler if k not in cikar])
    print(f"Havuz, {' ve '.join(cikar)} çıkarılınca: r = {ri2['r']:.3f}, p = {ri2['p']:.3f}, n = {ri2['n']}")


# - 12 kişiden 9'unda yön beklendiği gibi, ama ilişki yalnızca 2 kişide (p09, p08) anlamlı. Ters
#   yönde anlamlı çıkan kimse yok.
# - Havuzdaki güçlü p değeri büyük ölçüde bu iki kişiden geliyor. İkisi çıkarılınca kalan 10 kişide
#   ilişki neredeyse sıfır.
# - Kişi bazında bakınca genel bir ilişki kanıtlanmış değil (işaret testi anlamsız).
#
# Sonuç: "Form düşünce ertesi sabah dinlenik nabız yükselir" ilişkisi herkes için geçerli değil.
# Bazı kişilerde belirgin, çoğunda yok. Literatürde de dinlenik nabzın yorgunluğa tepkisinin kişiden
# kişiye çok değiştiği belirtiliyor.
#
# Simülatör için anlamı: Simülatör herkese aynı (toplu) eğimi kullanıyor. Etki zaten çok küçük (TSB
# −30'da ~0,75 atım), yani simülatördeki dinlenik nabız sapması çoğunlukla gürültü; ajan bu sinyale
# fazla güvenmemeli. Bu bir basitleştirme. Her sanal kullanıcıya kaynak kişisinin kendi eğimini
# veren alternatifi ayrı bir notebook'ta denedik: 04b_deneme_kisiye_ozel_dinlenik_nabiz.ipynb.
#
# 6. Kalibrasyonun kaydedilmesi
# -----------------------------
# Yukarıdaki her şey tek bir dosyaya kaydediliyor (`modeller/simulator_kalibrasyon.json`). Simülatör
# her açıldığında bu dosyayı okuyor.


# %%
sim.kalibrasyonu_kaydet({
    "aksiyon_egrileri": {k: np.round(v, 2).tolist() for k, v in egriler.items()},
    "bisiklet": {k: v for k, v in bisiklet.items() if k != "dagilim"}, "bisiklet_katsayi": katsayi,
    "seans_hata": seans_hata, "profil_uyeleri": profil_uyeleri, "kisiler": kisi_param,
    "dinlenik_nabiz_iliskisi": ri,
})
print("Kaydedildi:", sim.KALIBRASYON)


# 7. Varsayımlar: veride olmayan davranışlar
# ------------------------------------------
#
#  Neyin veriden, neyin varsayımdan geldiğini ayırmak önemli:
#
# | Veriden (geliştirme katılımcıları) | Varsayım (aşağıda açıkça) |
# |---|---|
# | Aksiyonların adım profilleri | Motivasyonun nasıl değiştiği |
# | Nabız tepkisi (nabız modeli) + bisiklet kalibrasyonu | Egzersizi tamamlama olasılığı |
# | Seans yükündeki değişkenlik | Ödül katsayıları |
# | Profiller, günlük yaşam yükü, uyku | Risk kurallarının bir kısmı |
# | Form ile dinlenik nabız ilişkisi | |
# | Yük → yorgunluk/kondisyon (Banister, literatür) | |
#
# 7.1 Egzersizi tamamlama olasılığı
# ---------------------------------
# Önerilen egzersiz her zaman yapılmaz.
#
# $$p_{\text{tamamla}} = 0{,}30 + 0{,}65 \times \text{motivasyon} \;-\; \underbrace{0{,}015 \times
# (-10 - TSB)}_{\text{yalnızca } TSB < -10} \;-\; \underbrace{0{,}10}_{\text{uyku} < 6 \text{ sa}}
# \;-\; \underbrace{0{,}05}_{\text{yüksek yoğunluk}}$$
#
# Sonuç 0,05 ile 0,97 arasına kırpılıyor. Örnekler:
# - Motivasyonu 0,6 olan, dinç ve iyi uyumuş biri: ~%69 olasılıkla yapar.
# - Aynı kişi çok yorgunsa (TSB −30): olasılık ~%39'a düşer.
#
# 7.2 Motivasyon (0–1)
# --------------------
# | Olay | Etki |
# |---|---|
# | Önerilen egzersiz yapıldı | +0,04 |
# | Önerilen egzersiz yapılmadı | −0,03 |
# | Dinlenme günü | Motivasyon yavaşça 0,6'ya geri döner |
# | Kişi yorgunken (TSB < −15) orta/yüksek egzersiz önerildi | −0,05 (ek) |
#
# 7.3 Risk kuralları
# ------------------
# Bir öneri aşağıdakilerden biri olursa riskli sayılıyor.
# - Form (TSB) −20'nin altındayken orta veya yüksek yoğunluk (eğitim verisinde günlerin ~%5'i bu
#   kadar düşük)
# - Form −10'un altındayken yüksek yoğunluk
# - Dinlenik nabız normalin 5+ atım üstündeyken yüksek yoğunluk
# - Tahmini tepe nabız maks. nabzın %90'ını aşıyor
#
#
#
# 7.4 Ödül
# --------
# $$\text{ödül} = 2{,}0 \times \Delta CTL \;+\; 0{,}3 \times \text{tamamlandı} \;-\; 0{,}15 \times
# \max(0,\, -20 - TSB) \;-\; 1{,}0 \times \text{riskli}$$
#
# | Bileşen |             |
# |---|---|
# | Kondisyondaki günlük değişim (ΔCTL) | "kondisyon gelişimini desteklerken" |
# | Egzersiz tamamlandıysa bonus | "egzersiz tamamlamayı" |
# | Form −20'nin altına indikçe artan ceza | "aşırı yorgunluk artışını cezalandıracak" |
# | Riskli öneri cezası | "riskli egzersiz seçimlerini cezalandıracak" |


# %%
goster(pd.DataFrame([{"grup": g, "ad": k, "değer": v} for g, d in
              (("tamamlama/motivasyon", sim.VARSAYIMLAR), ("ödül", sim.ODUL), ("risk", sim.RISK))
              for k, v in d.items()]).set_index(["grup", "ad"]))


# 8. Bir gün adım adım
# --------------------
#
# Simülatörü açıp orta profilden bir kullanıcıyla tek bir günü izleyelim. Ajanın yerine biz "Hafif
# koşu" öneriyoruz.


# %%
env = sim.ExerciseEnv(profil="Orta")
gozlem, bilgi_kisi = env.reset(seed=7)
k = bilgi_kisi["kisi"]
print(f"Kullanıcı: {k['profil']} profili (kaynak kişi {k['kaynak_kisi']}), "
      f"dinlenik nabız {k['dinlenik_nabiz']:.0f}, maks. nabız {k['maks_nabiz']:.0f}\n")
print("① SABAH DURUMU (ajanın gördüğü):")
for ad, deger in zip(env.GOZLEM_ADLARI, gozlem):
    print(f"   {ad:18s} {deger:7.2f}")

aksiyon = sim.AKSIYON_ADLARI.index("Hafif koşu")
beklenen, tepe = env.seans_yuku(aksiyon)
print(f"\n② ÖNERİ: {sim.AKSIYON_ADLARI[aksiyon]}")
print(f"   Bu kişi için beklenen seans yükü: {beklenen:.1f} TRIMP, tahmini tepe nabız: {tepe:.0f}")
print(f"③ RİSKLİ Mİ? {env.riskli_mi(aksiyon) or 'hayır'}")
print(f"④ YAPMA OLASILIĞI: %{env.tamamlama_olasiligi(aksiyon) * 100:.0f}")

gozlem2, odul, _, _, kayit = env.step(aksiyon)
print(f"\n⑤–⑥ YAPILDI MI? {'evet' if kayit['yapildi'] else 'hayır'}  |  seans yükü {kayit['seans_yuku']:.1f} "
      f"+ günlük yaşam {kayit['yasam_yuku']:.1f} = toplam {kayit['toplam_yuk']:.1f} TRIMP")
print(f"⑦ GÜNCELLEME: ATL {kayit['ATL_once']:.1f} → {kayit['ATL']:.1f}  |  CTL {kayit['CTL_once']:.1f} → {kayit['CTL']:.1f}  "
      f"|  TSB {kayit['TSB_once']:.1f} → {kayit['TSB']:.1f}  |  motivasyon → {kayit['motivasyon']:.2f}")
print(f"⑧ ÖDÜL: {odul:.2f}  =  " + "  ".join(f"{k.replace('odul_', '')} {v:+.2f}" for k, v in kayit.items() if k.startswith("odul_")))


# *Not: Seans yükü beklenenden (47,9) yüksek çıktı (91,7), çünkü simülatör Bölüm 3'teki seans hata
#  oranı dağılımından rastgele bir oran seçti (burada ~1,9). Aynı aksiyon başka bir gün beklenenden
#  hafif de geçebilir.*
#
# 9. Kontrol: simülatör mantıklı davranıyor mu?
# ---------------------------------------------
#
# Ajanları eğitmeden önce simülatörün sağduyuya uygun davrandığından emin olmalıyız. Bunun için
# birkaç sabit stratejiyi 60 gün boyunca oynatıyoruz:
#
# | Strateji | Beklenen davranış |
# |---|---|
# | Hep dinlen | Kondisyon erimeli, yorgunluk düşmeli |
# | Hep hafif yürüyüş | Az değişim, düşük risk |
# | Hep yoğun koşu | Yorgunluk patlamalı, motivasyon ve tamamlama düşmeli, riskli öneriler artmalı |
# | Rastgele | Karışık |
# | Basit kural | Yorgunsa dinlen, dinçse koş, arada tempolu yürü. En dengeli sonuç olmalı. |
#
# Önce tek bir kullanıcıda (orta profil) 60 günün nasıl geçtiğine bakalım.


# %%
politikalar = {
    "Hep dinlen": lambda o, e: 0,
    "Hep hafif yürüyüş": lambda o, e: 1,
    "Hep yoğun koşu": lambda o, e: sim.AKSIYON_ADLARI.index("Yoğun koşu"),
    "Rastgele": lambda o, e: int(e.np_random.integers(len(sim.AKSIYONLAR))),
    "Basit kural": lambda o, e: (0 if o[2] < -10 else
                                 sim.AKSIYON_ADLARI.index("Hafif koşu") if o[2] > 5 else
                                 sim.AKSIYON_ADLARI.index("Tempolu yürüyüş")),
}
fig, axes = plt.subplots(2, 5, figsize=(15, 5.5), sharex=True, sharey="row")
for j, (ad, pol) in enumerate(politikalar.items()):
    df = sim.bolum_oynat(sim.ExerciseEnv(profil="Orta"), pol, seed=3)
    ax = axes[0, j]
    ax.plot(df["gun"], df["ATL"], color=TURUNCU, lw=2, label="ATL (yorgunluk)")
    ax.plot(df["gun"], df["CTL"], color=MAVI, lw=2, label="CTL (kondisyon)")
    ax.set_title(ad, fontsize=10)
    ax2 = axes[1, j]
    ax2.bar(df["gun"], df["TSB"], color=[TURUNCU if v < -20 else GRI_BAR for v in df["TSB"]], width=0.9)
    ax2.axhline(-20, color=TURUNCU, lw=1, ls="--")
    ax2.set_xlabel("gün")
axes[0, 0].set_ylabel("TRIMP"); axes[1, 0].set_ylabel("TSB (form)")
axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
fig.suptitle("Aynı kullanıcı (orta profil), beş farklı strateji, 60 gün   ·   turuncu çubuk = aşırı yorgun gün (TSB < −20)",
             x=0.01, ha="left", fontweight="bold")
plt.tight_layout(); plt.show()


# - Hep dinlen: Yorgunluk (turuncu) hızla, kondisyon (mavi) yavaşça düşüyor. Banister modelinin
#   öngördüğü gibi.
# - Hep yoğun koşu: İlk günlerde yorgunluk kondisyonun çok üstüne fırlıyor ve form −20'nin altına
#   iniyor (turuncu çubuklar). Sonrasında kişi yorgunken önerilen koşuların bir kısmını yapmadığı
#   için yorgunluk dalgalı seyrediyor ve kondisyon pek artmıyor. Bu tek kullanıcıda aşırı yorgun gün
#   az; 30 kullanıcının ortalamasında (aşağıdaki tablo) en çok aşırı yorgun gün bu stratejide.
# - Basit kural: Yorgunluk ve kondisyon birbirine yakın seyrediyor, form çoğunlukla güvenli bölgede.
#
# Tek bir kullanıcı şansa bağlı olabilir. Şimdi her profilden 30 farklı kullanıcıyla (30 farklı
# seed) ortalama sonuçlara bakalım.


# %%
satirlar = []
for ad, pol in politikalar.items():
    for profil in ["Az aktif", "Orta", "Sporcu"]:
        for seed in range(30):
            df = sim.bolum_oynat(sim.ExerciseEnv(profil=profil), pol, seed=seed)
            satirlar.append({"strateji": ad, "profil": profil, **sim.bolum_ozeti(df)})
kontrol = pd.DataFrame(satirlar)
metrik = {"toplam_odul": "toplam ödül", "kondisyon_kazanimi": "kondisyon kazanımı (ΔCTL)",
          "yorgunluk_degisimi": "yorgunluk değişimi (ΔATL)", "asiri_yorgun_gun": "aşırı yorgun gün",
          "riskli_oneri_orani": "riskli öneri oranı", "tamamlama_orani": "tamamlama oranı",
          "son_motivasyon": "son motivasyon"}
ozet = kontrol.groupby(["profil", "strateji"])[list(metrik)].mean().rename(columns=metrik)
goster(ozet.round(2))


# Beklentiler tutuyor mu?
# - ✅ Hep dinlen: Her profilde kondisyon kaybı en büyük, risk sıfır.
# - ✅ Hep yoğun koşu: Aşırı yorgun gün ve riskli öneri en yüksek; tamamlama oranı ve motivasyon
#   düşük (az aktif ve orta profilde tamamlama %47–49).
# - ✅ Basit kural: Az aktif ve orta profilde en yüksek toplam ödül; risk neredeyse sıfır.
# - ⚠️ Sporcu profilinde bütün stratejilerin kondisyonu düşüyor. Sporcuların gerçek kondisyonu günde
#   birden fazla ya da çok uzun antrenmanlardan geliyor; simülatörde günde tek seans var. Bu profil
#   ajan için "kondisyonu olabildiğince koru" problemine dönüşüyor. Raporda sınırlılık olarak
#   belirtilmeli.
#
# 10. Ödül katsayılarının seçimi
# ------------------------------
#
# İlk denemede katsayılar kondisyon = 1,0, tamamlama = 0,5 idi.
#
# Sorun şuydu: "hep hafif yürüyüş" neredeyse en iyi strateji çıkıyordu. Tamamlama bonusu (60 gün ×
# 0,5) kondisyon artışını bastırıyor ve ajanı "hep kolay şeyler öner" stratejisine itiyordu.Üç
# seçenek karşılaştırıldı (az aktif + orta profil, 30'ar kullanıcı):


# %%
secenekler = [{"kondisyon": 1.0, "tamamlama": 0.5}, {"kondisyon": 2.0, "tamamlama": 0.3},
              {"kondisyon": 3.0, "tamamlama": 0.2}]
sutunlar = {}
for odul in secenekler:
    sonuc = {}
    for ad, pol in politikalar.items():
        toplam = [sim.bolum_ozeti(sim.bolum_oynat(sim.ExerciseEnv(profil=p, odul=odul), pol, seed=s))["toplam_odul"]
                  for p in ("Az aktif", "Orta") for s in range(30)]
        sonuc[ad] = np.mean(toplam)
    sutunlar[f"kondisyon {odul['kondisyon']}, tamamlama {odul['tamamlama']}"] = sonuc
karsilastirma = pd.DataFrame(sutunlar).round(1)
goster(karsilastirma)


# %%
sira = karsilastirma.rank(ascending=False).astype(int)
print("Stratejilerin sırası (1 = en yüksek ödül):")
goster(sira)


# Seçim: kondisyon = 2,0, tamamlama = 0,3.
# - İlk ayarda "hep hafif yürüyüş" ile basit kural arasındaki fark çok küçük. Ajan kolay yola
#   kaçabilir.
# - 2,0 / 0,3'te basit kural açık ara önde (21,1). Hep hafif yürüyüş (11,7) ve rastgele (11,0) aynı
#   seviyede, basit kuralın çok gerisinde. Yoğun koşu ve dinlenme ise negatif kalıyor. Yani ödül hem
#   "hiçbir şey yapmamayı" hem "aşırı yüklenmeyi" cezalandırıyor, ve dengeli çalışmayı
#   ödüllendiriyor.
# - 3,0 / 0,2'de kondisyon o kadar ağır basıyor ki rastgele strateji bile hafif yürüyüşün çok üstüne
#   çıkıyor; yorgunluk cezası görece önemsizleşiyor.
#
# Bu bir başlangıç ayarı. RL adımında ajanların davranışına göre tekrar gözden geçirilecek.
#
# > Not: Bu seçim sabit stratejilerle yapıldı. RL ajanlarının eğitiminde aşırı yorgunluk cezası 2,0
#   kullanılıyor; küçük cezada ajan kondisyon kazanmak için kullanıcıyı fazla zorluyor. Simülatörün
#   varsayılan değeri 0,15'tir.
#
# Gymnasium uyumluluk kontrolü
# ----------------------------
# Gymnasium'un kendi kontrol aracı, ortamın standart arayüze (reset, step, gözlem ve aksiyon
# uzayları) uyup uymadığını test ediyor. Q-Learning ve DQN kütüphaneleri bu arayüzü bekliyor.


# %%
from gymnasium.utils.env_checker import check_env
check_env(sim.ExerciseEnv(), skip_render_check=True)
print("✓ ExerciseEnv, Gymnasium arayüzüne uygun")


# 11. Özet
# --------
#
# Ne kurduk? Künye 4.2'deki `ExerciseEnv`: 60 günlük, üç profilli, Gymnasium uyumlu bir sanal
# kullanıcı.
#
# Simülatör gerçek veriye nerede dayanıyor?
# - Nabız tepkisi: Notebook 03'teki Random Forest; bisiklet gerçek seanslarla kalibre edildi.
# - Yük → yorgunluk/kondisyon: Banister modeli (notebook 02).
# - Kişiler: 14 geliştirme katılımcısından türetilen profiller, günlük yaşam yükleri ve uyku
#   süreleri.
# - Gerçekçi belirsizlik: Modelin seans bazındaki gerçek hatası.
# - Dinlenik nabız: Formla ilişkisi veriden ölçüldü (12 kişi; p12 ve p13'ün günlük dinlenik nabız
#   verisi yok, onlara da bu ortak ilişki uygulanıyor).
# - Test katılımcıları (p07, p16) hiçbir yerde kullanılmadı.
#
# Varsayımlar (açıkça tanımlı, raporda belirtilmeli): motivasyon, tamamlama olasılığı, ödül
# katsayıları, risk eşiklerinin bir kısmı.
#
# Kontrol: Sabit stratejiler sağduyuya uygun sonuç veriyor. Hep dinlenmek kondisyonu eritiyor, hep
# yoğun çalışmak aşırı yorgunluk ve risk üretiyor, dengeli bir kural en iyi sonucu veriyor.
#
# Sınırlılıklar:
# - Sporcu profili günde tek seansla kondisyonunu koruyamıyor.
# - Motivasyon modeli varsayıma dayanıyor.
# - p12'nin profili belirsiz: p12'nin maks. nabzı ölçülmemiş, Tanaka formülüyle tahmin edildi.
#   Formülün ±10 atımlık olası hatası toplam yükü %25–35 değiştirebiliyor; bu da p12'nin CTL'sini
#   (≈67) az aktif / sporcu sınırlarına yaklaştırabilir (notebook 01, Bölüm 1).
# - p12'nin uykusu ölçülmedi, kendi beyanı: Fitbit gece uykusunu kaydetmediği için anket kullanıldı;
#   anket tam saat olarak dolduruluyor ve Fitbit kadar hassas değil (notebook 01, Bölüm 10).
# - Simülasyondaki başarı gerçek kullanıcılar için kanıt değildir (künye 7.2).
#
# Sonraki adımlar
# ---------------
# 1. Güvenlik filtresi: Bölüm 7.3'teki kurallara göre riskli öneriyi daha güvenli bir aksiyona
#    çevirecek.
# 2. RL ajanları: Q-Learning ve DQN bu simülatörde eğitilecek; rastgele ve kural tabanlı
#    stratejilerle aynı senaryolarda karşılaştırılacak (künye 5.2).
