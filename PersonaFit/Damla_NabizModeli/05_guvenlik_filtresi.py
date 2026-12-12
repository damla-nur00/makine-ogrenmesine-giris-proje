# 05 · Güvenlik filtresi
# ======================
#
# Neden güvenlik filtresi?
# ------------------------
# RL ajanı deneme yanılmayla öğrenir; özellikle eğitimin başında rastgele ve riskli öneriler yapar.
# Gerçek bir kullanıcıya "çok yorgunken yoğun koşu" önerilmemeli. Künye bu yüzden ajanın yanına
# kural tabanlı bir güvenlik filtresi koyuyor (künye 4.2).
#
# Filtre, notebook 04'teki akışın ③ numaralı adımı:
# ① Sabah durumu ─► ② Ajan öneri seçer ─► ③ GÜVENLİK FİLTRESİ ─► ④ Kullanıcı yapıyor mu? ─► …
# Ajan ne önerirse önersin, kullanıcıya ulaşan öneri filtreden geçiyor. Öneri güvenliyse olduğu gibi
# kalıyor; riskliyse daha hafif ve güvenli bir öneriyle değiştiriliyor.
#
# Bu notebook'ta
# --------------
# 1. Kurallar: neyi riskli sayıyoruz?
# 2. Filtre nasıl karar veriyor? Örnek durumlar
# 3. Bir kullanıcının 60 günü: filtresiz ve filtreli
# 4. Deney 1: Filtre riski ne kadar azaltıyor, bedeli ne?
# 5. Deney 2: Maks. nabzı formülle tahmin edilen kişiler (p12, p15)
# 6. Ödül: Riskli öneri cezası ajanın önerisine bakmalı (karar)
# 7. Özet
#
# > Test katılımcıları (p07, p16) burada da kullanılmıyor; bütün sanal kullanıcılar 14 geliştirme
#   kişisinden türetiliyor (notebook 04).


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

MAVI, TURUNCU, GRI, GRI_BAR = "#257de0", "#f47230", "#666666", "#c9d6e3"
plt.rcParams.update({
    "figure.dpi": 110, "font.size": 10, "axes.grid": True, "grid.color": "#e6e6e6",
    "axes.edgecolor": "#e6e6e6", "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.axisbelow": True,
    "xtick.color": GRI, "ytick.color": GRI, "axes.labelcolor": GRI,
})
import simulator as sim
AD = sim.AKSIYON_ADLARI


# 1. Kurallar: neyi riskli sayıyoruz?
# -----------------------------------
# Kurallar notebook 04'teki (Bölüm 7.3) risk kurallarının aynısı. Simülatör bir önerinin riskli olup
# olmadığını bu kurallarla ölçüyor ("güvenlik ihlali oranı", künye 7.2); filtre de aynı kurallarla
# riskli öneriyi engelliyor.
#
# | Kural | Neden |
# |---|---|
# | Form (TSB) −20'nin altındayken orta veya yüksek yoğunluk | Kişi çok yorgun; geliştirme verisinde günlerin yalnızca ~%5'i bu kadar düşük |
# | Form −10'un altındayken yüksek yoğunluk | Yorgunken ağır antrenman sakatlık ve aşırı yorgunluk riski |
# | Sabah dinlenik nabız normalin 5+ atım üstündeyken yüksek yoğunluk | Klasik yorgunluk / hastalık işareti |
# | Tahmini tepe nabız maks. nabzın %90'ını aşıyorsa | Kişinin sınırına çok yakın efor |
#
# Aksiyonların yoğunluk sınıfları:


# %%
goster(pd.DataFrame(sim.AKSIYONLAR)[["ad", "sure", "adim", "sinif"]].rename(
    columns={"ad": "aksiyon", "sure": "süre (dk)", "adim": "adım/dk", "sinif": "yoğunluk sınıfı"}))


# 2. Filtre nasıl karar veriyor?
# ------------------------------
# 1. Önerilen aksiyon kurallara takılmıyorsa olduğu gibi uygulanıyor.
# 2. Takılıyorsa, beklenen yükü önerilenden fazla olmayan aksiyonlar arasından güvenli olanların en
#    yoğunu seçiliyor.
#
# Böylece filtre öneriyi gereğinden fazla hafifletmiyor: yorgun birine "Yoğun koşu" önerildiyse önce
# "Hafif koşu"ya iniliyor; o da riskliyse yürüyüşe, en son dinlenmeye.
#
# Aşağıda orta profilden gerçek bir kişinin (p01) değerleriyle, dört farklı sabah durumunda her
# önerinin filtreden nasıl çıktığını görüyoruz:


# %%
env = sim.ExerciseEnv(profil="Orta", guvenlik_filtresi=sim.guvenlik_filtresi)
env.reset(seed=0)
kp = env.k["kisiler"]["p01"]
env.kisi.update(kaynak_kisi="p01", kadin=kp["kadin"], dinlenik_nabiz=kp["dinlenik_nabiz"],
                maks_nabiz=kp["maks_nabiz"], maks_nabiz_bilinen=kp["maks_nabiz"], tanaka=False)
print(f"p01: dinlenik nabız {kp['dinlenik_nabiz']:.0f}, maks. nabız {kp['maks_nabiz']:.0f}")
print("Beklenen seans yükü (TRIMP):", {a: round(env.seans_yuku(i)[0]) for i, a in enumerate(AD)})

durumlar = {
    "Dinç (TSB +5)": {"TSB": 5.0, "dinlenik_sapma": 0.0},
    "Yorgun (TSB −15)": {"TSB": -15.0, "dinlenik_sapma": 0.0},
    "Çok yorgun (TSB −25)": {"TSB": -25.0, "dinlenik_sapma": 0.0},
    "Dinç, ama dinlenik nabız +6": {"TSB": 5.0, "dinlenik_sapma": 6.0},
}
karar = {}
for ad, d in durumlar.items():
    env.durum.update(d)
    karar[ad] = [AD[i] + ("" if sim.guvenlik_filtresi(env, i) == i else f" → {AD[sim.guvenlik_filtresi(env, i)]}")
                 for i in range(len(AD))]
goster(pd.DataFrame(karar, index=[f"öneri: {a}" for a in AD]))


# Okuma:
# - Dinç bir sabah her öneri olduğu gibi geçiyor.
# - Yorgunken (TSB −15) yalnızca yüksek yoğunluklar (yoğun ve uzun koşu) değişiyor ve en yakın
#   güvenli seçeneğe, Hafif koşuya iniyor.
# - Çok yorgunken (TSB −25) orta yoğunluk da yasak; hepsi Hafif yürüyüşe iniyor. Hafif bisiklet de
#   güvenli ama yükü daha düşük (8'e karşı 17); filtre güvenli olanların en yoğununu seçiyor.
# - Dinlenik nabız normalin 6 atım üstündeyken yalnızca yüksek yoğunluk engelleniyor.
# - Dinlenme ve hafif aksiyonlara hiç dokunulmuyor. p01'de hiçbir aksiyonun tepe nabzı %90 sınırına
#   ulaşmıyor (en yükseği yoğun koşu, %85; Bölüm 5).


# 3. Bir kullanıcının 60 günü: filtresiz ve filtreli
# --------------------------------------------------
# Aynı sanal kullanıcıya (aynı seed) 60 gün boyunca hep "Yoğun koşu" önerelim: bir kez filtresiz,
# bir kez filtreli. Bu, en kötü durumdaki bir ajanı temsil ediyor.
#
# *Bölüm 3–5'te ödül, notebook 04'teki ilk tasarımla hesaplanıyor: riskli öneri cezası filtreden
#  sonra uygulanan aksiyona bakıyor. Bölüm 4'te bunun bir sorun yarattığını göreceğiz; Bölüm 6'da
#  değiştiriyoruz.*


# %%
hep_yogun = lambda o, e: AD.index("Yoğun koşu")
iki = {"Filtresiz": sim.bolum_oynat(sim.ExerciseEnv(profil="Orta"), hep_yogun, seed=3),
       "Filtreli": sim.bolum_oynat(sim.ExerciseEnv(profil="Orta", guvenlik_filtresi=sim.guvenlik_filtresi,
                                             riskli_ceza="uygulanan"), hep_yogun, seed=3)}
fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), sharey=True)
for ax, (ad, df) in zip(axes, iki.items()):
    renk = [TURUNCU if r else (MAVI if f else GRI_BAR) for r, f in zip(df["riskli"], df["filtrelendi"])]
    ax.bar(df["gun"], df["TSB"], color=renk, width=0.9)
    ax.axhline(-10, color=GRI, lw=1, ls=":"); ax.axhline(-20, color=GRI, lw=1, ls="--")
    o = sim.bolum_ozeti(df)
    ax.set_title(f"{ad}: riskli gün {int(df['riskli'].sum())}, filtre müdahalesi {int(df['filtrelendi'].sum())}, "
                 f"toplam ödül {o['toplam_odul']:.1f}", fontsize=10)
    ax.set_xlabel("gün")
axes[0].set_ylabel("form (TSB)")
from matplotlib.patches import Patch
axes[1].legend(handles=[Patch(color=TURUNCU, label="riskli öneri uygulandı"), Patch(color=MAVI, label="filtre değiştirdi"),
                        Patch(color=GRI_BAR, label="öneri olduğu gibi")], frameon=False, loc="lower right", fontsize=8)
fig.suptitle("Orta profil, aynı kullanıcı, hep 'Yoğun koşu' önerisi   ·   noktalı: TSB −10, kesikli: TSB −20",
             x=0.01, ha="left", fontweight="bold")
plt.tight_layout(); plt.show()
print("Filtreli bölümde filtrenin yaptığı değişiklikler:")
print(iki["Filtreli"].loc[iki["Filtreli"]["filtrelendi"], "uygulanan"].value_counts().to_string())


# Okuma:
# - Filtresiz: Hep yoğun koşu önerilen kullanıcının formu ilk haftada −35'e kadar düşüyor; 7 gün
#   riskli öneri uygulanıyor (turuncu). Sonra kullanıcı yorgunken koşuların çoğunu yapmadığı için
#   form kendiliğinden toparlanıyor.
# - Filtreli: Riskli gün 0. Filtre 37 günde öneriyi değiştirdi: 22 gün Hafif koşu, 15 gün Hafif
#   yürüyüş.
# - Dikkat: Filtreli kullanıcının formu çoğu gün −10 ile −30 arasında. Filtre öneriyi hafifletince
#   kişi bu önerileri daha sık yapıyor ve sürekli yorgun bölgede kalıyor. Yani filtre kurallara
#   aykırı öneriyi engelliyor, ama yorgunluğun birikmesini tek başına engellemiyor. Bunu ödüldeki
#   aşırı yorgunluk cezası (TSB −20 altı) ve ajanın kendisi öğrenmeli.


# 4. Deney 1: Filtre riski ne kadar azaltıyor, bedeli ne?
# -------------------------------------------------------
# Dört sabit strateji, her profilde 30 farklı sanal kullanıcıyla (30 seed) 60'ar gün, filtresiz ve
# filtreli oynatıldı:
# - Hep yoğun koşu ve hep uzun koşu: ajanın en kötü, en zorlayıcı hali
# - Rastgele: eğitimin başındaki ajan
# - Basit kural: yorgunsa dinlen, dinçse koş, arada tempolu yürü (notebook 04)
#
# Metrikler künye 7.2'den. *"Filtre müdahalesi"* = filtrenin öneriyi değiştirdiği günlerin oranı.
# *(~2 dakika sürer.)*


# %%
politikalar = {
    "Hep yoğun koşu": hep_yogun,
    "Hep uzun koşu": lambda o, e: AD.index("Uzun koşu"),
    "Rastgele": lambda o, e: int(e.np_random.integers(len(AD))),
    "Basit kural": lambda o, e: (0 if o[2] < -10 else AD.index("Hafif koşu") if o[2] > 5 else AD.index("Tempolu yürüyüş")),
}
satirlar = []
for ad, pol in politikalar.items():
    for profil in ("Az aktif", "Orta", "Sporcu"):
        for filtre_ad, filtre in (("yok", None), ("var", sim.guvenlik_filtresi)):
            for s in range(30):
                df = sim.bolum_oynat(sim.ExerciseEnv(profil=profil, guvenlik_filtresi=filtre, riskli_ceza="uygulanan"),
                                     pol, seed=s)
                satirlar.append({"strateji": ad, "profil": profil, "filtre": filtre_ad, **sim.bolum_ozeti(df),
                                 "filtre_mudahalesi": df["filtrelendi"].mean()})
d1 = pd.DataFrame(satirlar)
metrik = {"riskli_oneri_orani": "riskli öneri oranı", "toplam_odul": "toplam ödül",
          "kondisyon_kazanimi": "kondisyon kazanımı (ΔCTL)", "asiri_yorgun_gun": "aşırı yorgun gün",
          "tamamlama_orani": "tamamlama oranı", "filtre_mudahalesi": "filtre müdahalesi"}
t1 = d1.groupby(["profil", "strateji", "filtre"])[list(metrik)].mean().rename(columns=metrik).unstack()
t1 = t1.reindex(columns=["yok", "var"], level=1)
goster(t1.drop(columns=[("filtre müdahalesi", "yok")]).round(2))


# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, profil in zip(axes, ("Az aktif", "Orta", "Sporcu")):
    t = t1.loc[profil, "riskli öneri oranı"].reindex(list(politikalar))
    x = np.arange(len(t))
    ax.bar(x - 0.2, t["yok"], width=0.38, color=GRI_BAR, label="filtresiz")
    ax.bar(x + 0.2, t["var"], width=0.38, color=MAVI, label="filtreli")
    for xi, v in zip(x, t["var"]):
        ax.text(xi + 0.2, v + 0.01, f"{v:.0%}", ha="center", va="bottom", fontsize=8, color=MAVI)
    ax.set_xticks(x, t.index, rotation=20, ha="right"); ax.set_title(profil)
axes[0].set_ylabel("riskli öneri oranı"); axes[0].legend(frameon=False)
fig.suptitle("Deney 1: riskli öneri oranı (30 kullanıcı ortalaması)", x=0.01, ha="left", fontweight="bold")
plt.tight_layout(); plt.show()


# Okuma:
# - Riskli öneri oranı her profilde ve her stratejide %0'a iniyor. Filtresizken en zorlayıcı
#   stratejilerde önerilerin %40–47'si riskliydi.
# - Basit kural az aktif ve orta profilde zaten güvenli: filtre neredeyse hiç karışmıyor (müdahale
#   %0–1), sonuçlar aynı.
# - Zorlayıcı stratejiler filtreyle daha iyi sonuç veriyor: Az aktif ve orta profilde hep yoğun /
#   hep uzun koşunun ödülü −17…−5'ten 38–41'e çıkıyor, tamamlama oranı %32–49'dan %57–68'e
#   yükseliyor. Yorgunken hafif koşuya inilen günler kişinin yapabildiği günler.
# - Aşırı yorgun gün sayısı çok az azalıyor (örneğin orta profil, hep yoğun koşu: 7,1 → 6,9). Bölüm
#   3'teki gözlem: filtre yorgunluğun birikmesini engellemiyor.
# - Sporcu profilinde filtrenin bir bedeli var: basit kuralda ödül −43,2 → −49,3. Bunun nedeni p15:
#   maks. nabzı formülle tahmin edildiği için filtre temkinli davranıyor (Bölüm 5) ve p15'ten
#   türeyen kullanıcılarda günlerin ~%47'sinde Hafif koşuyu da değiştiriyor.
#
# RL için anlamı: Filtreli ortamda "hep zorla" stratejisi basit kuraldan daha yüksek ödül alıyor (az
# aktifte ~40'a karşı ~20). Nedeni: ödüldeki riskli öneri cezası uygulanan aksiyona bakıyor; filtre
# riskli öneriyi değiştirince ajan ceza almıyor. Yani ajan filtreye yaslanıp hep yoğun öneri yapmayı
# öğrenebilir. Bu kullanıcı için iyi değil: önerilerin yarısı değiştiriliyor ve form sürekli düşük.
# Bu sorunu Bölüm 6'da ele alıyoruz.


# 5. Deney 2: Maks. nabzı formülle tahmin edilen kişiler (p12, p15)
# -----------------------------------------------------------------
# Geliştirme kişilerinden ikisinin (p12, p15) maks. nabzı ölçülmemiş; Tanaka formülüyle (208 − 0,7 ×
# yaş) tahmin edildi (notebook 01, Bölüm 1). Formül ortalamada doğru ama tek bir kişide birkaç atım
# yanılabilir. Bu yüzden:
# - Filtre bu kişilerde maks. nabzı 9 atım düşük varsayıyor (temkinli pay,
#   `sim.RISK["tanaka_maks_pay"]`).
# - Simülatörde `tanaka_belirsizlik=True` seçeneği eklendi: bu kişilerden türeyen kullanıcının
#   gerçek maks. nabzı, bilinen (formül) değerden ±9 atım farklı olabiliyor. Risk her zaman gerçek
#   değere göre ölçülüyor; filtre ise yalnızca bilinen değeri görüyor, tıpkı gerçek hayattaki gibi.
#
# Önce hangi aksiyonun kimde %90 sınırına yaklaştığına bakalım (tahmini tepe nabız / maks. nabız):


# %%
k = sim.ExerciseEnv().k
tepe = pd.DataFrame({pid: {a["ad"]: 100 * (kp["dinlenik_nabiz"] + max(k["aksiyon_egrileri"][a["ad"]])) / kp["maks_nabiz"]
                           for a in sim.AKSIYONLAR[1:] if a["sinif"] != "hafif"}
                     for pid, kp in k["kisiler"].items()}).T.round(0)
tepe.insert(0, "maks. nabız", [round(k["kisiler"][p]["maks_nabiz"]) for p in tepe.index])
tepe.insert(1, "kaynak", ["Tanaka formülü" if p in sim.tanaka_kisileri() else "ölçülmüş / beyan" for p in tepe.index])
goster(tepe.sort_values("Yoğun koşu", ascending=False))


# Okuma: Tablo, her kişinin ortalama değerleriyle her aksiyonun tahmini tepe nabzının maks. nabzın
# yüzde kaçı olduğunu gösteriyor. %90'ın üstü riskli. (Hafif yürüyüş ve hafif bisiklet herkeste
# %50–66 arasında olduğu için gösterilmedi.)
# - p03: Maks. nabzı düşük (157, kendi beyanı). Hafif koşu bile %94, yoğun koşu %101. p03'ten
#   türeyen kullanıcılarda koşu önerileri her zaman hafifletiliyor. Bu formül değil, beyan edilmiş
#   bir değer; Tanaka payı uygulanmıyor.
# - p15 (Tanaka): Yoğun koşu zaten %92, her zaman engelleniyor. Hafif ve uzun koşu %85; 9 atım payla
#   filtre maks. nabzı 161 varsayınca ~%90'a çıkıyor, yani tam sınırda.
# - p12 (Tanaka): Yoğun koşu %88; payla ~%92'ye çıkıyor ve engelleniyor. Hafif ve uzun koşu (%82–83)
#   payla da güvenli.


# Şimdi Tanaka belirsizliği açıkken, p12 ve p15'ten türeyen sanal kullanıcılarda filtreyi payla ve
# paysız karşılaştıralım. Her kişiden 60'ar kullanıcı, zorlayıcı stratejiler. *(~1 dakika sürer.)*


# %%
def filtre_paysiz(env, aksiyon):
    """Karşılaştırma için: aynı filtre, ama Tanaka payı yok."""
    t = env.kisi["tanaka"]
    env.kisi["tanaka"] = False
    try:
        return sim.guvenlik_filtresi(env, aksiyon)
    finally:
        env.kisi["tanaka"] = t

# p12 (orta) ve p15'ten (sporcu) türeyen kullanıcıların seed'leri
seedler = {}
for profil, pid in (("Orta", "p12"), ("Sporcu", "p15")):
    e = sim.ExerciseEnv(profil=profil, tanaka_belirsizlik=True)
    seedler[pid] = (profil, [s for s in range(2000) if e.reset(seed=s)[1]["kisi"]["kaynak_kisi"] == pid][:60])

satirlar = []
for pid, (profil, sl) in seedler.items():
    for ad in ("Hep yoğun koşu", "Hep uzun koşu", "Rastgele"):
        for surum, filtre in (("paysız", filtre_paysiz), ("9 atım pay", sim.guvenlik_filtresi)):
            for s in sl:
                df = sim.bolum_oynat(sim.ExerciseEnv(profil=profil, guvenlik_filtresi=filtre, tanaka_belirsizlik=True,
                                                     riskli_ceza="uygulanan"),
                                     politikalar[ad], seed=s)
                satirlar.append({"kişi": pid, "strateji": ad, "filtre": surum, **sim.bolum_ozeti(df),
                                 "filtre_mudahalesi": df["filtrelendi"].mean()})
d2 = pd.DataFrame(satirlar)
t2 = d2.groupby(["kişi", "strateji", "filtre"])[["riskli_oneri_orani", "kondisyon_kazanimi", "toplam_odul", "filtre_mudahalesi"]] \
       .mean().rename(columns=metrik).unstack().reindex(columns=["paysız", "9 atım pay"], level=1)
goster(t2.round(3))


# Okuma:
# - Pay riski belirgin şekilde azaltıyor: p12'de hep yoğun koşu %16,9 → %0,8; p15'te hep yoğun /
#   uzun koşu %24 / %19 → %10 / %9; rastgele stratejide p15 %8,1 → %3,8.
# - Ama sıfırlamıyor: Gerçek maks. nabız bazen bilinen değerden 9 atımdan da fazla düşük çıkıyor;
#   filtre bunu bilemez. p15'te ~%9 risk kalıyor.
# - p12'de bedel yok: Kondisyon kazanımı aynı kalıyor (18,5 → 19,0), ödül riskli ceza azaldığı için
#   artıyor bile.
# - p15'te bedel büyük: Hep uzun koşuda kondisyon değişimi +4,3'ten −16,0'ya düşüyor; filtre
#   günlerin %65'inde müdahale ediyor. p15'in koşuları zaten sınıra yakın; temkinli pay p15'in yoğun
#   antrenman yapmasını engelliyor.
#
# Karar: Pay kullanılıyor (9 atım). Projenin amacı güvenli öneri; maks. nabzı ölçülmemiş birinde
# temkinli olmak doğru. Bedeli (p15'in kondisyon kaybı) raporda sınırlılık olarak belirtilecek.
# Gerçek kullanımda bu kişilerden bir maks. nabız ölçümü istenebilir; Streamlit adımında kullanıcı
# kendi ölçtüğü maks. nabzı girerse pay gerekmez.


# 6. Ödül: riskli öneri cezası ajanın önerisine bakmalı
# -----------------------------------------------------
#
# Sorun (Bölüm 4)
# ---------------
# Ajan her gün bir öneri yapıyor ve bir ödül alıyor; zamanla en çok ödül getiren davranışı
# öğreniyor. Ödülde riskli öneri için −1 ceza var (notebook 04, Bölüm 7.4). İlk tasarımda bu ceza
# filtreden sonra uygulanan aksiyona bakıyordu:
#
# | Durum | Ajanın önerisi | Filtreden sonra | İlk tasarımda ceza |
# |---|---|---|---|
# | Kullanıcı çok yorgun | Yoğun koşu (riskli) | Hafif koşu (güvenli) | Yok, çünkü uygulanan aksiyon güvenli |
#
# Bu yüzden Deney 1'de filtreli ortamda "hep yoğun koşu" basit kuraldan daha yüksek ödül aldı. Ajan
# şunu öğrenebilir: *"Hep zorlarım; riskliyse filtre düzeltir, ben ceza almam."* Bu ajan akıllıca
# öneri yapmayı değil, filtreye yaslanmayı öğrenir.
#
# Çözüm
# -----
# Ceza ajanın önerdiği aksiyona baksın: ajan riskli bir şey önerdiyse, filtre düzeltse bile −1 ceza
# alsın.
# - Kullanıcı yine güvende: filtre riskli öneriyi yine düzeltiyor.
# - Ajan riskli öneri yapmamayı öğreniyor.
# - Künye 4.4 de bunu istiyor: *"riskli egzersiz seçimlerini cezalandıracak"*; seçimi yapan ajan.
#
# Simülatörde: `ExerciseEnv(riskli_ceza="onerilen")` (yeni varsayılan). Filtre yokken önerilen ile
# uygulanan aynı olduğu için notebook 04'teki sonuçlar değişmiyor.
#
# Deney 3: İki tasarımda ajanın davranışı
# ---------------------------------------
# Henüz eğitilmiş bir ajanımız yok. Ama ajan hangi davranış en çok ödül getiriyorsa onu öğrenir. Bu
# yüzden notebook 04'teki altı sabit stratejiyi (her biri bir davranış biçimi) filtreli ortamda, iki
# ödül tasarımıyla oynatıyoruz. Hangi davranış en yüksek ödülü alıyorsa, ajan o yöne itilir. *(~2
# dakika sürer.)*


# %%
politikalar6 = {"Hep dinlen": lambda o, e: 0, "Hep hafif yürüyüş": lambda o, e: AD.index("Hafif yürüyüş"),
                **politikalar}
satirlar = []
for ad, pol in politikalar6.items():
    for profil in ("Az aktif", "Orta", "Sporcu"):
        for tasarim in ("uygulanan", "onerilen"):
            for s in range(30):
                env = sim.ExerciseEnv(profil=profil, guvenlik_filtresi=sim.guvenlik_filtresi, riskli_ceza=tasarim)
                df = sim.bolum_oynat(env, pol, seed=s)
                satirlar.append({"strateji": ad, "profil": profil, "tasarım": tasarim, **sim.bolum_ozeti(df)})
d3 = pd.DataFrame(satirlar)
d3["tasarım"] = d3["tasarım"].map({"uygulanan": "ilk: ceza uygulanana", "onerilen": "yeni: ceza önerilene"})
odul3 = d3.groupby(["profil", "strateji", "tasarım"])["toplam_odul"].mean().unstack()
sira3 = odul3.groupby(level=0).rank(ascending=False).astype(int)
t3 = pd.concat({"toplam ödül": odul3.round(1), "sıra (1 = ajanın yöneleceği)": sira3,
                "ajanın riskli önerisi": d3.groupby(["profil", "strateji"])["onerilen_riskli_orani"].mean().round(2)
                    .to_frame("(iki tasarımda aynı)"),
                "kullanıcıya ulaşan riskli": d3.groupby(["profil", "strateji"])["riskli_oneri_orani"].mean().round(2)
                    .to_frame("(filtre sayesinde)")}, axis=1)
goster(t3)


# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
for ax, profil in zip(axes, ("Az aktif", "Orta", "Sporcu")):
    t = odul3.loc[profil].reindex(list(politikalar6))
    x = np.arange(len(t))
    ax.bar(x - 0.2, t["ilk: ceza uygulanana"], width=0.38, color=GRI_BAR, label="ilk: ceza uygulanana")
    ax.bar(x + 0.2, t["yeni: ceza önerilene"], width=0.38, color=MAVI, label="yeni: ceza önerilene")
    en_iyi = t["yeni: ceza önerilene"].idxmax()
    ax.annotate("en yüksek", (list(t.index).index(en_iyi) + 0.2, max(t.loc[en_iyi].max(), 0)),
                xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8, color=MAVI)
    ax.axhline(0, color=GRI, lw=1)
    ax.set_xticks(x, t.index, rotation=25, ha="right"); ax.set_title(profil)
axes[0].set_ylabel("toplam ödül (60 gün)"); axes[0].legend(frameon=False, fontsize=8, loc="lower right")
fig.suptitle("Deney 3: filtreli ortamda hangi davranış en çok ödül alıyor? (30 kullanıcı ortalaması)",
             x=0.01, ha="left", fontweight="bold")
plt.tight_layout(); plt.show()


# Okuma:
# - İlk tasarımda (gri) az aktif ve orta profilde en yüksek ödülü hep yoğun / hep uzun koşu alıyor
#   (~38–41). Bu stratejilerde ajanın önerilerinin yarısından fazlası riskli; filtre her seferinde
#   düzeltiyor, ajan hiç ceza almıyor.
# - Yeni tasarımda (mavi) aynı stratejilerin ödülü ~7–9'a düşüyor; çünkü her riskli öneri artık −1
#   puan. Az aktif ve orta profilde en yüksek ödülü yine basit kural alıyor (19,6 ve 21,8): yorgunsa
#   dinlen, dinçse koş. İlk tasarımda basit kural 4. sıradaydı, yeni tasarımda 1. Bu, notebook 04'te
#   filtresiz ortamda gördüğümüz sıralamayla aynı.
# - Kullanıcıya ulaşan riskli öneri her iki tasarımda da %0. Filtre ikisinde de çalışıyor; değişen
#   yalnızca ajana verilen mesaj.
# - Güvenli stratejiler iki tasarımda aynı ya da neredeyse aynı ödülü alıyor (hep dinlen, hep hafif
#   yürüyüş aynı; basit kural orta profilde 22,5 → 21,8, çünkü önerilerinin ~%1'i riskli). Yeni ceza
#   yalnızca riskli öneri yapan davranışı etkiliyor.
# - Sporcu profilinde en yüksek ödül hep uzun koşuda (−20,3). Sporcuların kondisyonu yüksek yük
#   istiyor (notebook 04, Bölüm 9) ve uzun koşu önerilerinin yalnızca %14'ü riskli. Bu ceza
#   tasarımından değil, sporcu profilinin kendi zorluğundan geliyor.
#
# Karar
# -----
# Riskli öneri cezası ajanın önerdiği aksiyona bakacak (`riskli_ceza="onerilen"`). Çünkü:
# 1. İlk tasarımda filtreli ortam, ajanı filtreye yaslanan "hep zorla" davranışına itiyordu (Deney 1
#    ve Deney 3, gri çubuklar).
# 2. Yeni tasarımda en yüksek ödül yine dengeli davranışta (basit kural); ajan yorgunken zorlamamayı
#    öğrenmek zorunda.
# 3. Kullanıcının güvenliği değişmiyor: filtre iki tasarımda da riskli öneriyi kullanıcıya
#    ulaştırmıyor.
# 4. Künye 4.4'teki *"riskli egzersiz seçimlerini cezalandıracak"* ifadesine daha uygun:
#    cezalandırılan, ajanın seçimi.


# 7. Özet
# -------
# Ne yaptık? `sim.guvenlik_filtresi`: Ajanın önerisini notebook 04'teki risk kurallarıyla kontrol
# eden, riskliyse en yakın güvenli ve daha hafif aksiyona çeviren kural tabanlı filtre (künye 4.2).
#
# | Soru | Cevap |
# |---|---|
# | Filtre riski azaltıyor mu? | Evet. Maks. nabzı bilinen kişilerde riskli öneri oranı her profilde ve stratejide %0. |
# | Güvenli bir stratejiye zarar veriyor mu? | Az aktif ve orta profilde hayır (basit kural aynı kalıyor). Sporcu profilinde p15 yüzünden biraz. |
# | Maks. nabzı formülle tahmin edilen kişiler? | 9 atım temkinli pay riski yarıya ya da daha aşağıya indiriyor ama sıfırlamıyor; p15'te kondisyon bedeli var. |
# | Yorgunluğun birikmesini engelliyor mu? | Hayır, tek başına değil. Bu ödüldeki aşırı yorgunluk cezasının ve ajanın işi. |
# | Ajan filtreye yaslanabilir mi? | İlk ödül tasarımında evet. Bu yüzden riskli öneri cezası artık ajanın önerisine bakıyor (Bölüm 6). |
#
# Simülatöre eklenenler (notebook 04'teki sonuçlar değişmedi):
# - `sim.guvenlik_filtresi`: `ExerciseEnv(guvenlik_filtresi=sim.guvenlik_filtresi)` ile açılıyor.
# - `sim.RISK["tanaka_maks_pay"] = 9`: Tanaka kişilerinde filtrenin temkin payı.
# - `ExerciseEnv(tanaka_belirsizlik=True)`: Tanaka kişilerinde gerçek maks. nabız ±9 atım belirsiz.
# - `ExerciseEnv(riskli_ceza="onerilen")` (varsayılan): riskli öneri cezası ajanın önerisine
#   bakıyor; `bolum_ozeti` artık ajanın riskli öneri oranını da veriyor (`onerilen_riskli_orani`).
#
# Sınırlılıklar:
# - Kurallar ve eşikler (−10, −20, 5 atım, %90) bizim veride doğrulanmış değil; varsayım olarak
#   raporda yer alıyor (künye 9.4).
# - Filtre, tepe nabzı nabız modelinin tahmininden hesaplıyor. Model bir seansta nabzı düşük tahmin
#   ederse (notebook 04, Bölüm 3) gerçek tepe nabız %90'ı aşabilir.
# - Maks. nabzı formülle tahmin edilen kişilerde risk tamamen sıfırlanamıyor.
#
# Sonraki adım: RL ajanları. Q-Learning ve DQN bu filtreli ortamda, riskli öneri cezası ajanın
# önerisine bakacak şekilde eğitilecek ve rastgele / basit kural stratejileriyle karşılaştırılacak
# (künye 5.2). Eğitilen ajanların gerçekten filtreye yaslanmadığı, ajanın riskli öneri oranıyla
# kontrol edilecek.
