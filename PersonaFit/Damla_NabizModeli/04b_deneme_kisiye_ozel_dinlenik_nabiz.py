# 04b · Deneme: kişiye özel dinlenik nabız tepkisi
# ================================================
#
# Neden bu deneme?
# ----------------
# Notebook 04'te simülatör, "form (TSB) düşünce ertesi sabah dinlenik nabız yükselir" ilişkisini 12
# kişinin toplu verisinden tek bir eğimle kuruyor. Aynı ilişkiyi kişi bazında test edince durum
# farklı çıktı:
# - İlişki yalnızca 2 kişide (p09, p08) belirgin ve anlamlı.
# - Diğer 10 kişide ya çok zayıf ya da hiç yok.
#
# Peki simülatörde her sanal kullanıcıya kaynak kişisinin *kendi* eğimini versek ne değişir?
#
# | | Versiyon A (notebook 04, ana simülatör) | Versiyon B (bu deneme) |
# |---|---|---|
# | Dinlenik nabız eğimi | Herkese aynı toplu eğim | Her kullanıcıya kaynak kişisinin kendi eğimi |
# | Dalgalanma (gürültü) | Herkese aynı (~2,3 atım) | Kaynak kişinin kendi dalgalanması |
# | Dinlenik nabız dosyası olmayanlar (p12, p13) | Toplu eğim | Eğim 0 (ilişki yok) |
#
# > Ana simülatör ve notebook 04'teki sonuçlar değişmiyor. Bu yalnızca bir deneme; simülatöre
#   `dinlenik_kisisel=True` seçeneği olarak eklendi.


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
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
pd.set_option("display.width", 200)

MAVI, TURUNCU, GRI, GRI_BAR = "#257de0", "#f47230", "#666666", "#c9d6e3"
plt.rcParams.update({
    "figure.dpi": 110, "font.size": 10, "axes.grid": True, "grid.color": "#e6e6e6",
    "axes.edgecolor": "#e6e6e6", "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.axisbelow": True,
    "xtick.color": GRI, "ytick.color": GRI, "axes.labelcolor": GRI,
})
import simulator as sim

kisiler, _ = sim.egitim_kisileri()
kal = json.load(open(sim.KALIBRASYON, encoding="utf-8"))      # notebook 04'te kaydedilen kalibrasyon
kb = sim.dinlenik_nabiz_kisi_bazli(kisiler)
# Versiyon B icin kisi bazli egimler kalibrasyona yalnizca BU notebook'ta eklenir (dosyaya yazilmaz)
kal["dinlenik_kisisel"] = kb[["egim", "artik_std"]].to_dict("index")
ri = kal["dinlenik_nabiz_iliskisi"]


# 1. Her sanal kullanıcının alacağı eğim
# --------------------------------------
# Tablodaki sütunlar:
# - Gerçek r: Kişinin kendi verisinde, önceki günün formu ile ertesi sabahki dinlenik nabız sapması
#   arasındaki korelasyon. Notebook 04'teki kişi bazlı test.
# - A ve B sütunları: Form 30 birim düşünce simülatörde dinlenik nabzın ne kadar arttığı (atım).
#   A'da herkes için aynı; B'de kişiye göre değişiyor.


# %%
profil = kal["profil_uyeleri"]
satir = []
for k in sorted(profil):
    var = k in kb.index
    satir.append({
        "kişi": k, "profil": profil[k],
        "gerçek r": round(kb.loc[k, "r"], 2) if var else np.nan,
        "p değeri": (f"{kb.loc[k, 'p']:.0e}" if kb.loc[k, "p"] < 0.001 else f"{kb.loc[k, 'p']:.2f}") if var else "dosya yok",
        "A: TSB −30'da artış (atım)": round(-30 * ri["egim"], 2),
        "B: TSB −30'da artış (atım)": round(-30 * kb.loc[k, "egim"], 2) if var else 0.0,
        "B: dalgalanma (atım)": round(kb.loc[k, "artik_std"], 2) if var else round(ri["artik_std"], 2),
    })
goster(pd.DataFrame(satir).set_index("kişi"))


# - A'da herkes aynı: form 30 düşünce dinlenik nabız ~0,75 atım artıyor.
# - B'de p09'dan türeyen kullanıcıda artış ~5,6 atım, p08'de ~2. Birkaç kişide (p06, p14, p15) eğim
#   hafifçe ters yönde ama anlamsız; bunlar veride olduğu gibi bırakıldı.
#
# 2. Simülatör gerçek veriyi ne kadar taklit ediyor?
# --------------------------------------------------
# Her profilde 40 sanal kullanıcıyla 60'ar gün rastgele öneriler oynatıldı. Rastgele öneri, formun
# geniş bir aralıkta gezinmesini sağlıyor. Sonra her kaynak kişi için simülatördeki korelasyon
# hesaplandı ve gerçek veriyle karşılaştırıldı.


# %%
rastgele = lambda o, e: int(e.np_random.integers(len(sim.AKSIYONLAR)))
sim_r = {}
for ad, kisisel in (("A", False), ("B", True)):
    d = pd.concat([sim.bolum_oynat(sim.ExerciseEnv(profil=p, kalibrasyon=kal, dinlenik_kisisel=kisisel), rastgele, seed=s)
                   for p in ("Az aktif", "Orta", "Sporcu") for s in range(40)])
    sim_r[ad] = d.groupby("kaynak_kisi").apply(lambda g: np.corrcoef(g["TSB"], g["ertesi_dinlenik_sapma"])[0, 1])

karsi = pd.DataFrame({"gerçek": kb["r"], "simülatör A": sim_r["A"], "simülatör B": sim_r["B"]}).sort_values("gerçek")
fig, ax = plt.subplots(figsize=(10, 3.8))
x = np.arange(len(karsi))
ax.axhline(0, color=GRI, lw=1)
ax.scatter(x, karsi["gerçek"], s=70, color=GRI, marker="s", label="gerçek veri", zorder=3)
ax.scatter(x - 0.15, karsi["simülatör A"], s=45, color=MAVI, label="simülatör A (toplu eğim)", zorder=3)
ax.scatter(x + 0.15, karsi["simülatör B"], s=45, color=TURUNCU, label="simülatör B (kişiye özel)", zorder=3)
ax.set_xticks(x, karsi.index); ax.set_ylabel("r (TSB ↔ dinlenik nabız)")
ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.02))
ax.set_title("Kaynak kişi bazında: simülatör gerçek veriyi taklit ediyor mu?", pad=30)
plt.tight_layout(); plt.show()
print("Gerçek r'ye ortalama uzaklık:  A =", round((karsi["simülatör A"] - karsi["gerçek"]).abs().mean(), 3),
      "  B =", round((karsi["simülatör B"] - karsi["gerçek"]).abs().mean(), 3))


# - Gri kare gerçek veri, mavi simülatör A, turuncu simülatör B.
# - A'da bütün sanal kullanıcılar çoğunlukla aynı davranıyor (r ≈ −0,05 ile −0,3). p09'un güçlü
#   ilişkisi (gerçekte −0,61) kayboluyor. p06, p14 ve p15'te ise gerçekte olmayan bir ilişki
#   ekleniyor.
# - B'de turuncu noktalar gri karelerin hemen yanında: p09 −0,67 (gerçek −0,61), p08 −0,35 (gerçek
#   −0,34). Gerçek r'ye ortalama uzaklık A'da 0,18, B'de 0,07.
# - İstisna p04: İki versiyon da gerçekte olduğundan daha güçlü bir ilişki üretiyor (A ve B ≈ −0,24;
#   gerçek −0,05). p04'ün gerçek değeri yalnızca 34 güne dayanıyor. Fitbit'in uyku skoru
#   dosyasındaki 137 gecelik dinlenik nabızla denendiğinde gerçek r −0,11 çıktı; yani simülatörün
#   ürettiği ilişki gerçeğe biraz daha yakın.
# - p12 ve p13'ün gerçek değeri yok (dinlenik nabız dosyaları eksik). B'de bu iki kişi için ilişki 0
#   kabul edildi.
#
# 3. Bu değişiklik simülatörün sonuçlarını etkiliyor mu?
# ------------------------------------------------------
# Notebook 04'teki sabit stratejiler, her profilde 30 sanal kullanıcıyla iki versiyonda da
# oynatıldı. Dinlenik nabız iki yerde etkili:
# - Ajanın gördüğü bilgi: Gözlemdeki 8 sayıdan biri.
# - Risk kuralı: Dinlenik nabız normalin 5+ atım üstündeyken yüksek yoğunluk riskli sayılıyor.
#
# Bu yüzden en çok riskli öneri oranı değişebilir.


# %%
politikalar = {
    "Hep dinlen": lambda o, e: 0,
    "Hep hafif yürüyüş": lambda o, e: 1,
    "Hep yoğun koşu": lambda o, e: sim.AKSIYON_ADLARI.index("Yoğun koşu"),
    "Rastgele": rastgele,
    "Basit kural": lambda o, e: (0 if o[2] < -10 else
                                 sim.AKSIYON_ADLARI.index("Hafif koşu") if o[2] > 5 else
                                 sim.AKSIYON_ADLARI.index("Tempolu yürüyüş")),
}
satirlar = []
for versiyon, kisisel in (("A", False), ("B", True)):
    for ad, pol in politikalar.items():
        for p in ("Az aktif", "Orta", "Sporcu"):
            for s in range(30):
                df = sim.bolum_oynat(sim.ExerciseEnv(profil=p, kalibrasyon=kal, dinlenik_kisisel=kisisel), pol, seed=s)
                satirlar.append({"versiyon": versiyon, "strateji": ad, "profil": p, **sim.bolum_ozeti(df)})
k = pd.DataFrame(satirlar)
ozet = k.groupby(["profil", "strateji", "versiyon"])[["toplam_odul", "riskli_oneri_orani", "asiri_yorgun_gun"]].mean().unstack()
tablo = pd.DataFrame({
    "toplam ödül A": ozet[("toplam_odul", "A")], "toplam ödül B": ozet[("toplam_odul", "B")],
    "riskli öneri A": ozet[("riskli_oneri_orani", "A")], "riskli öneri B": ozet[("riskli_oneri_orani", "B")],
    "aşırı yorgun gün A": ozet[("asiri_yorgun_gun", "A")], "aşırı yorgun gün B": ozet[("asiri_yorgun_gun", "B")],
})
goster(tablo.round(2))


# %%
sira = pd.DataFrame({v: k[k["versiyon"] == v].groupby(["profil", "strateji"])["toplam_odul"].mean()
                       .groupby(level=0).rank(ascending=False).astype(int) for v in ("A", "B")})
sira.columns = ["sıra A", "sıra B"]
print("Stratejilerin profil içindeki sırası (1 = en yüksek ödül) değişti mi?",
      "Hayır, aynı." if (sira["sıra A"] == sira["sıra B"]).all() else "Evet:")
goster(sira[sira["sıra A"] != sira["sıra B"]] if not (sira["sıra A"] == sira["sıra B"]).all() else None)


# - A sütunları notebook 04'teki sonuçlarla birebir aynı. Ana simülatör gerçekten değişmedi.
# - B ile A arasındaki fark çok küçük. Toplam ödül en fazla ~0,9 puan değişiyor (az aktif, hep yoğun
#   koşu); riskli öneri oranı ve aşırı yorgun gün sayısı neredeyse aynı.
# - Stratejilerin sıralaması değişmiyor. Her profilde A ve B'de sıra aynı.
#
# Fark neden bu kadar küçük? Dinlenik nabız sapmasının 5 atımı geçtiği günler çoğunlukla zaten
# formun düşük olduğu günler; o durumda "TSB −10'un altında yüksek yoğunluk" kuralı da devrede. Bu
# yüzden dinlenik nabız kuralı tek başına nadiren tetikleniyor. (Sapmanın 5'i geçmesi B'de en sık
# p05 ve p14'ten türeyen kullanıcılarda oluyor; bunun nedeni eğimleri değil, günlük
# dalgalanmalarının büyük olması, ~3,3 atım.)
#
# Sonuç
# -----
# | Soru | Cevap |
# |---|---|
# | Kişiye özel eğim gerçek veriye daha sadık mı? | Evet. Kişi bazındaki gerçek ilişkiyi çok daha iyi taklit ediyor. |
# | Simülatörün sonuçlarını değiştiriyor mu? | Hayır, pratikte değiştirmiyor. Farklar çok küçük; stratejilerin sıralaması aynı kalıyor. |
# | Karar | Ana simülatör toplu eğimle (A) kalıyor; notebook 04'teki sonuçlar geçerli. B seçeneği simülatörde duruyor (`dinlenik_kisisel=True`). RL adımında ajanlar istenirse bu versiyonla da denenebilir. |
#
# *"Dinlenik nabız ile yorgunluk ilişkisini kişi bazında da test ettik. İlişki yalnızca bazı
#  kişilerde belirgin çıktı. Simülatörü kişiye özel eğimle de denedik; gerçek veriye daha sadık, ama
#  sonuçları değiştirmedi."*
