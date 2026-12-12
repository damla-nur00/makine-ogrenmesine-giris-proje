# 03b · Nabız modeli: denediklerimiz
# ==================================
#
#
#
# | # | Deneme | Soru |
# |---|---|---|
# | 1 | Nabzın kendisini kişi bilgisiyle tahmin etmek | Model kişileri ezberliyor mu? |
# | 2 | Bütün eğitim verisini kullanmak | 400 bin yerine 2 milyon dakika daha iyi mi? |
# | 3 | Farklı algoritma (LightGBM) | Daha güçlü bir algoritma daha iyi mi? |
# | 4 | Ek pencere girdileri | Hareket geçmişini daha ayrıntılı vermek işe yarar mı? |
# | 5 | Kişiye uyarlama | Kişinin ilk haftasıyla modeli o kişiye ayarlamak işe yarar mı? |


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
from sklearn.metrics import mean_absolute_error as mae
from sklearn.model_selection import GroupKFold
pd.set_option("display.width", 200)

MAVI, TURUNCU, GRI, GRI_BAR = "#257de0", "#f47230", "#666666", "#c9d6e3"
plt.rcParams.update({
    "figure.dpi": 110, "font.size": 10, "axes.grid": True, "grid.color": "#e6e6e6",
    "axes.edgecolor": "#e6e6e6", "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.axisbelow": True,
    "xtick.color": GRI, "ytick.color": GRI, "axes.labelcolor": GRI,
})
import nabiz_modeli as nm

tablo = pd.read_pickle("analiz/dakikalik_tablo.pkl").dropna(subset=["ATL_onceki", "CTL_onceki"])
ayrim = json.load(open("modeller/nabiz_modeli_bilgi.json"))["ayrim"]
kisiler = np.array(sorted(ayrim["egitim"] + ayrim["dogrulama"]))     # 14 kisi, test kisileri yok
tablo = tablo[tablo["participant_id"].isin(kisiler)]
HAREKET = list(nm.HAREKET_BAGLAM)
KISI = ["yas", "kadin", "maks_nabiz", "dinlenik_nabiz"]
print("Kullanılan kişiler:", ", ".join(kisiler), f"  ({len(tablo):,} dakika)")

# 7 kat: notebook 03'teki katların aynısı (nm.katlar); her katta 12 kişiyle eğitim, 2 kişide ölçüm
KATLAR = [(np.unique(tablo["participant_id"].iloc[tr]), np.unique(tablo["participant_id"].iloc[te]))
          for _, (tr, te) in nm.katlar(tablo)]
for i, (_, olc) in enumerate(KATLAR, 1):
    print(f"  kat {i}: {', '.join(olc)}")


# Deneme 1: Nabzın kendisini kişi bilgisiyle tahmin etmek
# -------------------------------------------------------
#
# İlk yaklaşımımız: Modele hareket bilgisinin yanında kişi bilgisini de (yaş, cinsiyet, maks. nabız,
# dinlenik nabız) verip nabzın kendisini tahmin ettirmek.
#
# Şüphemiz: 12 kişilik eğitim verisinde bu bilgiler her kişiyi tek başına tanımlıyor. Örneğin "maks.
# nabız 200 olan kişi" eğitimde tek bir kişi. Model "bu kişinin nabzı hep düşük" gibi kişiye özgü
# şeyleri ezberleyebilir. Ezberleyen bir model eğitimde gördüğü kişilerde çok iyi, hiç görmediği
# kişilerde kötü olur.
#
#
#
# 14 kişi, notebook 03'teki 7 kata bölündü. Model her seferinde 12 kişiyle eğitilip kalan 2 kişide
# ölçüldü (7 tekrarın ortalaması).
#
# > Asıl önemli olan "yeni kişiler" sütunu. Uygulamayı kullanacak kişiler modelin hiç görmediği
#   kişiler olacak. Simülatördeki sanal kullanıcılar da gerçek kişilerden türetiliyor ama dinlenik
#   ve maks. nabızları rastgele değiştiriliyor; kişiyi ezberleyen bir model bu durumda yanılır.


# %%
VERSIYON = {
    "1) Nabız · hareket + kişi bilgisi": ("nabiz", HAREKET + KISI),
    "2) Nabız · yalnız hareket": ("nabiz", HAREKET),
    "3) Artış · hareket + kişi bilgisi": ("artis", HAREKET + KISI),
    "4) Artış · yalnız hareket (SEÇİLEN)": ("artis", HAREKET),
}
satirlar = []
for egitim_k, olcum_k in KATLAR:
    egitim = tablo[tablo["participant_id"].isin(egitim_k)]
    orneklem = egitim.sample(n=400_000, random_state=42)
    gorulen = egitim.drop(orneklem.index).sample(n=100_000, random_state=1)
    yeni = tablo[tablo["participant_id"].isin(olcum_k)]
    for ad, (hedef, girdiler) in VERSIYON.items():
        nm.kullan(girdiler)
        kaydir = (lambda d: d["dinlenik_nabiz"].to_numpy()) if hedef == "artis" else (lambda d: 0)
        model = nm.rf_pipeline(100, 0.5).fit(orneklem[girdiler], orneklem["nabiz"] - kaydir(orneklem))
        tahmin = lambda d: model.predict(d[girdiler]) + kaydir(d)
        satirlar.append({"versiyon": ad, "görülen kişiler": mae(gorulen["nabiz"], tahmin(gorulen)),
                         "yeni kişiler": mae(yeni["nabiz"], tahmin(yeni))})
nm.kullan(HAREKET)
ezber = pd.DataFrame(satirlar).groupby("versiyon")[["görülen kişiler", "yeni kişiler"]].mean()
ezber["fark (yeni − görülen)"] = ezber["yeni kişiler"] - ezber["görülen kişiler"]
goster(ezber.round(2))


# %%
fig, ax = plt.subplots(figsize=(10, 3.8))
y = np.arange(len(ezber))
ax.barh(y + 0.2, ezber["görülen kişiler"], height=0.38, color=GRI_BAR, label="görülen kişiler")
ax.barh(y - 0.2, ezber["yeni kişiler"], height=0.38, color=MAVI, label="yeni kişiler")
for yi, (g, n) in enumerate(zip(ezber["görülen kişiler"], ezber["yeni kişiler"])):
    ax.text(g + 0.08, yi + 0.2, f"{g:.2f}", va="center", fontsize=9, color=GRI)
    ax.text(n + 0.08, yi - 0.2, f"{n:.2f}", va="center", fontsize=9)
ax.set_yticks(y, ezber.index); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlabel("ortalama hata (MAE, atım/dk) · düşük = iyi")
ax.legend(frameon=False, loc="lower right")
ax.set_title("Kişi bilgisi görülen kişilerde hatayı belirgin, yeni kişilerde çok az düşürüyor")
plt.tight_layout(); plt.show()


# - Asıl kanıt, versiyon 3 ile 4: İkisi de aynı şeyi (dinlenik nabzın üstündeki artışı) tahmin
#   ediyor; tek fark, 3'te kişi bilgisinin de verilmesi. Kişi bilgisini eklemek, modelin gördüğü
#   kişilerde hatayı 0,57 atım düşürüyor (6,92 → 6,35), yeni kişilerde yalnızca 0,06 (7,19 → 7,13).
#   Yani model genel bir kural öğrenmiyor, kişileri tanıyor. Bu yüzden kişi bilgisini çıkardık ve
#   modelin yalnızca hareketin nabza etkisini öğrenmesini sağladık.
# - Versiyon 1 (ilk yaklaşım): Görülen kişilerde en iyi (6,34), yeni kişilerde 7,63. Aradaki ~1,3
#   atımlık fark aynı sorunu gösteriyor.
# - Versiyon 2: Kişi bilgisi olmadan nabzın kendisini tahmin etmek en kötüsü (~10,1): model kişinin
#   nabzının hangi seviyede olduğunu bilmiyor.
# - Versiyon 4 (seçilen): Görülen ve yeni kişiler arasındaki fark en küçük (0,27). Dinlenik nabız
#   modelin dışında tutulup sonradan ekleniyor; model yalnızca hareketin etkisini öğreniyor.
#
# ---
# Deneme 2–4: Daha fazla veri, farklı algoritma, ek pencereler
# ------------------------------------------------------------
#
# Bu üç deneme de 14 geliştirme kişisinde 7 katlı çapraz doğrulamayla  ölçüldü: her katta model 12
# kişiyle eğitilip kalan 2 kişide ölçülüyor, her kişi bir kez "yeni kişi" oluyor. Test kişileri
# (p07, p16) yok.
#
# Deneme 2: Bütün veri. Notebook 03'te Random Forest, hız için eğitim dakikalarının rastgele 400
# bininden öğreniyor. Bütün veriyle daha iyi olur mu?
#
# Deneme 3: LightGBM. Büyük tablolarda genellikle Random Forest'tan güçlü olan bir algoritma
# (gradient boosting). Bütün veriyle eğitildi.
#
# Deneme 4: Ek pencereler. Mevcut girdilere (notebook 03, Bölüm 1'deki tablo) hareket geçmişini daha
# ayrıntılı veren beş yeni girdi eklendi. Dördü adımdan, biri (`egz_sonrasi_dk`) egzersiz
# kayıtlarından hesaplanıyor; hepsi simülatörde de hesaplanabilir:
#
# | Yeni girdi | Anlamı |
# |---|---|
# | `adim_2dk` | Son 2 dakikanın adımı (çok kısa geçmiş) |
# | `adim_120dk` | Son 2 saatin adımı (uzun geçmiş) |
# | `adim_maks_10dk` | Son 10 dakikadaki en yoğun dakika |
# | `aktif_dk_30` | Son 30 dakikada kaç dakika aktif (>60 adım) |
# | `egz_sonrasi_dk` | Egzersiz bitiminden beri geçen dakika (toparlanma) |
#
# Kişi bilgisi ve kalori hiçbir denemede girdi değil. Hedef: nabız − dinlenik nabız.
#
# Not:
# - Sonuçlar hesaplanıp `analiz/deneme24_cv_kisi.csv` dosyasına kaydedildi. Aşağıdaki hücre dosya
#   varsa onu okuyor, yoksa yeniden hesaplıyor.


# %%
import os
import lightgbm as lgb

def ek_pencereler(g):
    g = g.sort_values("zaman").set_index("zaman")
    a = g["adim"]
    g["adim_2dk"] = a.rolling("2min").sum()
    g["adim_120dk"] = a.rolling("120min").sum()
    g["adim_maks_10dk"] = a.rolling("10min").max()
    g["aktif_dk_30"] = (a > 60).astype(float).rolling("30min").sum()
    zaman = g.index.values.astype("int64")
    son_egz = pd.Series(np.where(g["egzersiz_turu"] != "yok", zaman, np.nan), index=g.index).ffill()
    g["egz_sonrasi_dk"] = ((zaman - son_egz) / 6e10).clip(0, 121).fillna(121)
    return g.reset_index()

YENI = HAREKET + ["adim_2dk", "adim_120dk", "adim_maks_10dk", "aktif_dk_30", "egz_sonrasi_dk"]


# %%
CV_DOSYA = "analiz/deneme24_cv_kisi.csv"
SIRA = ["Mevcut: RF, 400 bin", "Deneme 2: RF, bütün veri", "Deneme 3: LightGBM, bütün veri",
        "Deneme 4a: RF, 400 bin + ek pencereler", "Deneme 4b: LightGBM, bütün veri + ek pencereler"]

if os.path.exists(CV_DOSYA):
    cv24 = pd.read_csv(CV_DOSYA)
    print("Kayıtlı sonuçlar okundu:", CV_DOSYA)
else:
    t2 = pd.concat([ek_pencereler(g) for _, g in tablo.groupby("participant_id")], ignore_index=True)
    satirlar = []
    for kat, (egitim_k, olcum_k) in enumerate(KATLAR, 1):
        eg = t2[t2["participant_id"].isin(egitim_k)]
        de = t2[t2["participant_id"].isin(olcum_k)]
        y_e, y_d = nm.egitim_hedefi(eg), nm.egitim_hedefi(de).to_numpy()
        orn = eg.sample(n=400_000, random_state=42)

        def rf_cv(veri, girdiler):
            nm.kullan(girdiler)
            m = nm.rf_pipeline(100, 0.5).fit(veri[girdiler], nm.egitim_hedefi(veri))
            nm.kullan(HAREKET)
            return m.predict(de[girdiler])

        def lgb_cv(girdiler):
            X, Xd = eg[girdiler].copy(), de[girdiler].copy()
            X["egzersiz_turu"] = X["egzersiz_turu"].astype(str).astype("category")
            Xd["egzersiz_turu"] = pd.Categorical(Xd["egzersiz_turu"].astype(str), categories=X["egzersiz_turu"].cat.categories)
            m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=200, subsample=0.8,
                                  subsample_freq=1, colsample_bytree=0.8, objective="l1", random_state=42, verbose=-1)
            return m.fit(X, y_e).predict(Xd)

        modeller = dict(zip(SIRA, [lambda: rf_cv(orn, HAREKET), lambda: rf_cv(eg, HAREKET), lambda: lgb_cv(HAREKET),
                                   lambda: rf_cv(orn, YENI), lambda: lgb_cv(YENI)]))
        egz_cv = (de["egzersiz_turu"] != "yok").to_numpy()
        kim = de["participant_id"].to_numpy()
        for ad, f in modeller.items():
            p = f()
            for k in olcum_k:
                s = kim == k
                satirlar.append({"kat": kat, "kişi": k, "deneme": ad, "MAE (tümü)": mae(y_d[s], p[s]),
                                 "MAE (egzersiz)": mae(y_d[s & egz_cv], p[s & egz_cv]) if (s & egz_cv).any() else np.nan})
    cv24 = pd.DataFrame(satirlar)
    cv24.to_csv(CV_DOSYA, index=False)

# Her denemeyi mevcut modelle aynı kişide karşılaştır
kisi_tumu = cv24.pivot_table(index="kişi", columns="deneme", values="MAE (tümü)")[SIRA]
ozet24 = cv24.groupby("deneme")[["MAE (tümü)", "MAE (egzersiz)"]].mean().reindex(SIRA)
ozet24["fark (tümü)"] = ozet24["MAE (tümü)"] - ozet24.loc[SIRA[0], "MAE (tümü)"]
ozet24["fark (egzersiz)"] = ozet24["MAE (egzersiz)"] - ozet24.loc[SIRA[0], "MAE (egzersiz)"]
ozet24.index.name = "deneme (14 kişi, 7 katlı CV)"
goster(ozet24.round(2))


# %%
# Kişi kişi: genel hata (MAE, atım/dk)
kisi_tablo = kisi_tumu.rename(columns={SIRA[0]: "Mevcut", SIRA[1]: "Deneme 2", SIRA[2]: "Deneme 3",
                                       SIRA[3]: "Deneme 4a", SIRA[4]: "Deneme 4b"})
goster(kisi_tablo.round(2))


# Sonuç: Mevcut model (RF, 400 bin dakika) yerinde kalıyor. LightGBM'i kullanmama gerekçemiz: genel
# olarak daha kötü olduğu için değil, egzersiz dakikalarında daha kötü olduğu için. Simülatörde
# modelden istediğimiz şey yük (TRIMP) hesaplamak. Dinlenirken nabız %30 eşiğinin altında kaldığı
# için oradaki hata yükü değiştirmiyor; yük egzersiz dakikalarından geliyor. Üstelik TRIMP nabızla
# üstel arttığı için yüksek nabızdaki hata yükü daha çok bozuyor: p01'de 140 yerine 152 tahmin etmek
# o dakikanın yükünü %36 artırıyor.


# ---
# Deneme 5: Kişiye uyarlama
# -------------------------
#
# Hata kişiye bağlıysa, şu fikir akla geliyor: Yeni bir kişinin ilk haftasındaki gerçek nabızlarına
# bakıp modeli o kişiye göre küçük bir düzeltmeyle ayarlamak.
# - Sabit düzeltme: İlk haftada model bu kişide ortalama kaç atım yanılıyorsa, sonraki tahminlere o
#   kadar ekle ya da çıkar.
# - Ölçek + kayma: İlk haftaya göre "tahmin × a + c" düzeltmesi bul. Bazı kişilerin nabzı harekete
#   daha güçlü tepki veriyor olabilir.
#
# Ölçüm, kişinin ilk haftasından sonraki günlerinde yapıldı. 14 kişi notebook 03'teki 7 kata
# bölündü; her kişi kendisini hiç görmemiş bir modelle tahmin edildi.


# %%
satirlar = []
for egitim_k, olcum_k in KATLAR:
    orn = tablo[tablo["participant_id"].isin(egitim_k)].sample(n=400_000, random_state=42)
    model = nm.rf_pipeline(100, 0.5).fit(orn[HAREKET], nm.egitim_hedefi(orn))
    for k in olcum_k:
        d = tablo[tablo["participant_id"] == k].sort_values("zaman")
        y, p = nm.egitim_hedefi(d).to_numpy(), model.predict(d[HAREKET])
        gun = (d["zaman"] - d["zaman"].iloc[0]).dt.days.to_numpy()
        ilk, sonra = gun < 7, gun >= 7
        kayma = np.median(y[ilk] - p[ilk])
        a, c = np.linalg.lstsq(np.c_[p[ilk], np.ones(ilk.sum())], y[ilk], rcond=None)[0]
        satirlar.append({"kişi": k, "uyarlamasız": mae(y[sonra], p[sonra]),
                         "sabit düzeltme": mae(y[sonra], p[sonra] + kayma),
                         "ölçek + kayma": mae(y[sonra], a * p[sonra] + c)})
uyarla = pd.DataFrame(satirlar).set_index("kişi").sort_index()
uyarla.loc["ORTALAMA"] = uyarla.mean()
uyarla["en iyisi"] = uyarla[["uyarlamasız", "sabit düzeltme", "ölçek + kayma"]].idxmin(axis=1)
# Gösterimde MAE olduğunu belirt (uyarla tablosunun kendisi değişmiyor; özet hücresi onu kullanıyor)
gosterim = uyarla.round(2)
gosterim.columns = pd.MultiIndex.from_tuples([(s, "" if s == "en iyisi" else "MAE") for s in gosterim.columns],
                                             names=[None, "kişi"])
gosterim.index.name = None
# Başlıkları sayılarla aynı hizaya (sağa) al
goster(gosterim)


# - Ortalamada en iyisi uyarlamasız model (~7,35); iki uyarlama yöntemi biraz daha kötü (~7,42 /
#   7,43).
#
# - Neden işe yaramıyor? İlk haftadaki sapma kalıcı değil; kişinin nabzı haftadan haftaya kendi
#   içinde de değişiyor (stres, uyku, hastalık, hava). Model kişide sistematik bir hata yapmıyor;
#   hata çoğunlukla dakikadan dakikaya rastgele.
#
# ---
# Özet: Model neden bu haliyle kaldı?
# -----------------------------------


# %%
ozet = pd.DataFrame([
    {"deneme": "1) Kişi bilgisi eklemek", "ölçüm": "yeni kişiler, 7 kat",
     "mevcut model": ezber.loc["4) Artış · yalnız hareket (SEÇİLEN)", "yeni kişiler"],
     "deneme sonucu": ezber.loc["1) Nabız · hareket + kişi bilgisi", "yeni kişiler"]},
    {"deneme": "2) Bütün veri", "ölçüm": "14 kişi, 7 kat",
     "mevcut model": ozet24.loc[SIRA[0], "MAE (tümü)"], "deneme sonucu": ozet24.loc[SIRA[1], "MAE (tümü)"],
     "fark, egzersiz sırasında": ozet24.loc[SIRA[1], "fark (egzersiz)"]},
    {"deneme": "3) LightGBM", "ölçüm": "14 kişi, 7 kat",
     "mevcut model": ozet24.loc[SIRA[0], "MAE (tümü)"], "deneme sonucu": ozet24.loc[SIRA[2], "MAE (tümü)"],
     "fark, egzersiz sırasında": ozet24.loc[SIRA[2], "fark (egzersiz)"]},
    {"deneme": "4) Ek pencereler", "ölçüm": "14 kişi, 7 kat",
     "mevcut model": ozet24.loc[SIRA[0], "MAE (tümü)"], "deneme sonucu": ozet24.loc[SIRA[3], "MAE (tümü)"],
     "fark, egzersiz sırasında": ozet24.loc[SIRA[3], "fark (egzersiz)"]},
    {"deneme": "5) Kişiye uyarlama", "ölçüm": "14 kişi, ilk haftadan sonra",
     "mevcut model": uyarla.loc["ORTALAMA", "uyarlamasız"], "deneme sonucu": uyarla.loc["ORTALAMA", "sabit düzeltme"]},
]).set_index("deneme")
ozet.insert(3, "fark (deneme − mevcut)", ozet["deneme sonucu"] - ozet["mevcut model"])
goster(ozet.round(2).astype(object).fillna("–"))


# Sonuç:
# 1. Kişi bilgisi gördüğü kişilerde hatayı düşürüyor, ama bunu büyük ölçüde kişileri ezberleyerek
#    yapıyor; yeni kişilerde fayda çok küçük (~0,06 atım). Bu yüzden hedef "dinlenik nabız üstündeki
#    artış" yapıldı ve kişi bilgisi çıkarıldı.
# 2. Daha fazla veri ve daha ayrıntılı pencereler anlamlı bir iyileşme getirmedi. LightGBM genel
#    hatayı ~0,1 atım düşürüyor, ama simülatör için önemli olan egzersiz dakikalarında ~0,2 atım
#    daha kötü.
# 3. Kişiye uyarlama da işe yaramadı.
#
# Kalan hata büyük olasılıkla adım verisinin taşımadığı bilgiden geliyor: stres, kahve, sıcaklık,
# yokuş, ağırlık çalışması, saatin ölçüm gürültüsü. Daha karmaşık bir model bu bilgiyi yaratamaz.
# Model, eldeki girdilerle ulaşılabilecek seviyeye yakın görünüyor.
