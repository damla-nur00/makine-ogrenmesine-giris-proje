"""Dogrulama duzeni karsilastirmasi: 12-2-2 mi, 7 katli mi, 14 katli mi?

Ayni adaylar (7 model, 3 RF ayari, 3 Ridge alpha'si, ablation B-E) uc duzende olculur.
Yalnizca 14 gelistirme kisisi kullanilir; test kisileri (p07, p16) hicbir yerde yok.
  - 12-2-2 (p11, p12): 12 kisiyle egitilir, sabit 2 kiside (p11, p12) olculur.
  - 7 katli           : her katta 12 kisiyle egitilir, kalan 2 kiside olculur.
  - 14 katli          : her katta 13 kisiyle egitilir, kalan 1 kiside olculur.
Her kisinin hatasi ayri kaydedilir -> analiz/nabiz_dogrulama_duzeni.csv (notebook 03, Bolum 3).

Kullanim:  python dogrulama_duzeni.py      (~1,5 saat)
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error as mae
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import nabiz_modeli as nm

CIKTI = nm.ANALIZ / "nabiz_dogrulama_duzeni.csv"
SEED = nm.SEED
A = list(nm.HAREKET_BAGLAM)


def boru(model, olcek):
    return Pipeline([("on_isleme", nm.on_isleme(StandardScaler() if olcek else "passthrough")), ("model", model)])


def lightgbm_tahmin(a, b):
    X, Xd = a[nm.GIRDILER].copy(), b[nm.GIRDILER].copy()
    X["egzersiz_turu"] = X["egzersiz_turu"].astype(str).astype("category")
    Xd["egzersiz_turu"] = pd.Categorical(Xd["egzersiz_turu"].astype(str), categories=X["egzersiz_turu"].cat.categories)
    m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=200, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, objective="l1", random_state=SEED, verbose=-1)
    return m.fit(X, nm.egitim_hedefi(a)).predict(Xd) + b["dinlenik_nabiz"].to_numpy()


# (grup, aday adi, girdiler, egitim verisi, model kurucu)
ADAYLAR = [
    ("model", "Ridge", A, "tum", lambda: nm.ridge_pipeline(0.1)),
    ("model", "Random Forest", A, 400_000, lambda: nm.rf_pipeline(100, 0.5)),
    ("model", "Extra Trees", A, 400_000, lambda: boru(ExtraTreesRegressor(
        n_estimators=100, min_samples_leaf=100, max_features=0.5, n_jobs=-1, random_state=SEED), False)),
    ("model", "HistGradientBoosting", A, "tum", lambda: boru(HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.1, min_samples_leaf=200, random_state=SEED), False)),
    ("model", "LightGBM", A, "tum", None),
    ("model", "Yapay sinir ağı (MLP)", A, 400_000, lambda: boru(MLPRegressor(
        hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=50, random_state=SEED), True)),
    ("model", "KNN (k=50)", A, 100_000, lambda: boru(KNeighborsRegressor(n_neighbors=50, n_jobs=-1), True)),
    ("rf_ayar", "RF leaf=20, mf=0.5", A, 400_000, lambda: nm.rf_pipeline(20, 0.5)),
    ("rf_ayar", "RF leaf=100, mf=1.0", A, 400_000, lambda: nm.rf_pipeline(100, 1.0)),
    ("ridge_ayar", "Ridge alpha=10", A, "tum", lambda: nm.ridge_pipeline(10)),
    ("ridge_ayar", "Ridge alpha=1000", A, "tum", lambda: nm.ridge_pipeline(1000)),
]
for _kod, _girdiler in list(nm.DENEYLER.items())[1:]:          # B, C, D, E (A = yukaridaki modeller)
    ADAYLAR.append(("ablation", "RF " + _kod[:2], _girdiler, 400_000, lambda: nm.rf_pipeline(100, 0.5)))
    ADAYLAR.append(("ablation", "Ridge " + _kod[:2], _girdiler, "tum", lambda: nm.ridge_pipeline(0.1)))

DUZENLER = ["12-2-2 (p11, p12)", "7 katlı", "14 katlı"]


def bolumler(t, duzen):
    kisiler = t["participant_id"].to_numpy()
    if duzen == "12-2-2 (p11, p12)":
        v = np.isin(kisiler, ["p11", "p12"])
        return [(np.where(~v)[0], np.where(v)[0])]
    return list(GroupKFold({"7 katlı": 7, "14 katlı": 14}[duzen]).split(t, groups=kisiler))


def main():
    tablo = pd.read_pickle(nm.TABLO).dropna(subset=["ATL_onceki", "CTL_onceki"])
    t = tablo[~tablo["participant_id"].isin(["p07", "p16"])].reset_index(drop=True)
    satirlar = []
    for duzen in DUZENLER:
        for kat, (tr, te) in enumerate(bolumler(t, duzen), 1):
            a, b = t.iloc[tr], t.iloc[te]
            egz = (b["egzersiz_turu"] != "yok").to_numpy()
            for grup, ad, girdiler, n, kur in ADAYLAR:
                nm.kullan(girdiler)
                veri = a if n == "tum" else a.sample(n=n, random_state=SEED)
                p = (lightgbm_tahmin(veri, b) if ad == "LightGBM"
                     else nm.tahmin_et(kur().fit(veri[nm.GIRDILER], nm.egitim_hedefi(veri)), b))
                for kisi in b["participant_id"].unique():
                    s = (b["participant_id"] == kisi).to_numpy()
                    satirlar.append({"kat": kat, "kişi": kisi, "grup": grup, "aday": ad,
                                     "MAE": mae(b["nabiz"][s], p[s]), "MAE egzersiz": mae(b["nabiz"][s & egz], p[s & egz]),
                                     "düzen": duzen})
            nm.kullan(A)
            print(duzen, "kat", kat, "bitti", flush=True)
    pd.DataFrame(satirlar).to_csv(CIKTI, index=False)
    print("Kaydedildi:", CIKTI)


if __name__ == "__main__":
    main()
