"""Adim 3-4: Nabiz yaniti modeli (denetimli ogrenme).

Soru: "Bu kisi su an bu kadar hareket ediyorsa (ve son dakikalarda bu kadar hareket
ettiyse) nabzi kac olur?"

Her satir = bir katilimcinin bir dakikasi.
  Hedef   : o dakikanin nabzinin kisinin DINLENIK NABZININ NE KADAR USTUNE ciktigi
            (tahmine dinlenik nabiz geri eklenerek nabiz elde edilir). Boylece model
            kisiyi degil hareketin etkisini ogrenir; yeni bir kisiye genellenir.
  Girdiler: yalnizca simulatorun bilebilecegi seyler
            - hareket: bu dakikanin ve son 5/15/30/60 dakikanin adim sayisi
            - egzersiz: tur (yuruyus/kosu/bisiklet/diger) ve egzersizin kacinci dakikasi
            - baglam : saat, hafta sonu, uykuda mi
  Ablation (DENEYLER): girdi gruplari 7 katli capraz dogrulamayla denendi (Bolum 7, notebook 03).
  Kullanilmayanlar (veri sizintisi):
            - kalori: Fitbit dakikalik kaloriyi nabizdan hesapliyor
            - onceki dakikalarin nabzi: model "nabiz bir onceki dakikaya yakindir"
              ezberini ogrenir, aktiviteye tepkiyi ogrenmez

Ayrim katilimci bazli (kunye 5.2): 2 test kisisi (seed 42) yalnizca en sonda, bir kez kullanilir.
Kalan 14 kisi "gelistirme" kisileridir: ayar secimi ve ablation bu 14 kiside katilimci bazli
7 katli capraz dogrulamayla yapilir (her katta 12 kisiyle egitilir, 2 kiside olculur); son
modeller bu 14 kisiyle egitilir. Test kisileri hicbir egitimde ve secimde kullanilmaz.
(bilgi dosyasindaki "egitim" / "dogrulama" listeleri birlikte bu 14 kisidir; simulator
seans hata dagilimi icin bu ayrimi kullanir.)
Modeller: Ridge (dogrusal baseline) ve Random Forest. Ayrica "egitim ortalamasi"
naif baseline'i, modellerin bir sey ogrenip ogrenmedigini gormek icin.

Kullanim:
  python nabiz_modeli.py tablo   -> analiz/dakikalik_tablo.pkl  (~4 dk)
  python nabiz_modeli.py egit    -> modeller/*.joblib, analiz/nabiz_modeli_*.csv
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = Path(__file__).resolve().parent
ANALIZ = BASE / "analiz"
MODELLER = BASE / "modeller"
TABLO = ANALIZ / "dakikalik_tablo.pkl"
SEED = 42

EGZERSIZ_GRUBU = {
    "Walk": "yuruyus", "Hike": "yuruyus",
    "Run": "kosu", "Treadmill": "kosu",
    "Outdoor Bike": "bisiklet", "Bike": "bisiklet", "Spinning": "bisiklet",
}
SAYISAL = ["adim", "adim_5dk", "adim_15dk", "adim_30dk", "adim_60dk",
           "egzersiz_dakikasi", "uykuda", "saat", "hafta_sonu"]
KATEGORIK = ["egzersiz_turu"]
GIRDILER = SAYISAL + KATEGORIK
HEDEF = "nabiz"


# ------------------------------------------------------------------ tablo

def load_json(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig") as h:
        return json.load(h)


def minute_steps(fitbit):
    s = pd.DataFrame(load_json(fitbit / "steps.json")).drop_duplicates("dateTime")
    s.index = pd.to_datetime(s["dateTime"])
    return pd.to_numeric(s["value"], errors="coerce").rename("adim")


def interval_minutes(starts, ends, labels, index):
    """Her dakikaya, icine dustugu araligin etiketini ve araligin kacinci dakikasi oldugunu yazar."""
    etiket = np.full(len(index), "yok", dtype=object)
    dakika = np.zeros(len(index), dtype=np.int32)
    for s, e, lab in zip(starts, ends, labels):
        i0, i1 = index.searchsorted(s), index.searchsorted(e)
        if i1 > i0:
            etiket[i0:i1] = lab
            dakika[i0:i1] = np.arange(1, i1 - i0 + 1)
    return etiket, dakika


def build_participant(pdir, params, gunluk):
    import yuk_analizi as ya
    pid = pdir.name
    fitbit = pdir / "fitbit"
    nabiz = ya.minute_hr(fitbit).rename("nabiz")
    adim = minute_steps(fitbit)

    # Tam dakika ekseni. Adim kaydi olmayan dakikalar 0 adim sayilir: bazi katilimcilarda
    # Fitbit sifir adimli dakikalari disa aktarmamis (bu dakikalar cogunlukla gece ve
    # nabiz cok dusuk; ornegin p02'de ortalama 48). Saat takili degilse zaten nabiz yoktur.
    tam = pd.date_range(min(nabiz.index.min(), adim.index.min()),
                        max(nabiz.index.max(), adim.index.max()), freq="min")
    a0 = adim.reindex(tam).fillna(0)
    df = pd.DataFrame({"nabiz": nabiz.reindex(tam), "adim": a0}, index=tam)
    for w in (5, 15, 30, 60):
        df[f"adim_{w}dk"] = a0.rolling(w, min_periods=1).sum()

    ex = load_json(fitbit / "exercise.json")
    starts = [pd.Timestamp(r["startTime"]) for r in ex]
    ends = [s + pd.Timedelta(milliseconds=r.get("duration") or 0) for s, r in zip(starts, ex)]
    labels = [EGZERSIZ_GRUBU.get(r.get("activityName"), "diger") for r in ex]
    df["egzersiz_turu"], df["egzersiz_dakikasi"] = interval_minutes(starts, ends, labels, tam)

    sl = load_json(fitbit / "sleep.json")
    s_st = [pd.Timestamp(r["startTime"]) for r in sl]
    s_en = [pd.Timestamp(r["endTime"]) for r in sl]
    uyku, _ = interval_minutes(s_st, s_en, ["uyku"] * len(sl), tam)
    df["uykuda"] = (uyku == "uyku").astype(np.int8)

    df["saat"] = tam.hour.astype(np.int8)
    df["hafta_sonu"] = (tam.dayofweek >= 5).astype(np.int8)
    df["yas"] = params["yas"]
    df["kadin"] = int(params["cinsiyet"] == "kadin")
    df["maks_nabiz"] = params["maks_nabiz"]
    df["dinlenik_nabiz"] = params["dinlenik_nabiz"]

    g = gunluk[gunluk["participant_id"] == pid].set_index("tarih")[["ATL_onceki", "CTL_onceki"]]
    gun = pd.Series(tam.normalize(), index=tam)
    df["ATL_onceki"] = gun.map(g["ATL_onceki"]).to_numpy()
    df["CTL_onceki"] = gun.map(g["CTL_onceki"]).to_numpy()

    # Yalnizca nabzin olculdugu (saatin takili oldugu) dakikalar
    df = df[df["nabiz"].notna()].copy()
    df.insert(0, "participant_id", pid)
    df.index.name = "zaman"
    float_cols = df.select_dtypes("float64").columns
    df[float_cols] = df[float_cols].astype(np.float32)
    return df.reset_index()


def build_table():
    params = pd.read_csv(ANALIZ / "katilimci_parametreleri.csv").set_index("participant_id")
    gunluk = pd.read_csv(ANALIZ / "gunluk_yuk.csv", parse_dates=["tarih"])
    parts = []
    for pdir in sorted(p for p in BASE.glob("p[0-9][0-9]") if p.is_dir()):
        t0 = time.time()
        part = build_participant(pdir, params.loc[pdir.name], gunluk)
        parts.append(part)
        print(f"{pdir.name}: {len(part):>7} dakika ({time.time() - t0:.0f} sn)", flush=True)
    tablo = pd.concat(parts, ignore_index=True)
    tablo["egzersiz_turu"] = tablo["egzersiz_turu"].astype("category")
    tablo.to_pickle(TABLO)
    print(f"Toplam {len(tablo)} dakika -> {TABLO}")
    return tablo


# ------------------------------------------------------------------ ayrim

def participant_split(pids, seed=SEED):
    """Katilimci bazli ayrim: 2 test kisisi; kalan 14 kisi gelistirme kumesi ("egitim" + "dogrulama"
    etiketleri birlikte; secimler bu 14 kiside 7 katli CV ile). Ayni kisinin verisi iki kumede birden olamaz."""
    rng = np.random.default_rng(seed)
    karisik = list(rng.permutation(sorted(pids)))
    return {"test": sorted(karisik[:2]), "dogrulama": sorted(karisik[2:4]), "egitim": sorted(karisik[4:])}


# ------------------------------------------------------------------ modeller

def on_isleme(sayisal_islem):
    """Sayisal girdiler (Ridge icin olceklenir) + kategorik girdiler (one-hot)."""
    adimlar = [("sayisal", sayisal_islem, list(SAYISAL))]
    kategorik = [c for c in KATEGORIK if c in GIRDILER]
    if kategorik:
        adimlar.append(("kategorik", OneHotEncoder(handle_unknown="ignore"), kategorik))
    return ColumnTransformer(adimlar)


def ridge_pipeline(alpha):
    return Pipeline([("on_isleme", on_isleme(StandardScaler())), ("model", Ridge(alpha=alpha))])


def rf_pipeline(min_leaf, max_features):
    rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=min_leaf, max_features=max_features,
                               n_jobs=-1, random_state=SEED)
    return Pipeline([("on_isleme", on_isleme("passthrough")), ("model", rf)])


def metrics(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": r2_score(y, p)}


def egitim_hedefi(df):
    """Model, nabzin kisinin dinlenik nabzinin ne kadar USTUNE ciktigini ogrenir."""
    return df[HEDEF] - df["dinlenik_nabiz"]


def tahmin_et(model, df):
    """Model ciktisini (dinlenik ustu artis) tekrar nabza cevirir."""
    return model.predict(df[GIRDILER]) + df["dinlenik_nabiz"].to_numpy()


def kullan(girdiler):
    """Deneylerde girdi listesini degistirmek icin (pipeline'lar bu listeleri okur)."""
    SAYISAL[:] = [g for g in girdiler if g not in KATEGORIK]
    GIRDILER[:] = list(girdiler)


def iki_model(egitim, ridge_alpha, rf_ayar, rf_n=400_000):
    ridge = ridge_pipeline(ridge_alpha).fit(egitim[GIRDILER], egitim_hedefi(egitim))
    orneklem = egitim.sample(n=min(rf_n, len(egitim)), random_state=SEED)
    rf = rf_pipeline(*rf_ayar).fit(orneklem[GIRDILER], egitim_hedefi(orneklem))
    return ridge, rf


RIDGE_ALPHA = 0.1   # 7 katli CV'de alpha 0,1 / 10 / 1000 arasi fark <= ~0,01 atim (etkisiz); 0,1'de birakildi
AYAR_ADAYLARI = [("Ridge", "alpha=0.1", 0.1), ("Ridge", "alpha=10", 10), ("Ridge", "alpha=1000", 1000),
                 ("Random Forest", "min_samples_leaf=20, max_features=0.5", (20, 0.5)),
                 ("Random Forest", "min_samples_leaf=100, max_features=0.5", (100, 0.5)),
                 ("Random Forest", "min_samples_leaf=100, max_features=1.0", (100, 1.0))]


def katlar(gelistirme, kat=7):
    """Katilimci bazli 7 kat: her katta 12 kisiyle egitilir, kalan 2 kiside olculur."""
    from sklearn.model_selection import GroupKFold
    return enumerate(GroupKFold(kat).split(gelistirme, groups=gelistirme["participant_id"]), 1)


def ayar_secimi(gelistirme):
    """Hiperparametre adaylari, 14 gelistirme kisisinde 7 katli CV. Her kisinin hatasi ayri."""
    satirlar = []
    for k, (tr, te) in katlar(gelistirme):
        a, b = gelistirme.iloc[tr], gelistirme.iloc[te]
        orn = a.sample(n=400_000, random_state=SEED)
        egz = (b["egzersiz_turu"] != "yok").to_numpy()
        for model, ad, ayar in AYAR_ADAYLARI:
            m = (ridge_pipeline(ayar).fit(a[GIRDILER], egitim_hedefi(a)) if model == "Ridge"
                 else rf_pipeline(*ayar).fit(orn[GIRDILER], egitim_hedefi(orn)))
            p = tahmin_et(m, b)
            for kisi in b["participant_id"].unique():
                s = (b["participant_id"] == kisi).to_numpy()
                satirlar.append({"kat": k, "kişi": kisi, "model": model, "ayar": ad,
                                 "MAE": mean_absolute_error(b[HEDEF][s], p[s]),
                                 "MAE egzersiz": mean_absolute_error(b[HEDEF][s & egz], p[s & egz])})
        print(f"  ayar secimi: kat {k} bitti", flush=True)
    return pd.DataFrame(satirlar)


def capraz_dogrulama(gelistirme, ridge_alpha, rf_ayar):
    """Secilen ayarlarla 7 katli CV (yalnizca 14 gelistirme kisisi; test kisileri hic yok).
    Naif baseline, Ridge ve Random Forest; her kisinin metrikleri ayri."""
    satirlar = []
    for k, (tr, te) in katlar(gelistirme):
        a, b = gelistirme.iloc[tr], gelistirme.iloc[te]
        ridge, rf = iki_model(a, ridge_alpha, rf_ayar)
        egz = (b["egzersiz_turu"] != "yok").to_numpy()
        kim = b["participant_id"].to_numpy()
        for ad, p in (("Egitim ortalamasi (naif)", np.full(len(b), a[HEDEF].mean())),
                      ("Ridge", tahmin_et(ridge, b)), ("Random Forest", tahmin_et(rf, b))):
            for kisi in np.unique(kim):
                s = kim == kisi
                satirlar.append({"kat": k, "kisi": kisi, "model": ad, **metrics(b[HEDEF][s], p[s]),
                                 "MAE_egzersiz": mean_absolute_error(b[HEDEF][s & egz], p[s & egz])})
    return pd.DataFrame(satirlar)


HAREKET_BAGLAM = ["adim", "adim_5dk", "adim_15dk", "adim_30dk", "adim_60dk",
                  "egzersiz_dakikasi", "uykuda", "saat", "hafta_sonu", "egzersiz_turu"]
DENEYLER = {
    "A) Secilen: hareket + baglam": HAREKET_BAGLAM,
    "B) + kisi bilgisi (yas, cinsiyet, maks. nabiz)": HAREKET_BAGLAM + ["yas", "kadin", "maks_nabiz"],
    "C) + onceki gun yorgunluk (ATL, CTL)": HAREKET_BAGLAM + ["ATL_onceki", "CTL_onceki"],
    "D) Yalnizca bu dakikanin adimi": ["adim"],
    "E) Egzersiz bilgisi yok": [g for g in HAREKET_BAGLAM if g not in ("egzersiz_turu", "egzersiz_dakikasi")],
}


def train():
    tablo = pd.read_pickle(TABLO)
    tablo = tablo.dropna(subset=["ATL_onceki", "CTL_onceki"])  # her kisinin ilk gunu (deney C icin)
    kullan(DENEYLER["A) Secilen: hareket + baglam"])
    ayrim = participant_split(tablo["participant_id"].unique())
    print("Ayrim:", ayrim)
    kume = {k: tablo[tablo["participant_id"].isin(v)] for k, v in ayrim.items()}
    for k, v in kume.items():
        print(f"  {k:10s}: {len(v):>8} dakika")
    egitim, dog = kume["egitim"], kume["dogrulama"]
    gelistirme = tablo[~tablo["participant_id"].isin(ayrim["test"])]   # 14 kisi; test kisileri yok
    sonuc = []

    # --- 1) Hiperparametre secimi: 14 gelistirme kisisinde 7 katli capraz dogrulama ---
    hp = ayar_secimi(gelistirme)
    hp.round(4).to_csv(ANALIZ / "nabiz_hiperparametre_cv.csv", index=False)
    rf_hp = hp[hp["model"] == "Random Forest"].groupby("ayar")["MAE"].mean()
    rf_ayar = dict((ad, ayar) for _, ad, ayar in AYAR_ADAYLARI)[rf_hp.idxmin()]
    ridge_alpha = RIDGE_ALPHA
    print("Secilen ayarlar: RF", rf_ayar, "| Ridge alpha", ridge_alpha, flush=True)

    # --- 2) Son modeller (14 gelistirme kisisi) ve test kumesi (yalnizca burada, bir kez) ---
    son_egitim = pd.concat([egitim, dog])
    ridge, rf = iki_model(son_egitim, ridge_alpha, rf_ayar, rf_n=450_000)
    test = kume["test"].copy()
    test["tahmin_ortalama"] = son_egitim[HEDEF].mean()
    test["tahmin_ridge"] = tahmin_et(ridge, test)
    test["tahmin_rf"] = tahmin_et(rf, test)
    durum = np.where(test["egzersiz_turu"] != "yok", "egzersiz sirasinda",
                     np.where(test["uykuda"] == 1, "uykuda", "gunluk yasam"))
    for ad, kol in (("Egitim ortalamasi (naif)", "tahmin_ortalama"), ("Ridge", "tahmin_ridge"),
                    ("Random Forest", "tahmin_rf")):
        sonuc.append({"model": ad, "ayar": "secilen", "kume": "test", **metrics(test[HEDEF], test[kol])})
        for d in ("egzersiz sirasinda", "gunluk yasam", "uykuda"):
            m = durum == d
            sonuc.append({"model": ad, "ayar": "secilen", "kume": f"test / {d}",
                          **metrics(test.loc[m, HEDEF], test.loc[m, kol])})
        for pid, s in test.groupby("participant_id"):
            sonuc.append({"model": ad, "ayar": "secilen", "kume": f"test / {pid}", **metrics(s[HEDEF], s[kol])})
    sonuc = pd.DataFrame(sonuc).round({"MAE": 3, "RMSE": 3, "R2": 3})
    sonuc.to_csv(ANALIZ / "nabiz_modeli_sonuclari.csv", index=False, encoding="utf-8-sig")
    print(sonuc[sonuc["kume"].str.startswith("test")].to_string(index=False), flush=True)

    # --- 3) Ozellik onemi (Random Forest, permutasyon, test orneklemi) ---
    from sklearn.inspection import permutation_importance
    ornek = test.sample(n=min(60_000, len(test)), random_state=SEED)
    pi = permutation_importance(rf, ornek[GIRDILER], egitim_hedefi(ornek), n_repeats=3,
                                random_state=SEED, n_jobs=-1, scoring="neg_mean_absolute_error")
    pd.DataFrame({"girdi": GIRDILER, "MAE_artisi": pi.importances_mean.round(3)}) \
        .sort_values("MAE_artisi", ascending=False) \
        .to_csv(ANALIZ / "nabiz_ozellik_onemi.csv", index=False, encoding="utf-8-sig")

    MODELLER.mkdir(exist_ok=True)
    joblib.dump(ridge, MODELLER / "nabiz_ridge.joblib")
    joblib.dump(rf, MODELLER / "nabiz_rf.joblib", compress=3)
    json.dump({"ayrim": {k: [str(x) for x in v] for k, v in ayrim.items()},
               "secim_yontemi": "14 gelistirme kisisinde katilimci bazli 7 katli capraz dogrulama",
               "ridge_alpha": ridge_alpha,
               "rf_ayar": list(rf_ayar), "girdiler": list(GIRDILER),
               "hedef": "nabiz - dinlenik_nabiz (tahmine dinlenik nabiz geri eklenir)"},
              open(MODELLER / "nabiz_modeli_bilgi.json", "w"), indent=2)
    test[["participant_id", "zaman", HEDEF, "adim", "egzersiz_turu", "egzersiz_dakikasi", "uykuda",
          "dinlenik_nabiz", "tahmin_ortalama", "tahmin_ridge", "tahmin_rf"]] \
        .to_pickle(ANALIZ / "nabiz_test_tahminleri.pkl")

    # --- 4) Capraz dogrulama ve ablation deneyleri (14 gelistirme kisisi, 7 kat) ---
    tum = []
    for ad, girdiler in DENEYLER.items():
        kullan(girdiler)
        cv = capraz_dogrulama(gelistirme, ridge_alpha, rf_ayar)
        cv.insert(0, "deney", ad)
        tum.append(cv)
        o = cv.groupby("model")["MAE"].mean().round(2)
        print(f"{ad}: Ridge {o['Ridge']} | RF {o['Random Forest']}", flush=True)
    kullan(DENEYLER["A) Secilen: hareket + baglam"])
    pd.concat(tum).round(4).to_csv(ANALIZ / "nabiz_capraz_dogrulama.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    komut = sys.argv[1] if len(sys.argv) > 1 else ""
    if komut == "tablo":
        build_table()
    elif komut == "egit":
        train()
    else:
        print(__doc__)
