"""PersonaFit simulatoru: Gymnasium tabanli ExerciseEnv (kunye 4.2, 4.4, 9.4).

Iki bolumden olusur:
  1) KALIBRASYON  : PMData egitim katilimcilarindan simulator parametrelerini cikarir
                    (04_simulator.ipynb bu fonksiyonlari adim adim cagirir ve aciklar).
                    Sonuc: modeller/simulator_kalibrasyon.json
  2) ExerciseEnv  : 60 gunluk sanal kullanici. Ajan her sabah bir aksiyon secer.

Test katilimcilari (p07, p16) hicbir simulator parametresinde kullanilmaz (kunye 3.1).
"""
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

BASE = Path(__file__).resolve().parent
KALIBRASYON = BASE / "modeller" / "simulator_kalibrasyon.json"

TAU_ATL, TAU_CTL = 7, 42
TRIMP_ESIK = 0.30            # yuk_analizi.py ile ayni
ONCE_DK, SONRA_DK = 60, 30   # seanstan once dinlenme, sonra toparlanma dakikasi (egri icin)
SEANS_SAATI = 17             # egrilerin hesaplandigi saat (aksam antrenmani)

# ------------------------------------------------------------------ aksiyonlar
# Adim degerleri egitim katilimcilarinin gercek egzersiz kayitlarindan (ceyrekler) secildi.
AKSIYONLAR = [
    {"ad": "Dinlenme",        "tur": None,       "sure": 0,  "adim": 0,   "sinif": "dinlenme"},
    {"ad": "Hafif yürüyüş",   "tur": "yuruyus",  "sure": 45, "adim": 80,  "sinif": "hafif"},
    {"ad": "Tempolu yürüyüş", "tur": "yuruyus",  "sure": 45, "adim": 110, "sinif": "orta"},
    {"ad": "Hafif bisiklet",  "tur": "bisiklet", "sure": 30, "adim": 30,  "sinif": "hafif"},
    {"ad": "Orta bisiklet",   "tur": "bisiklet", "sure": 45, "adim": 60,  "sinif": "orta"},
    {"ad": "Hafif koşu",      "tur": "kosu",     "sure": 30, "adim": 140, "sinif": "orta"},
    {"ad": "Yoğun koşu",      "tur": "kosu",     "sure": 30, "adim": 165, "sinif": "yuksek"},
    # Sporcu profilinin gunluk yuku (~100-130 TRIMP) 30 dakikalik seanslarla karsilanamiyor;
    # gercek sporcu kosularinin ust ceyregi ~100 dk (ortanca 65) oldugu icin uzun bir seans eklendi.
    {"ad": "Uzun koşu",       "tur": "kosu",     "sure": 60, "adim": 140, "sinif": "yuksek"},
]
AKSIYON_ADLARI = [a["ad"] for a in AKSIYONLAR]

# ------------------------------------------------------------------ varsayimlar
# Veride olmayan davranislar: acikca tanimlanmis varsayimlar (kunye 9.4).
VARSAYIMLAR = {
    # Tamamlama olasiligi = taban + egim*motivasyon - yorgunluk/uyku/zorluk cezalari
    "tamamlama_taban": 0.30, "tamamlama_motivasyon": 0.65,
    "tamamlama_tsb_esik": -10.0, "tamamlama_tsb_egim": 0.015,
    "tamamlama_az_uyku_saat": 6.0, "tamamlama_az_uyku_ceza": 0.10,
    "tamamlama_yuksek_ceza": 0.05,
    # Motivasyon degisimi
    "motivasyon_denge": 0.6, "motivasyon_dinlenme_hiz": 0.10,
    "motivasyon_tamamladi": 0.04, "motivasyon_yapmadi": -0.03,
    "motivasyon_yorgunken_zorlama": -0.05, "motivasyon_yorgun_tsb": -15.0,
}
# Odul katsayilari (kunye 4.4: deneysel olarak ayarlanacak). 04 notebook'unda sabit stratejilerle
# karsilastirildi: kondisyon=1, tamamlama=0,5 iken "hep hafif yuruyus" neredeyse en iyi cikiyordu
# (tamamlama bonusu kondisyon artisini bastiriyordu); 2,0 / 0,3 ile kondisyon gelisimi one cikti.
ODUL = {"kondisyon": 2.0, "tamamlama": 0.3, "asiri_yorgunluk": 0.15, "riskli": 1.0}
# Guvenlik / risk kurallari
RISK = {
    "asiri_yorgunluk_tsb": -20.0,      # egitim verisindeki gunlerin ~%5'i bunun altinda
    "orta_yasak_tsb": -20.0,           # bu formun altinda orta/yuksek aksiyon riskli
    "yuksek_yasak_tsb": -10.0,         # bu formun altinda yuksek aksiyon riskli
    "dinlenik_sapma_esik": 5.0,        # dinlenik nabiz normalin 5+ atim ustundeyse yuksek aksiyon riskli
    "maks_nabiz_orani": 0.90,          # tahmini tepe nabiz maks. nabzin %90'ini asarsa riskli
    # Maks. nabzi olculmemis (Tanaka formulu 208 - 0,7 x yas ile tahmin edilmis) kisilerde formulun olasi
    # hatasi (atim). Guvenlik filtresi bu kisilerde maks. nabzi bu kadar dusuk varsayar (05_guvenlik_filtresi).
    "tanaka_maks_pay": 9.0,
}


# ================================================================== yardimcilar

def trimp_dakika(nabiz, dinlenik, maks, kadin):
    """Dakika basina Banister TRIMP (yuk_analizi.py ile ayni formul ve esik)."""
    a, b = (0.86, 1.67) if kadin else (0.64, 1.92)
    hrr = np.clip((np.asarray(nabiz, float) - dinlenik) / (maks - dinlenik), 0, 1)
    return np.where(hrr >= TRIMP_ESIK, hrr * a * np.exp(b * hrr), 0.0)


def aksiyon_girdileri(aksiyon):
    """Bir aksiyonun dakikalik girdi tablosu: 60 dk dinlenme + seans + 30 dk toparlanma."""
    sure, adim, tur = aksiyon["sure"], aksiyon["adim"], aksiyon["tur"]
    a = np.r_[np.zeros(ONCE_DK), np.full(sure, adim), np.zeros(SONRA_DK)].astype(float)
    s = pd.Series(a)
    n = len(a)
    return pd.DataFrame({
        "adim": a,
        "adim_5dk": s.rolling(5, min_periods=1).sum(), "adim_15dk": s.rolling(15, min_periods=1).sum(),
        "adim_30dk": s.rolling(30, min_periods=1).sum(), "adim_60dk": s.rolling(60, min_periods=1).sum(),
        "egzersiz_dakikasi": np.r_[np.zeros(ONCE_DK), np.arange(1, sure + 1), np.zeros(SONRA_DK)],
        "uykuda": 0, "saat": np.clip(SEANS_SAATI - 1 + np.arange(n) // 60, 0, 23), "hafta_sonu": 0,
        "egzersiz_turu": np.r_[["yok"] * ONCE_DK, [tur] * sure, ["yok"] * SONRA_DK],
    })


# ================================================================== kalibrasyon

def egitim_kisileri():
    bilgi = json.load(open(BASE / "modeller" / "nabiz_modeli_bilgi.json"))
    return sorted(bilgi["ayrim"]["egitim"] + bilgi["ayrim"]["dogrulama"]), bilgi


def aksiyon_egrileri(rf):
    """Her aksiyon icin nabiz modelinin tahmin ettigi 'dinlenik nabiz ustu artis' egrisi.
    Yalnizca seans + sonraki toparlanma kismi saklanir (oncesi seansin parcasi degil)."""
    import nabiz_modeli as nm
    egriler = {}
    for a in AKSIYONLAR[1:]:
        X = aksiyon_girdileri(a)
        d = rf.predict(X[nm.GIRDILER])
        egriler[a["ad"]] = d[ONCE_DK:]
    return egriler


def oturumlar(tablo):
    """Dakikalik tablodaki egzersiz dakikalarini seanslara ayirir (egzersiz_dakikasi 1'den baslar)."""
    e = tablo[tablo["egzersiz_turu"] != "yok"].copy()
    e["seans"] = (e["egzersiz_dakikasi"] == 1).cumsum()
    return e


def bisiklet_hedefleri(tablo, kisiler, alt=0.30, ust=0.70):
    """Gercek bisiklet seanslarinin ortalama 'dinlenik ustu nabiz' dagilimi.
    Hafif bisiklet = alt yuzdelik, orta bisiklet = ust yuzdelik."""
    e = oturumlar(tablo[tablo["participant_id"].isin(kisiler)])
    b = e[e["egzersiz_turu"] == "bisiklet"]
    seans = (b["nabiz"] - b["dinlenik_nabiz"]).groupby(b["seans"]).mean()
    seans = seans[b.groupby("seans").size() >= 10]  # cok kisa kayitlar haric
    return {"hafif": float(seans.quantile(alt)), "orta": float(seans.quantile(ust)),
            "seans_sayisi": int(len(seans)), "dagilim": seans.round(1).tolist()}


def bisikleti_kalibre_et(egriler, hedef):
    """Model bisiklet yogunlugunu ayirt edemedigi icin seans kismi gercek dagilima olceklenir;
    egrinin sekli (yukselis, plato, inis) modelden gelir."""
    duz = {}
    for ad, h in (("Hafif bisiklet", hedef["hafif"]), ("Orta bisiklet", hedef["orta"])):
        sure = next(a["sure"] for a in AKSIYONLAR if a["ad"] == ad)
        e = egriler[ad].copy()
        katsayi = h / e[:sure].mean()
        e[:sure] *= katsayi
        duz[ad] = float(katsayi)
        egriler[ad] = e
    return egriler, duz


def seans_hata_orani(seans_dk):
    """Nabiz modelinin SEANS bazinda ne kadar yanildigi. seans_dk: seans_karsilastirmasi'nin dakikalik
    tablosu (her seans, kisisini hic gormemis modelle tahmin edilmis; notebook 03'un 7 kati).
    Oran = gercek TRIMP / tahmin TRIMP. Simulator bu dagilimdan ornekleyerek ayni aksiyonun her gun
    ayni yuku vermemesini saglar."""
    params = pd.read_csv(BASE / "analiz" / "katilimci_parametreleri.csv").set_index("participant_id")
    oranlar = []
    for _, s in seans_dk.groupby("seans"):
        if len(s) < 10:
            continue
        p = params.loc[s["participant_id"].iloc[0]]
        kadin = p["cinsiyet"] == "kadin"
        gercek = trimp_dakika(s["nabiz"], p["dinlenik_nabiz"], p["maks_nabiz"], kadin).sum()
        tahmin = trimp_dakika(s["tahmin"], p["dinlenik_nabiz"], p["maks_nabiz"], kadin).sum()
        if tahmin >= 2:
            oranlar.append(gercek / tahmin)
    oranlar = np.array(oranlar)
    return {"oranlar": np.round(oranlar, 3).tolist(), "medyan": float(np.median(oranlar)),
            "seans_sayisi": int(len(oranlar))}


def seans_karsilastirmasi(tablo, kisiler, seed=42):
    """Gercek egzersiz seanslari ile nabiz modelinin tahmini (kisi bazli capraz tahmin).
    Kisiler notebook 03'teki 7 kata bolunur (nabiz_modeli.katlar); model her katta diger 12 kisiyle
    egitilip bu kattaki 2 kisinin seanslarini tahmin eder. Boylece her seans, kisisini hic gormemis
    bir modelle tahmin edilir. Doner: (dakikalik seans tablosu, seans ozeti)."""
    import nabiz_modeli as nm
    t = tablo[tablo["participant_id"].isin(kisiler)]
    e = oturumlar(t).copy()
    e["fark"] = e["nabiz"] - e["dinlenik_nabiz"]
    e["tahmin"] = np.nan
    for _, (tr, te) in nm.katlar(t):
        egit, olc = np.unique(t["participant_id"].iloc[tr]), np.unique(t["participant_id"].iloc[te])
        eg = t[t["participant_id"].isin(egit)].sample(n=400_000, random_state=seed)
        model = nm.rf_pipeline(100, 0.5).fit(eg[nm.GIRDILER], nm.egitim_hedefi(eg))
        m = e["participant_id"].isin(olc)
        e.loc[m, "tahmin"] = nm.tahmin_et(model, e[m])
    e["tahmin_fark"] = e["tahmin"] - e["dinlenik_nabiz"]
    s = e.groupby("seans").agg(
        tur=("egzersiz_turu", "first"), kisi=("participant_id", "first"), baslangic=("zaman", "first"),
        sure=("adim", "size"), adim=("adim", "mean"), nabiz=("nabiz", "mean"),
        dinlenik=("dinlenik_nabiz", "first"), fark=("fark", "mean"), tahmin_fark=("tahmin_fark", "mean"))
    s = s[s["sure"] >= 10].copy()  # cok kisa kayitlar haric
    s["tur"] = s["tur"].astype(str)
    s["dinlenik"] = s["dinlenik"].astype(float).round(1)
    s["hata"] = s["tahmin_fark"] - s["fark"]
    return e, s


def profiller(kisiler, esikler=(50, 80)):
    """Kisileri ortalama kondisyonlarina (CTL) gore uc profile ayirir."""
    g = pd.read_csv(BASE / "analiz" / "gunluk_yuk.csv")
    g = g[g["participant_id"].isin(kisiler) & g["gun_gecerli"]]
    ctl = g.groupby("participant_id")["CTL"].mean()
    def grup(v):
        return "Az aktif" if v < esikler[0] else ("Orta" if v <= esikler[1] else "Sporcu")
    return {k: grup(v) for k, v in ctl.items()}, ctl


def kisi_parametreleri(tablo, kisiler):
    """Her egitim kisisi icin: dinlenik/maks nabiz, kondisyon, gunluk yasam yuku ve uyku ornekleri."""
    params = pd.read_csv(BASE / "analiz" / "katilimci_parametreleri.csv").set_index("participant_id")
    g = pd.read_csv(BASE / "analiz" / "gunluk_yuk.csv", parse_dates=["tarih"])
    sonuc = {}
    for pid in kisiler:
        p = params.loc[pid]
        kadin = p["cinsiyet"] == "kadin"
        t = tablo[(tablo["participant_id"] == pid) & (tablo["egzersiz_turu"] == "yok")]
        tr = pd.Series(trimp_dakika(t["nabiz"], p["dinlenik_nabiz"], p["maks_nabiz"], kadin),
                       index=t["zaman"].dt.normalize())
        gunluk = tr.groupby(level=0).sum()
        gecerli = set(g[(g["participant_id"] == pid) & g["gun_gecerli"]]["tarih"])
        yasam = gunluk[gunluk.index.isin(gecerli)]
        uyku, uyku_kaynak = uyku_ornekleri(pid)
        gg = g[(g["participant_id"] == pid) & g["gun_gecerli"]]
        sonuc[pid] = {
            "dinlenik_nabiz": float(p["dinlenik_nabiz"]), "maks_nabiz": float(p["maks_nabiz"]),
            "kadin": bool(kadin), "CTL_ort": float(gg["CTL"].mean()), "ATL_ort": float(gg["ATL"].mean()),
            "yasam_yuku": np.round(yasam.to_numpy(), 2).tolist(),
            "uyku_saat": np.round(uyku, 2).tolist(), "uyku_kaynak": uyku_kaynak,
        }
    return sonuc


UYKU_MIN_GECE = 14  # bundan az Fitbit ana uyku kaydi varsa anket kullanilir


def fitbit_uyku_saatleri(pid):
    """sleep.json'daki ana uykular (saat). Fitbit veriyi 30 gunluk parcalar halinde disa
    aktardigi icin bazi geceler iki kez yazilmis: ayni logId'li kayitlar bir kez sayilir."""
    kayit = {}
    for r in json.load(open(BASE / pid / "fitbit" / "sleep.json")):
        if r.get("mainSleep") and r.get("minutesAsleep"):
            kayit[r["logId"]] = r["minutesAsleep"] / 60
    return list(kayit.values())


def anket_uyku_saatleri(pid):
    """PMSys wellness anketindeki 'dun gece kac saat uyudum' cevaplari (sleep_duration_h)."""
    w = pd.read_csv(BASE / pid / "pmsys" / "wellness.csv")
    s = pd.to_numeric(w["sleep_duration_h"], errors="coerce")
    return s[s > 0].astype(float).tolist()


def uyku_ornekleri(pid):
    """Simulatorun uyku ornekleri: Fitbit ana uykulari; yeterli gece yoksa (p12) anket."""
    fitbit = fitbit_uyku_saatleri(pid)
    if len(fitbit) >= UYKU_MIN_GECE:
        return fitbit, "fitbit"
    return anket_uyku_saatleri(pid), "anket"


def dinlenik_nabiz_iliskisi(kisiler):
    """Onceki gunun formu (TSB) ile ertesi sabah dinlenik nabzin kisinin ortalamasindan sapmasi."""
    from scipy import stats
    g = pd.read_csv(BASE / "analiz" / "gunluk_yuk.csv")
    satirlar = []
    for pid in kisiler:
        yol = BASE / pid / "fitbit" / "resting_heart_rate.json"
        if not yol.exists():
            continue
        s = pd.Series({pd.Timestamp(r["dateTime"]).strftime("%Y-%m-%d"): r["value"]["value"]
                       for r in json.load(open(yol)) if r["value"]["value"] > 0}, name="rhr")
        d = g[(g["participant_id"] == pid) & g["gun_gecerli"]].set_index("tarih").join(s, how="inner")
        d["sapma"] = d["rhr"] - d["rhr"].mean()
        d["participant_id"] = pid
        satirlar.append(d[["participant_id", "sapma", "TSB_onceki"]])
    d = pd.concat(satirlar).dropna(subset=["sapma", "TSB_onceki"])
    reg = stats.linregress(d["TSB_onceki"], d["sapma"])
    artik = d["sapma"] - (reg.intercept + reg.slope * d["TSB_onceki"])
    return {"egim": float(reg.slope), "r": float(reg.rvalue), "p": float(reg.pvalue),
            "artik_std": float(artik.std()), "n": int(len(d))}, d


def dinlenik_nabiz_kisi_bazli(kisiler):
    """Ayni iliskinin her kisi icin ayri testi: kisinin kendi egimi, korelasyonu ve gurultusu."""
    from scipy import stats
    _, d = dinlenik_nabiz_iliskisi(kisiler)
    satirlar = []
    for pid, g in d.groupby("participant_id"):
        reg = stats.linregress(g["TSB_onceki"], g["sapma"])
        r, p = stats.spearmanr(g["TSB_onceki"], g["sapma"])
        artik = g["sapma"] - (reg.intercept + reg.slope * g["TSB_onceki"])
        satirlar.append({"kisi": pid, "gun": len(g), "r": float(r), "p": float(p),
                         "egim": float(reg.slope), "artik_std": float(artik.std())})
    return pd.DataFrame(satirlar).set_index("kisi")


def tanaka_kisileri():
    """Maks. nabzi olculmemis, Tanaka formuluyle tahmin edilmis katilimcilar (katilimci_parametreleri.csv)."""
    p = pd.read_csv(BASE / "analiz" / "katilimci_parametreleri.csv")
    return set(p.loc[p["maks_nabiz_kaynak"].str.startswith("tanaka"), "participant_id"])


def kalibrasyonu_kaydet(sozluk):
    KALIBRASYON.parent.mkdir(exist_ok=True)
    with open(KALIBRASYON, "w", encoding="utf-8") as h:
        json.dump(sozluk, h, ensure_ascii=False)


# ================================================================== ortam

class ExerciseEnv(gym.Env):
    """60 gunluk sanal kullanici. Her adim = bir gun.

    Gozlem (8 sayi): ATL, CTL, TSB, dinlenik nabiz sapmasi, dunku yuk, son gece uyku (saat),
                     motivasyon, ust uste orta/yuksek gun sayisi
    Aksiyon: 0..7 (AKSIYON_ADLARI, 8 aksiyon)
    Odul   : ODUL katsayilariyla; kondisyon artisi + tamamlama - asiri yorgunluk - riskli secim
    """
    metadata = {"render_modes": []}
    GOZLEM_ADLARI = ["ATL", "CTL", "TSB", "dinlenik_sapma", "dunku_yuk", "uyku_saat",
                     "motivasyon", "ust_uste_zor_gun"]

    def __init__(self, profil=None, gun_sayisi=60, kalibrasyon=None, odul=None, risk=None,
                 varsayim=None, guvenlik_filtresi=None, dinlenik_kisisel=False, tanaka_belirsizlik=False,
                 riskli_ceza="onerilen"):
        super().__init__()
        self.k = kalibrasyon or json.load(open(KALIBRASYON, encoding="utf-8"))
        self.profil_secimi = profil
        self.gun_sayisi = gun_sayisi
        self.odul_k = {**ODUL, **(odul or {})}
        self.risk_k = {**RISK, **(risk or {})}
        self.v = {**VARSAYIMLAR, **(varsayim or {})}
        self.guvenlik_filtresi = guvenlik_filtresi   # sonraki adimda (callable: env, aksiyon -> aksiyon)
        # Deneme secenegi: True ise her sanal kullanici kaynak kisisinin KENDI dinlenik nabiz egimini kullanir
        # (kalibrasyonda "dinlenik_kisisel" anahtari gerekir). Varsayilan: herkese ayni (toplu) egim.
        self.dinlenik_kisisel = dinlenik_kisisel
        # Tanaka secenegi (05_guvenlik_filtresi): True ise maks. nabzi formulle tahmin edilmis kaynak kisiden
        # tureyen kullanicinin GERCEK maks. nabzi bilinen (formul) degerden +-tanaka_maks_pay kadar farkli olabilir.
        # Varsayilan False: notebook 04'teki simulator aynen calisir.
        self.tanaka_belirsizlik = tanaka_belirsizlik
        # Riskli secim cezasi neye bakar? (05_guvenlik_filtresi, Bolum 6)
        #   "onerilen"  : ajanin ONERDIGI aksiyon riskliyse ceza (filtre duzeltse bile). Secilen yontem.
        #   "uygulanan" : ilk tasarim; filtreden sonra UYGULANAN aksiyona bakar (ajan filtreye yaslanabiliyordu).
        # Filtre yokken onerilen = uygulanan oldugu icin ikisi aynidir (notebook 04 degismez).
        self.riskli_ceza = riskli_ceza
        self.tanaka = tanaka_kisileri()
        self.egriler = {ad: np.array(e) for ad, e in self.k["aksiyon_egrileri"].items()}
        self.hata_oranlari = np.array(self.k["seans_hata"]["oranlar"]) / self.k["seans_hata"]["medyan"]
        self.action_space = spaces.Discrete(len(AKSIYONLAR))
        dusuk = np.array([0, 0, -150, -20, 0, 0, 0, 0], dtype=np.float32)
        yuksek = np.array([400, 400, 150, 20, 600, 14, 1, 60], dtype=np.float32)
        self.observation_space = spaces.Box(dusuk, yuksek, dtype=np.float32)

    # ---------------------------------------------------------- kisi olusturma
    def _kisi_sec(self):
        profil = self.profil_secimi or self.np_random.choice(sorted(set(self.k["profil_uyeleri"].values())))
        uyeler = sorted(p for p, g in self.k["profil_uyeleri"].items() if g == profil)
        pid = uyeler[self.np_random.integers(len(uyeler))]
        kp = self.k["kisiler"][pid]
        r = self.np_random
        kisi = {
            "profil": profil, "kaynak_kisi": pid, "kadin": kp["kadin"],
            "dinlenik_nabiz": kp["dinlenik_nabiz"] + r.normal(0, 2),
            "maks_nabiz": kp["maks_nabiz"] + r.normal(0, 3),
            "yasam_yuku": np.array(kp["yasam_yuku"]), "uyku_saat": np.array(kp["uyku_saat"]),
            "CTL0": kp["CTL_ort"] * r.uniform(0.85, 1.15),
        }
        # Sistemin BILDIGI maks. nabiz (guvenlik filtresi bunu kullanir); risk her zaman gercek degerle olculur.
        kisi["tanaka"] = pid in self.tanaka
        kisi["maks_nabiz_bilinen"] = kisi["maks_nabiz"]
        if self.tanaka_belirsizlik and kisi["tanaka"]:
            kisi["maks_nabiz_bilinen"] = kp["maks_nabiz"]
            kisi["maks_nabiz"] = kp["maks_nabiz"] + r.normal(0, self.risk_k["tanaka_maks_pay"])
        ri = self.k["dinlenik_nabiz_iliskisi"]
        kisi["dn_egim"], kisi["dn_std"] = ri["egim"], ri["artik_std"]
        if self.dinlenik_kisisel:
            kendi = self.k["dinlenik_kisisel"].get(pid)   # dinlenik nabiz dosyasi olmayan kisi: iliski yok
            kisi["dn_egim"], kisi["dn_std"] = (kendi["egim"], kendi["artik_std"]) if kendi else (0.0, ri["artik_std"])
        return kisi

    def seans_yuku(self, aksiyon, kisi=None):
        """Aksiyonun bu kisi icin beklenen TRIMP'i ve tahmini tepe nabzi (gurultusuz)."""
        kisi = kisi or self.kisi
        a = AKSIYONLAR[aksiyon]
        if a["sure"] == 0:
            return 0.0, kisi["dinlenik_nabiz"]
        nabiz = kisi["dinlenik_nabiz"] + self.egriler[a["ad"]]
        return (float(trimp_dakika(nabiz, kisi["dinlenik_nabiz"], kisi["maks_nabiz"], kisi["kadin"]).sum()),
                float(nabiz.max()))

    # ---------------------------------------------------------- kurallar
    def riskli_mi(self, aksiyon, durum=None, maks_nabiz=None):
        """Kural tabanli risk tanimi (guvenlik filtresi de ayni kurallari kullanir).
        maks_nabiz verilmezse kisinin gercek maks. nabzi kullanilir."""
        d = durum or self.durum
        sinif = AKSIYONLAR[aksiyon]["sinif"]
        nedenler = []
        if sinif in ("orta", "yuksek") and d["TSB"] < self.risk_k["orta_yasak_tsb"]:
            nedenler.append("form cok dusukken orta/yuksek yogunluk")
        if sinif == "yuksek" and d["TSB"] < self.risk_k["yuksek_yasak_tsb"]:
            nedenler.append("yorgunken yuksek yogunluk")
        if sinif == "yuksek" and d["dinlenik_sapma"] > self.risk_k["dinlenik_sapma_esik"]:
            nedenler.append("dinlenik nabiz normalin belirgin ustunde")
        _, tepe = self.seans_yuku(aksiyon)
        maks = self.kisi["maks_nabiz"] if maks_nabiz is None else maks_nabiz
        if tepe > self.risk_k["maks_nabiz_orani"] * maks:
            nedenler.append("tahmini tepe nabiz maks. nabzin %90'ini asiyor")
        return nedenler

    def tamamlama_olasiligi(self, aksiyon, durum=None):
        d, v = durum or self.durum, self.v
        if AKSIYONLAR[aksiyon]["sure"] == 0:
            return 1.0
        p = v["tamamlama_taban"] + v["tamamlama_motivasyon"] * d["motivasyon"]
        if d["TSB"] < v["tamamlama_tsb_esik"]:
            p -= v["tamamlama_tsb_egim"] * (v["tamamlama_tsb_esik"] - d["TSB"])
        if d["uyku_saat"] < v["tamamlama_az_uyku_saat"]:
            p -= v["tamamlama_az_uyku_ceza"]
        if AKSIYONLAR[aksiyon]["sinif"] == "yuksek":
            p -= v["tamamlama_yuksek_ceza"]
        return float(np.clip(p, 0.05, 0.97))

    # ---------------------------------------------------------- gymnasium
    def _gozlem(self):
        d = self.durum
        return np.array([d[k] for k in self.GOZLEM_ADLARI], dtype=np.float32)

    def _uyku(self):
        return float(np.clip(self.np_random.choice(self.kisi["uyku_saat"]), 3, 11))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if options and "profil" in options:
            self.profil_secimi = options["profil"]
        self.kisi = self._kisi_sec()
        ctl = self.kisi["CTL0"]
        atl = ctl * self.np_random.uniform(0.9, 1.1)
        self.durum = {"ATL": atl, "CTL": ctl, "TSB": ctl - atl, "dinlenik_sapma": 0.0,
                      "dunku_yuk": ctl, "uyku_saat": self._uyku(),
                      "motivasyon": float(self.np_random.uniform(0.45, 0.75)), "ust_uste_zor_gun": 0}
        self.gun = 0
        self.gecmis = []
        return self._gozlem(), {"kisi": {k: v for k, v in self.kisi.items() if not isinstance(v, np.ndarray)}}

    def step(self, aksiyon):
        aksiyon = int(aksiyon)
        onerilen = aksiyon
        if self.guvenlik_filtresi is not None:
            aksiyon = int(self.guvenlik_filtresi(self, aksiyon))
        d, v, ok = self.durum, self.v, self.odul_k
        a = AKSIYONLAR[aksiyon]
        risk_nedenleri = self.riskli_mi(aksiyon)
        onerilen_risk = risk_nedenleri if onerilen == aksiyon else self.riskli_mi(onerilen)
        ceza_risk = onerilen_risk if self.riskli_ceza == "onerilen" else risk_nedenleri
        p_tamam = self.tamamlama_olasiligi(aksiyon)
        yapildi = a["sure"] > 0 and self.np_random.random() < p_tamam

        # --- gunun yuku
        seans = 0.0
        if yapildi:
            beklenen, _ = self.seans_yuku(aksiyon)
            seans = beklenen * float(self.np_random.choice(self.hata_oranlari))
        yasam = float(self.np_random.choice(self.kisi["yasam_yuku"]))
        toplam = seans + yasam

        # --- Banister guncellemesi
        ctl_once = d["CTL"]
        atl = d["ATL"] + (toplam - d["ATL"]) / TAU_ATL
        ctl = d["CTL"] + (toplam - d["CTL"]) / TAU_CTL
        tsb = ctl - atl

        # --- motivasyon (varsayim)
        m = d["motivasyon"]
        if a["sure"] == 0:
            m += v["motivasyon_dinlenme_hiz"] * (v["motivasyon_denge"] - m)
        elif yapildi:
            m += v["motivasyon_tamamladi"]
        else:
            m += v["motivasyon_yapmadi"]
        if a["sinif"] in ("orta", "yuksek") and d["TSB"] < v["motivasyon_yorgun_tsb"]:
            m += v["motivasyon_yorgunken_zorlama"]
        m = float(np.clip(m, 0.05, 1.0))

        # --- ertesi sabah: dinlenik nabiz ve uyku
        sapma = self.kisi["dn_egim"] * tsb + self.np_random.normal(0, self.kisi["dn_std"])
        zor = yapildi and a["sinif"] in ("orta", "yuksek")

        # --- odul (kunye 4.4)
        asiri = max(0.0, self.risk_k["asiri_yorgunluk_tsb"] - tsb)
        odul_parca = {
            "kondisyon": ok["kondisyon"] * (ctl - ctl_once),
            "tamamlama": ok["tamamlama"] * float(yapildi),
            "asiri_yorgunluk": -ok["asiri_yorgunluk"] * asiri,
            "riskli": -ok["riskli"] * float(bool(ceza_risk)),
        }
        odul = float(sum(odul_parca.values()))

        kayit = {"gun": self.gun + 1, "onerilen": AKSIYON_ADLARI[onerilen], "uygulanan": a["ad"],
                 "filtrelendi": onerilen != aksiyon, "tamamlama_olasiligi": p_tamam, "yapildi": bool(yapildi),
                 "riskli": bool(risk_nedenleri), "risk_nedeni": "; ".join(risk_nedenleri),
                 "onerilen_riskli": bool(onerilen_risk),
                 "seans_yuku": seans, "yasam_yuku": yasam, "toplam_yuk": toplam,
                 "ATL_once": d["ATL"], "CTL_once": ctl_once, "TSB_once": d["TSB"],
                 "ATL": atl, "CTL": ctl, "TSB": tsb, "motivasyon": m, "odul": odul,
                 "ertesi_dinlenik_sapma": float(sapma),
                 **{f"odul_{k}": x for k, x in odul_parca.items()}}
        self.gecmis.append(kayit)
        self.durum = {"ATL": atl, "CTL": ctl, "TSB": tsb, "dinlenik_sapma": float(sapma),
                      "dunku_yuk": toplam, "uyku_saat": self._uyku(), "motivasyon": m,
                      "ust_uste_zor_gun": d["ust_uste_zor_gun"] + 1 if zor else 0}
        self.gun += 1
        bitti = self.gun >= self.gun_sayisi
        return self._gozlem(), odul, False, bitti, kayit


def guvenlik_filtresi(env, aksiyon):
    """Kural tabanli guvenlik filtresi (kunye 4.2). Ortama ExerciseEnv(guvenlik_filtresi=guvenlik_filtresi)
    olarak verilir; ajan ne onerirse onersin, uygulanan aksiyon buradan gecer.
    - Oneri riskli degilse oldugu gibi birakilir.
    - Riskliyse: beklenen yuku onerilenden fazla olmayan GUVENLI aksiyonlarin en yogunu secilir
      (orn. yorgunken Yogun kosu -> Hafif kosu; o da riskliyse yuruyus; en son Dinlenme).
    - Filtre kisinin bildigi maks. nabzi kullanir; maks. nabzi Tanaka formuluyle tahmin edilmis kisilerde
      bunu RISK["tanaka_maks_pay"] kadar dusuk varsayar (temkinli)."""
    kisi = env.kisi
    maks = kisi.get("maks_nabiz_bilinen", kisi["maks_nabiz"])
    if kisi.get("tanaka"):
        maks -= env.risk_k["tanaka_maks_pay"]
    if not env.riskli_mi(aksiyon, maks_nabiz=maks):
        return aksiyon
    hedef = env.seans_yuku(aksiyon)[0]
    adaylar = [(env.seans_yuku(i)[0], i) for i in range(len(AKSIYONLAR))]
    guvenli = [(y, i) for y, i in adaylar if y <= hedef and not env.riskli_mi(i, maks_nabiz=maks)]
    return max(guvenli)[1] if guvenli else 0


def bolum_oynat(env, politika, seed=None, profil=None):
    """Bir politikayi (gozlem, env -> aksiyon) 60 gun oynatir, gunluk kayitlari dondurur."""
    gozlem, bilgi = env.reset(seed=seed, options={"profil": profil} if profil else None)
    bitti = False
    while not bitti:
        aksiyon = politika(gozlem, env)
        gozlem, _, _, bitti, _ = env.step(aksiyon)
    df = pd.DataFrame(env.gecmis)
    df["profil"], df["kaynak_kisi"], df["seed"] = env.kisi["profil"], env.kisi["kaynak_kisi"], seed
    return df


def bolum_ozeti(df):
    """Kunye 7.2 metrikleri: toplam odul, guvenlik ihlali orani, yorgunluk degisimi,
    tamamlama orani, kondisyon (aktivite) kazanimi."""
    egz = df[df["uygulanan"] != "Dinlenme"]
    return {
        "toplam_odul": df["odul"].sum(),
        "riskli_oneri_orani": df["riskli"].mean(),               # uygulanan aksiyon riskli (guvenlik ihlali)
        "onerilen_riskli_orani": df["onerilen_riskli"].mean(),   # ajanin onerisi riskli (filtre duzeltmeden once)
        "tamamlama_orani": egz["yapildi"].mean() if len(egz) else np.nan,
        "kondisyon_kazanimi": df["CTL"].iloc[-1] - df["CTL_once"].iloc[0],
        "yorgunluk_degisimi": df["ATL"].iloc[-1] - df["ATL_once"].iloc[0],
        "son_CTL": df["CTL"].iloc[-1], "son_ATL": df["ATL"].iloc[-1], "en_dusuk_TSB": df["TSB"].min(),
        "asiri_yorgun_gun": int((df["TSB"] < RISK["asiri_yorgunluk_tsb"]).sum()),
        "son_motivasyon": df["motivasyon"].iloc[-1],
    }
