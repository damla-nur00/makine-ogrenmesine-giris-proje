"""Adim 1-2: Nabizdan gunluk antrenman yuku (TRIMP) ve Banister ATL/CTL/TSB.

Cikti (analiz/ klasoru):
  gunluk_yuk.csv           Her satir bir katilimci-gun
  katilimci_parametreleri.csv  Her katilimci icin kullanilan maks./dinlenik nabiz
  korelasyon_sonuclari.csv Hesaplanan yuk ile oz bildirimli wellness arasindaki iliski

Yontem
  Dakikalik nabiz: 5-15 sn'de bir yapilan ham olcumlerin dakika ortalamasi.
  Nabiz rezervi orani  HRr = (HR - HRdinlenik) / (HRmaks - HRdinlenik), [0, 1] araligina kirpilir.
  Banister TRIMP (dakika basina) = HRr * 0.64 * e^(1.92*HRr)  (erkek)
                                  HRr * 0.86 * e^(1.67*HRr)  (kadin)
  Yalnizca HRr >= ESIK olan dakikalar sayilir (gunluk dusuk nabiz yukun gurultusunu onler).
  ATL (yorgunluk, 7 gun) ve CTL (kondisyon, 42 gun) ustel hareketli ortalamadir:
      X_t = X_{t-1} + (TRIMP_t - X_{t-1}) / tau
  TSB (form) = CTL - ATL.

Zamanlama: Wellness anketi cogunlukla sabah dolduruldugu icin d gunu cevabi,
d-1 gunu sonuna kadar biriken yukle (ATL_onceki, CTL_onceki, TSB_onceki) karsilastirilir.
Not: PMSys olceginde fatigue puani YUKSEK = daha DINC (readiness ile pozitif iliskili).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parent
OUT = BASE / "analiz"
TZ = "Europe/Oslo"
ESIK = 0.3          # TRIMP'e sayilacak en dusuk nabiz rezervi orani
TAU_ATL, TAU_CTL = 7, 42
MIN_GUN_KAPSAM = 0.5  # gunun en az %50'sinde nabiz olcumu olmali (12 saat)


def load_json(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig") as h:
        return json.load(h)


def profile_table():
    o = pd.read_excel(BASE / "participant-overview.xlsx", header=1)
    o["pid"] = o["Participant ID"].astype(str).str.strip()
    o["cinsiyet"] = o["Gender"].astype(str).str.strip().str.replace("\xa0", "").str.lower()
    o["yas"] = pd.to_numeric(o["Age"], errors="coerce")
    o["maks_nabiz_beyan"] = pd.to_numeric(o["Max heart rate"], errors="coerce")
    return o.set_index("pid")[["cinsiyet", "yas", "maks_nabiz_beyan"]]


def minute_hr(fitbit):
    recs = load_json(fitbit / "heart_rate.json")
    hr = pd.DataFrame({
        "zaman": pd.to_datetime([r["dateTime"] for r in recs]),
        "bpm": [r["value"]["bpm"] for r in recs],
    })
    del recs
    hr = hr.drop_duplicates("zaman")
    hr["dakika"] = hr["zaman"].dt.floor("min")
    return hr.groupby("dakika")["bpm"].mean()


def daily_steps(fitbit):
    recs = load_json(fitbit / "steps.json")
    s = pd.DataFrame(recs).drop_duplicates("dateTime")
    s["tarih"] = pd.to_datetime(s["dateTime"]).dt.normalize()
    s["value"] = pd.to_numeric(s["value"], errors="coerce")
    return s.groupby("tarih")["value"].sum().rename("adim")


UYKU_SKORU_MIN_GECE = 14   # sleep_score.csv'deki dinlenik nabza guvenmek icin en az gece sayisi
DINLENIK_MIN_KAPSAM = 0.5  # resting_heart_rate.json, nabiz verisi olan gunlerin en az yarisini kapsamali


def dinlenik_eski_gunluk_p5(hr_min):
    """ESKI YONTEM (deneme olarak saklaniyor, artik kullanilmiyor): her gunun TUM dakikalarinin
    %5'lik nabzi, gunlerin ortancasi. Gece takilan saatlerde derin uyku nabzini yakalar;
    Fitbit dinlenik nabzindan ~6 atim dusuk cikiyor (notebook 01, Bolum 2)."""
    return float(hr_min.groupby(hr_min.index.normalize()).quantile(0.05).median())


def uyku_dakikalari(fitbit, index):
    """Her dakikanin sleep.json'daki bir uyku kaydinin icinde olup olmadigi."""
    uyku = np.zeros(len(index), dtype=bool)
    for r in load_json(fitbit / "sleep.json"):
        i0, i1 = index.searchsorted(pd.Timestamp(r["startTime"])), index.searchsorted(pd.Timestamp(r["endTime"]))
        uyku[i0:i1] = True
    return uyku


def dinlenik_gunduz_p5(fitbit, hr_min, min_dk=300):
    """Gunduz (07-23) uyanik dakikalarin %5'lik nabzi, gunlerin ortancasi. Gece verisi kullanmadigi
    icin saatin gece takilip takilmamasindan etkilenmez; Fitbit dinlenik nabzina ortalama ~1,4 atim yakin."""
    idx = hr_min.index
    secim = (idx.hour >= 7) & (idx.hour < 23) & ~uyku_dakikalari(fitbit, idx)
    h = hr_min[secim]
    g = h.groupby(h.index.normalize())
    return float(g.quantile(0.05)[g.size() >= min_dk].median())


def trimp_dakika(nabiz, dinlenik, maks, kadin):
    """Dakika basina Banister TRIMP (build_participant icindeki hesapla ayni formul ve esik)."""
    a, b = (0.86, 1.67) if kadin else (0.64, 1.92)
    hrr = np.clip((np.asarray(nabiz, float) - dinlenik) / (maks - dinlenik), 0, 1)
    return np.where(hrr >= ESIK, hrr * a * np.exp(b * hrr), 0.0)


def resting_hr(fitbit, hr_min):
    """Dinlenik nabiz, oncelik sirasiyla:
    1) Fitbit'in gunluk dinlenik nabzi (resting_heart_rate.json), ortanca
       - ancak dosya nabiz verisi olan gunlerin en az %50'sini kapsiyorsa (DINLENIK_MIN_KAPSAM).
         Kisa dosya (or. p04: yalnizca son 35 gun) tum donemi temsil etmez; o zaman 2'ye gecilir.
    2) Fitbit'in uyku skoru dosyasindaki gecelik dinlenik nabiz (sleep_score.csv), ortanca (en az 14 gece)
    3) Gunduz uyanik dakikalarin %5'lik nabzi (dinlenik_gunduz_p5)
    Kapsami kisa olan dosyanin yerine gecebilecek uyku skoru yoksa, kisa dosya yine de kullanilir."""
    recs = load_json(fitbit / "resting_heart_rate.json")
    gunluk = {}
    for r in recs:
        v = (r.get("value") or {}).get("value", 0)
        if v > 0:
            gunluk.setdefault(r["dateTime"][:10], v)   # ayni gun tekrarlanirsa ilk kayit
    vals = list(gunluk.values())
    veri_gunu = hr_min.index.normalize().nunique()
    kapsam_yeterli = veri_gunu > 0 and len(vals) / veri_gunu >= DINLENIK_MIN_KAPSAM
    if vals and kapsam_yeterli:
        return float(np.median(vals)), "fitbit_dinlenik_medyan"
    skor = fitbit / "sleep_score.csv"
    if skor.exists():
        v = pd.read_csv(skor)["resting_heart_rate"]
        v = v[v > 0]
        if len(v) >= UYKU_SKORU_MIN_GECE:
            kaynak = "fitbit_uyku_skoru_medyan" if not vals else "fitbit_uyku_skoru_medyan_dinlenik_dosyasi_kisa"
            return float(v.median()), kaynak
    if vals:
        return float(np.median(vals)), "fitbit_dinlenik_medyan"
    return dinlenik_gunduz_p5(fitbit, hr_min), "gunduz_uyanik_p5_medyan"


def ewma(load, tau, start=0.0):
    # start: baslangic degeri. Sifirdan baslamak ilk haftalarda CTL'yi dusuk,
    # TSB'yi yapay olarak negatif gosterir; kisinin ilk gunlerinin ortalamasi verilir.
    out, x = [], start
    for v in load:
        x = x + (v - x) / tau
        out.append(x)
    return np.array(out)


def wellness(pmsys):
    w = pd.read_csv(pmsys / "wellness.csv")
    t = pd.to_datetime(w["effective_time_frame"], utc=True, format="ISO8601").dt.tz_convert(TZ)
    w["tarih"] = t.dt.tz_localize(None).dt.normalize()
    w = w.drop(columns=["effective_time_frame", "soreness_area"])
    return w.groupby("tarih").last()


def srpe_daily(pmsys):
    path = pmsys / "srpe.csv"
    if not path.exists():
        return pd.Series(dtype=float, name="srpe_yuk")
    s = pd.read_csv(path)
    t = pd.to_datetime(s["end_date_time"], utc=True, format="ISO8601").dt.tz_convert(TZ)
    s["tarih"] = t.dt.tz_localize(None).dt.normalize()
    s["yuk"] = s["perceived_exertion"] * s["duration_min"]
    return s.groupby("tarih")["yuk"].sum().rename("srpe_yuk")


def build_participant(pdir, prof):
    pid = pdir.name
    fitbit = pdir / "fitbit"
    hr_min = minute_hr(fitbit)
    hr_rest, rest_src = resting_hr(fitbit, hr_min)

    yas = prof.loc[pid, "yas"]
    hr_max = prof.loc[pid, "maks_nabiz_beyan"]
    max_src = "beyan"
    if pd.isna(hr_max):
        hr_max = 208 - 0.7 * yas  # Tanaka formulu
        max_src = "tanaka_208-0.7*yas"
    kadin = prof.loc[pid, "cinsiyet"].startswith("f")
    a, b = (0.86, 1.67) if kadin else (0.64, 1.92)

    hrr = ((hr_min - hr_rest) / (hr_max - hr_rest)).clip(0, 1)
    trimp_min = (hrr * a * np.exp(b * hrr)).where(hrr >= ESIK, 0.0)  # = trimp_dakika(...)

    day = hr_min.index.normalize()
    g = pd.DataFrame({
        "trimp": trimp_min.groupby(day).sum(),
        "nabiz_olcum_dk": hr_min.groupby(day).size(),
        "yuksek_nabiz_dk": (hrr >= ESIK).groupby(day).sum(),
        "nabiz_ort": hr_min.groupby(day).mean().round(1),
    })
    # Butun takvim gunleri (eksik gunler dahil)
    idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
    g = g.reindex(idx)
    g.index.name = "tarih"
    g["nabiz_olcum_dk"] = g["nabiz_olcum_dk"].fillna(0)
    g["kapsam"] = (g["nabiz_olcum_dk"] / 1440).round(3)
    g["gun_gecerli"] = g["kapsam"] >= MIN_GUN_KAPSAM
    # Gecersiz gunlerde yuk bilinmiyor: ATL/CTL'yi bozmamak icin kisinin gecerli
    # gunlerdeki medyan yuku ile doldurulur ve isaretlenir.
    med = g.loc[g["gun_gecerli"], "trimp"].median()
    g["trimp_doldurulmus"] = g["trimp"].where(g["gun_gecerli"], med)
    start = float(g.loc[g["gun_gecerli"], "trimp"].head(14).mean())
    g["ATL"] = ewma(g["trimp_doldurulmus"].to_numpy(), TAU_ATL, start).round(2)
    g["CTL"] = ewma(g["trimp_doldurulmus"].to_numpy(), TAU_CTL, start).round(2)
    g["TSB"] = (g["CTL"] - g["ATL"]).round(2)
    g["trimp"] = g["trimp"].round(2)
    g["trimp_doldurulmus"] = g["trimp_doldurulmus"].round(2)
    # Son 7 gunde gecerli gun orani (ATL'nin guvenilirligi)
    g["gecerli_7g"] = g["gun_gecerli"].astype(float).rolling(7, min_periods=1).mean().round(2)

    # sRPE tabanli alternatif yuk (oz bildirim)
    sr = srpe_daily(pdir / "pmsys").reindex(idx).fillna(0)
    g["srpe_yuk"] = sr.to_numpy()
    g["ATL_srpe"] = ewma(sr.to_numpy(), TAU_ATL, float(sr.head(14).mean())).round(1)

    g = g.join(daily_steps(fitbit), how="left")

    # Onceki gun sonu degerleri (sabah anketiyle karsilastirma icin)
    for col in ("ATL", "CTL", "TSB", "ATL_srpe", "gecerli_7g"):
        g[f"{col}_onceki"] = g[col].shift(1)
    g["dun_trimp"] = g["trimp"].shift(1)

    w = wellness(pdir / "pmsys").add_prefix("wellness_")
    g = g.join(w, how="left")
    g.insert(0, "participant_id", pid)
    params = {
        "participant_id": pid, "cinsiyet": "kadin" if kadin else "erkek", "yas": yas,
        "maks_nabiz": round(float(hr_max), 1), "maks_nabiz_kaynak": max_src,
        "dinlenik_nabiz": round(hr_rest, 1), "dinlenik_nabiz_kaynak": rest_src,
        "gozlenen_nabiz_p99_9": round(float(hr_min.quantile(0.999)), 1),
        "gecerli_gun": int(g["gun_gecerli"].sum()), "toplam_gun": len(g),
    }
    return g.reset_index(), params


def spearman(x, y):
    m = x.notna() & y.notna()
    if m.sum() < 10 or x[m].nunique() < 2 or y[m].nunique() < 2:
        return np.nan, np.nan, int(m.sum())
    r, p = stats.spearmanr(x[m], y[m])
    return r, p, int(m.sum())


def correlations(df):
    preds = ["ATL_onceki", "TSB_onceki", "CTL_onceki", "dun_trimp", "ATL_srpe_onceki"]
    targets = ["wellness_fatigue", "wellness_readiness", "wellness_soreness",
               "wellness_sleep_quality", "wellness_mood", "wellness_stress"]
    d = df[df["gecerli_7g_onceki"] >= 0.7].copy()  # son 7 gunun en az 5'i gecerli
    rows = []
    for x in preds:
        for y in targets:
            # (1) Havuzlanmis ham korelasyon
            r, p, n = spearman(d[x], d[y])
            # (2) Kisi ici: her katilimcida ayri korelasyon, sonra ortalama
            per = []
            for _, sub in d.groupby("participant_id"):
                rr, _, nn = spearman(sub[x], sub[y])
                if not np.isnan(rr):
                    per.append(rr)
            # (3) Kisi ici merkezlenmis (her kisinin kendi ortalamasindan sapma) havuz
            dc = d[["participant_id", x, y]].dropna()
            dc[x] = dc[x] - dc.groupby("participant_id")[x].transform("mean")
            dc[y] = dc[y] - dc.groupby("participant_id")[y].transform("mean")
            rc, pc, nc = spearman(dc[x], dc[y])
            rows.append({
                "yuk_olcusu": x, "oz_bildirim": y, "n": n,
                "havuz_spearman_r": round(r, 3), "havuz_p": p,
                "kisi_ici_merkezli_r": round(rc, 3), "kisi_ici_merkezli_p": pc,
                "kisi_bazli_r_ortalama": round(float(np.mean(per)), 3) if per else np.nan,
                "kisi_bazli_negatif_sayisi": int(sum(v < 0 for v in per)),
                "kisi_sayisi": len(per),
            })
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    prof = profile_table()
    frames, params = [], []
    for pdir in sorted(p for p in BASE.glob("p[0-9][0-9]") if p.is_dir()):
        g, prm = build_participant(pdir, prof)
        frames.append(g)
        params.append(prm)
        print(f"{pdir.name}: {prm['gecerli_gun']}/{prm['toplam_gun']} gecerli gun, "
              f"maks {prm['maks_nabiz']} ({prm['maks_nabiz_kaynak']}), "
              f"dinlenik {prm['dinlenik_nabiz']} ({prm['dinlenik_nabiz_kaynak']}), "
              f"gozlenen p99.9 {prm['gozlenen_nabiz_p99_9']}", flush=True)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(OUT / "gunluk_yuk.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(params).to_csv(OUT / "katilimci_parametreleri.csv", index=False, encoding="utf-8-sig")
    corr = correlations(df)
    corr.to_csv(OUT / "korelasyon_sonuclari.csv", index=False, encoding="utf-8-sig")
    print(f"\n{len(df)} katilimci-gun yazildi -> {OUT / 'gunluk_yuk.csv'}")


if __name__ == "__main__":
    main()
