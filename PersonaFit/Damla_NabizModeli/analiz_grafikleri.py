"""yuk_analizi.py ciktisindan iki grafik uretir (analiz/ klasorune PNG).

1) grafik_1_ornek_katilimci.png : Bir katilimcinin gunluk TRIMP, ATL (yorgunluk) ve
   CTL (kondisyon) egrisi; altta ayni gunlerdeki oz bildirimli fatigue ve soreness.
   Ornek katilimci, kisi bazli korelasyonu MEDYANA en yakin olan secilir (en iyisi degil).
2) grafik_2_kisi_bazli_korelasyon.png : Her katilimcida onceki gun ATL ile sabah
   bildirilen fatigue / soreness arasindaki Spearman r.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parent
OUT = BASE / "analiz"
BLUE, ORANGE, BAR = "#257de0", "#f47230", "#c9d6e3"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlecolor": TEXT,
})


def per_person_r(df, x, y):
    d = df[df["gecerli_7g_onceki"] >= 0.7]
    out = {}
    for pid, sub in d.groupby("participant_id"):
        m = sub[x].notna() & sub[y].notna()
        if m.sum() >= 10 and sub.loc[m, y].nunique() > 1:
            out[pid] = stats.spearmanr(sub.loc[m, x], sub.loc[m, y])[0]
    return pd.Series(out)


def chart_example(df, pid):
    d = df[df["participant_id"] == pid].copy()
    d["tarih"] = pd.to_datetime(d["tarih"])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True,
                                   gridspec_kw={"height_ratios": [2.2, 1]})
    ax1.bar(d["tarih"], d["trimp"], width=0.8, color=BAR, label="Günlük TRIMP (yük)")
    ax1.plot(d["tarih"], d["ATL"], color=ORANGE, lw=2, label="ATL – yorgunluk (7 gün)")
    ax1.plot(d["tarih"], d["CTL"], color=BLUE, lw=2, label="CTL – kondisyon (42 gün)")
    ax1.set_ylabel("TRIMP")
    ax1.set_title(f"{pid}: nabızdan hesaplanan yük, yorgunluk ve kondisyon", loc="left")
    ax1.legend(loc="upper left", frameon=False, ncol=3)

    w = d.dropna(subset=["wellness_fatigue"])
    ax2.plot(w["tarih"], w["wellness_fatigue"], color=ORANGE, lw=1.5, marker="o", ms=3,
             label="Fatigue (yüksek = dinç)")
    s = d.dropna(subset=["wellness_soreness"])
    ax2.plot(s["tarih"], s["wellness_soreness"], color=BLUE, lw=1.5, marker="o", ms=3,
             label="Soreness (yüksek = ağrısız)")
    ax2.set_ylabel("Öz bildirim (1–5)")
    ax2.set_ylim(0.5, 5.5)
    ax2.set_title("Sabah wellness anketi", loc="left", fontsize=10)
    ax2.legend(loc="lower left", frameon=False, ncol=2)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m.%Y"))
    fig.tight_layout()
    path = OUT / "grafik_1_ornek_katilimci.png"
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def chart_correlations(r_fat, r_sore):
    pids = sorted(set(r_fat.index) | set(r_sore.index))
    y = np.arange(len(pids))
    fig, ax = plt.subplots(figsize=(8, 6.4))
    ax.axvline(0, color=TEXT2, lw=1)
    ax.scatter(r_fat.reindex(pids), y + 0.15, s=55, color=ORANGE, edgecolor="white", lw=1.5,
               zorder=3, label="Fatigue (yorgunluk puanı)")
    ax.scatter(r_sore.reindex(pids), y - 0.15, s=55, color=BLUE, edgecolor="white", lw=1.5,
               zorder=3, label="Soreness (kas ağrısı puanı)")
    ax.set_yticks(y, pids)
    ax.invert_yaxis()
    ax.set_xlabel("Spearman r  (önceki gün ATL ↔ sabah öz bildirim)")
    ax.set_title("Her katılımcıda: yük arttıkça bildirilen dinçlik azalıyor mu?", loc="left", pad=30)
    n_f, n_s = int((r_fat < 0).sum()), int((r_sore < 0).sum())
    ax.text(0.0, -0.13,
            f"Negatif r = beklenen yön (yük ↑ → puan ↓). Fatigue: {n_f}/{len(r_fat)} kişi, "
            f"soreness: {n_s}/{len(r_sore)} kişi negatif.",
            transform=ax.transAxes, color=TEXT2, fontsize=9)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, borderaxespad=0.2)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    path = OUT / "grafik_2_kisi_bazli_korelasyon.png"
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def main():
    df = pd.read_csv(OUT / "gunluk_yuk.csv")
    r_fat = per_person_r(df, "ATL_onceki", "wellness_fatigue")
    r_sore = per_person_r(df, "ATL_onceki", "wellness_soreness")
    # Ornek: fatigue korelasyonu medyana en yakin katilimci (secici davranmamak icin)
    example = (r_fat - r_fat.median()).abs().idxmin()
    print("Kisi bazli r (fatigue):", r_fat.round(2).to_dict())
    print("Kisi bazli r (soreness):", r_sore.round(2).to_dict())
    print("Ornek katilimci:", example)
    print(chart_example(df, example))
    print(chart_correlations(r_fat, r_sore))


if __name__ == "__main__":
    main()
