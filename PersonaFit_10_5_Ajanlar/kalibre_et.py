"""PMData eğitim katılımcılarından anonim yüzdelikleri çıkarır."""
import argparse
import json
from pathlib import Path

import pandas as pd

QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)
SIGNALS = ("uyku_dakika", "dinlenik_nabiz", "adim", "yorgunluk")


def calibrate(daily, report):
    split = report["katilimcilar"]
    train = {str(i).upper() for i in split["egitim"]}
    held_out = {str(i).upper() for i in split["dogrulama"] + split["test"]}
    if not train or train & held_out:
        raise ValueError("Eğitim katılımcıları doğrulama ve test kümelerinden ayrılmalı.")
    daily = daily.assign(kisi_id=daily["kisi_id"].astype("string").str.upper())
    rows = daily[daily["kisi_id"].isin(train)]
    if set(rows["kisi_id"]) != train:
        raise ValueError("CSV ile metrikler.json aynı eğitim çalışmasına ait olmalı.")
    if rows.duplicated(["kisi_id", "tarih"]).any():
        raise ValueError("Her kişi ve tarih için tek bir günlük satır gerekli.")
    limits = {"uyku_dakika": (1, 1440), "dinlenik_nabiz": (1, 300),
              "adim": (0, 150_000), "yorgunluk": (1, 5)}
    signals = {}
    for field in SIGNALS:
        column = pd.to_numeric(rows[field], errors="coerce")
        valid = column.between(*limits[field])
        if not valid.any():
            raise ValueError(f"Eğitim kümesinde geçerli {field} kaydı yok.")
        signals[field] = {
            "degerler": column[valid].quantile(QUANTILES).tolist(),
            "gozlem": int(valid.sum()),
            "katilimci": int(rows.loc[valid, "kisi_id"].nunique()),
        }
    return {"yuzdelikler": QUANTILES, "egitim_katilimci_sayisi": len(train),
            "sinyaller": signals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--metrikler", type=Path, required=True)
    parser.add_argument("--cikti", type=Path, default=Path("kalibrasyon.json"))
    args = parser.parse_args()
    result = calibrate(pd.read_csv(args.csv), json.loads(args.metrikler.read_text(encoding="utf-8-sig")))
    args.cikti.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for field, values in result["sinyaller"].items():
        print(f"{field}: {values['gozlem']} kayıt, {values['katilimci']} kişi")


if __name__ == "__main__":
    main()
