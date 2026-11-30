
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs" / "data_audit"

print("Veri klasörü:", DATA)
print("p01 wellness mevcut mu?",
      (DATA / "p01" / "pmsys" / "wellness.csv").exists())

OUTPUT.mkdir(parents=True, exist_ok=True)

# Kapalı test katılımcıları
TEST_USERS = {"p05", "p12"}

COLUMNS = [
    "fatigue",
    "mood",
    "readiness",
    "sleep_duration_h",
    "sleep_quality",
    "soreness",
    "stress",
]

summary = []
profiles = []
distributions = []

for i in range(1, 17):
    participant = f"p{i:02d}"

    if participant in TEST_USERS:
        print(f"{participant}: Kapalı test, atlandı.")
        continue

    path = DATA / participant / "pmsys" / "wellness.csv"

    if not path.exists():
        print(f"{participant}: Dosya bulunamadı!")
        continue

    print(f"İnceleniyor: {participant}")

    df = pd.read_csv(path)

    timestamps = pd.to_datetime(
        df["effective_time_frame"],
        errors="coerce",
        utc=True,
    )

    days = timestamps.dt.normalize()

    fatigue = pd.to_numeric(
        df["fatigue"], errors="coerce"
    )

    valid_fatigue = fatigue.where(fatigue.between(1, 5))

    daily = pd.DataFrame({
        "date": days,
        "fatigue": valid_fatigue,
    }).groupby("date")["fatigue"].median().dropna()

    summary.append({
        "participant": participant,
        "total_reports": len(df),
        "unique_days": days.nunique(),
        "invalid_timestamps": timestamps.isna().sum(),
        "duplicate_rows": df.duplicated().sum(),
        "duplicate_timestamps": (
            timestamps.dropna().duplicated().sum()
        ),
        "multiple_report_days": (
            days.value_counts() > 1
        ).sum(),
        "valid_fatigue_reports": valid_fatigue.count(),
        "valid_fatigue_days": len(daily),
        "fractional_daily_labels": (
            daily % 1 != 0
        ).sum(),

        # PMData:
        # 1 = en yorgun
        # 5 = en dinç
        "high_fatigue_days": (daily <= 2).sum(),
        "moderate_days": (
            (daily > 2) & (daily < 4)
        ).sum(),
        "rested_days": (daily >= 4).sum(),

        "start_date": timestamps.min(),
        "end_date": timestamps.max(),
    })

    for column in COLUMNS:
        if column not in df.columns:
            print(f"  Eksik sütun: {column}")
            continue

        values = pd.to_numeric(
            df[column], errors="coerce"
        )

        profiles.append({
            "participant": participant,
            "column": column,
            "dtype": str(df[column].dtype),
            "total": len(values),
            "missing": df[column].isna().sum(),
            "non_numeric": (
                df[column].notna() & values.isna()
            ).sum(),
            "minimum": values.min(),
            "maximum": values.max(),
            "mean": values.mean(),
            "median": values.median(),
            "std": values.std(),
            "unique_count": values.nunique(),
        })

        for value, count in values.value_counts(
            dropna=False
        ).sort_index().items():
            distributions.append({
                "participant": participant,
                "column": column,
                "level": "raw_report",
                "value": value,
                "count": count,
            })

    for value, count in daily.value_counts().sort_index().items():
        distributions.append({
            "participant": participant,
            "column": "fatigue",
            "level": "daily_median",
            "value": value,
            "count": count,
        })

summary_df = pd.DataFrame(summary)
profiles_df = pd.DataFrame(profiles)
distribution_df = pd.DataFrame(distributions)

summary_df.to_csv(
    OUTPUT / "wellness_summary.csv",
    index=False,
    encoding="utf-8-sig",
)

profiles_df.to_csv(
    OUTPUT / "wellness_profiles.csv",
    index=False,
    encoding="utf-8-sig",
)

distribution_df.to_csv(
    OUTPUT / "wellness_distribution.csv",
    index=False,
    encoding="utf-8-sig",
)

print("\n=== WELLNESS KONTROLÜ ===")
print(summary_df.to_string(index=False))
print("\nİncelenen katılımcı:", len(summary_df))
print("Rapor klasörü:", OUTPUT)
print("Kontrol tamamlandı.")
