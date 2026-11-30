"""PMData: PMSys ve Google Docs keşifsel veri analizi.
Ham veriyi değiştirmez; p05 ve p12 kapalı testtir.
PMSys zamanları UTC, Google Forms tarihleri kaynakta yazıldığı biçimdedir.
RPE 0–10 ve 300 dakika sınırı denetim varsayımlarıdır.
"""
import ast
from pathlib import Path
import pandas as pd
import numpy as np
import json

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs" / "data_audit"

OUTPUT.mkdir(parents=True, exist_ok=True)

# Kapalı test katılımcıları
TEST_USERS = {"p05", "p12"}

FILES = [
    "pmsys/srpe.csv",
    "pmsys/injury.csv",
    "googledocs/reporting.csv",
]

file_summary = []
column_profiles = []
value_distributions = []
timestamp_profiles = []
srpe_summary = []
reporting_delays = []
anomalies = []
injury_summary = []


def add_anomaly(participant, file, column,
                issue, count):

    if count > 0:
        anomalies.append({
            "participant": participant,
            "file": file,
            "column": column,
            "issue": issue,
            "count": int(count),
        })


def parse_time(values):

    return pd.to_datetime(
        values,
        errors="coerce",
        utc=True,
        format="ISO8601",
    )


def inspect_columns(df, participant, filename):

    for column in df.columns:

        raw = df[column]

        numeric = pd.to_numeric(
            raw, errors="coerce"
        )

        non_null = int(raw.notna().sum())

        numeric_ratio = (
            numeric.notna().sum() / non_null
            if non_null else 0
        )

        is_numeric = (
            pd.api.types.is_numeric_dtype(raw)
            or numeric_ratio >= 0.8
        )

        finite = numeric.where(
            np.isfinite(numeric)
        )

        profile = {
            "participant": participant,
            "file": filename,
            "column": column,
            "dtype": str(raw.dtype),
            "records": len(raw),
            "missing": int(raw.isna().sum()),
            "missing_fraction": (
                raw.isna().mean()
                if len(raw) else None
            ),
            "unique_values": raw.nunique(),
            "numeric_ratio": numeric_ratio,
        }

        if is_numeric:

            profile.update({
                "minimum": finite.min(),
                "maximum": finite.max(),
                "mean": finite.mean(),
                "median": finite.median() if finite.notna().any() else np.nan,
                "std": finite.std(),
                "zero_values": int(
                    (finite == 0).sum()
                ),
                "negative_values": int(
                    (finite < 0).sum()
                ),
                "non_numeric": int(
                    (
                        raw.notna()
                        & numeric.isna()
                    ).sum()
                ),
            })

        column_profiles.append(profile)

        name = column.lower()

        is_timestamp = name.strip() in {
            "date", "timestamp", "end_date_time", "effective_time_frame"
        }

        if is_timestamp:

            if filename == "googledocs/reporting.csv":

                date_format = (
                    "%d/%m/%Y %H:%M:%S"
                    if column.lower().strip() == "timestamp"
                    else "%d/%m/%Y"
                )

                timestamps = pd.to_datetime(
                    raw.astype("string").str.strip(),
                    format=date_format,
                    errors="coerce",
                )

            else:
                timestamps = parse_time(raw)

            invalid = (
                raw.notna()
                & timestamps.isna()
            )

            timestamp_profiles.append({
                "participant": participant,
                "file": filename,
                "column": column,
                "records": len(raw),
                "valid_timestamps": int(
                    timestamps.notna().sum()
                ),
                "invalid_timestamps": int(
                    invalid.sum()
                ),
                "earliest": timestamps.min(),
                "latest": timestamps.max(),
                "unique_dates": (
                    timestamps.dt.normalize()
                    .nunique()
                ),
                "duplicate_timestamps": int(
                    timestamps.dropna()
                    .duplicated().sum()
                ),
            })

            add_anomaly(
                participant, filename, column,
                "invalid_timestamp",
                invalid.sum()
            )

        # Düşük çeşitliliğe sahip değişkenlerin
        # değer dağılımlarını kaydet.
        # Tarih ve serbest metinleri dahil etme.
        if (
            raw.nunique() <= 50
            and name in {"activity_names", "perceived_exertion", "duration_min", "injuries", "meals", "weight", "glasses_of_fluid", "alcohol_consumed"}
            and not is_timestamp
            and not any(
                key in name for key in [
                    "comment", "note",
                    "description", "email",
                    "name", "message",
                    "commentary"
                ]
            )
        ):

            counts = raw.value_counts(
                dropna=False
            )

            for value, count in counts.items():

                value_distributions.append({
                    "participant": participant,
                    "file": filename,
                    "column": column,
                    "value": value,
                    "count": int(count),
                })


def inspect_srpe(df, participant, filename):

    required = {
        "perceived_exertion",
        "duration_min",
        "end_date_time",
    }

    if not required.issubset(df.columns):

        add_anomaly(
            participant,
            filename,
            "",
            "missing_required_columns: "
            + str(sorted(
                required - set(df.columns)
            )),
            1,
        )

        return

    rpe = pd.to_numeric(
        df["perceived_exertion"],
        errors="coerce",
    )

    duration = pd.to_numeric(
        df["duration_min"],
        errors="coerce",
    )

    timestamps = parse_time(
        df["end_date_time"]
    )

    # 0-10 RPE aralığı bir denetim varsayımıdır.
    # Ham veriler değiştirilmez.
    valid_rpe = rpe.between(0, 10)

    valid_duration = (
        duration.notna()
        & np.isfinite(duration)
        & (duration > 0)
    )

    valid = (
        valid_rpe
        & valid_duration
        & timestamps.notna()
    )

    load = (
        rpe * duration
    ).where(valid)

    daily_load = (
        pd.DataFrame({
            "date": (
                timestamps.dt.normalize()
            ),
            "load": load,
        })
        .dropna()
        .groupby("date")["load"]
        .sum()
    )

    srpe_summary.append({
        "participant": participant,
        "sessions": len(df),
        "valid_sessions": int(valid.sum()),
        "training_days": len(daily_load),
        "rpe_min": rpe.min(),
        "rpe_max": rpe.max(),
        "rpe_mean": rpe.mean(),
        "zero_rpe": int((rpe == 0).sum()),
        "duration_minimum": duration.min(),
        "duration_maximum": duration.max(),
        "duration_mean": duration.mean(),
        "total_duration_min": (
            duration.where(valid).sum(min_count=1)
        ),
        "total_training_load": load.sum(min_count=1),
        "invalid_sessions": int((~valid).sum()),
        "mean_session_load": load.mean(),
        "max_session_load": load.max(),
        "mean_daily_load": daily_load.mean(),
        "max_daily_load": daily_load.max(),
    })

    add_anomaly(
        participant, filename,
        "perceived_exertion",
        "rpe_outside_0_10",
        (
            rpe.notna()
            & ~valid_rpe
        ).sum(),
    )

    add_anomaly(
        participant, filename,
        "perceived_exertion",
        "missing_or_non_numeric_rpe",
        rpe.isna().sum(),
    )

    add_anomaly(
        participant, filename,
        "duration_min",
        "invalid_duration",
        (~valid_duration).sum(),
    )

    add_anomaly(
        participant, filename,
        "duration_min",
        "duration_over_300_minutes_review",
        (duration > 300).sum(),
    )


def inspect_injury(df, participant, filename):
    """Boş sözlük: sakatlık yok bildirimi; eksik/hatalı kayıt: bilinmiyor."""
    counts = {"no_injury": 0, "reported_injury": 0,
              "unknown_or_invalid": 0, "minor_regions": 0,
              "major_regions": 0}
    for value in df["injuries"]:
        try:
            parsed = ast.literal_eval(str(value))
            if not isinstance(parsed, dict) or not all(
                v in ("minor", "major") for v in parsed.values()
            ):
                raise ValueError("Beklenmeyen sakatlık yapısı")
        except (ValueError, SyntaxError, TypeError):
            counts["unknown_or_invalid"] += 1
            continue
        counts["reported_injury" if parsed else "no_injury"] += 1
        counts["minor_regions"] += sum(v == "minor" for v in parsed.values())
        counts["major_regions"] += sum(v == "major" for v in parsed.values())
    injury_summary.append({"participant": participant, "records": len(df), **counts})
    add_anomaly(participant, filename, "injuries", "unknown_or_invalid_injury",
                counts["unknown_or_invalid"])


def inspect_reporting(df, participant, filename):

    # Sütun isimlerinin farklı yazımlarını
    # karşılaştırabilmek için normalize et.
    normalized = {
        "".join(
            c for c in col.lower()
            if c.isalnum()
        ): col
        for col in df.columns
    }

    date_column = None
    timestamp_column = None

    for candidate in [
        "date",
        "reportdate",
        "datereported",
        "reportingdate",
        "day",
    ]:

        if candidate in normalized:
            date_column = normalized[candidate]
            break

    for candidate in [
        "timestamp",
        "submissiontime",
        "submissiontimestamp",
        "reporttimestamp",
        "createdat",
    ]:

        if candidate in normalized:
            timestamp_column = (
                normalized[candidate]
            )
            break

    result = {
        "participant": participant,
        "records": len(df),
        "date_column": date_column,
        "timestamp_column": timestamp_column,
        "status": "OK",
    }

    if date_column and timestamp_column:

        reported_date = pd.to_datetime(
            df[date_column].astype("string").str.strip(),
            format="%d/%m/%Y",
            errors="coerce",
        )

        submission_time = pd.to_datetime(
            df[timestamp_column].astype("string").str.strip(),
            format="%d/%m/%Y %H:%M:%S",
            errors="coerce",
        )

        result.update({
            "invalid_report_dates": int(
                reported_date.isna().sum()
            ),
            "invalid_submission_times": int(
                submission_time.isna().sum()
            ),
            "report_date_start": reported_date.min(),
            "report_date_end": reported_date.max(),
            "submission_start": submission_time.min(),
            "submission_end": submission_time.max(),
        })

        # Kaynakta yazılı takvim günlerine göre fark.
        # Yerel saat dilimi ayrıca doğrulanmalı.
        delay = (
            submission_time.dt.normalize()
            - reported_date.dt.normalize()
        ).dt.days

        result.update({
            "valid_pairs": int(
                delay.notna().sum()
            ),
            "invalid_pairs": int(
                delay.isna().sum()
            ),
            "same_day_reports": int(
                (delay == 0).sum()
            ),
            "next_day_reports": int(
                (delay == 1).sum()
            ),
            "late_reports": int(
                (delay > 0).sum()
            ),
            "over_one_day_late": int(
                (delay > 1).sum()
            ),
            "before_reported_date": int(
                (delay < 0).sum()
            ),
            "mean_delay_days": delay.mean(),
            "median_delay_days": delay.median() if delay.notna().any() else np.nan,
            "maximum_delay_days": delay.max(),
            "minimum_delay_days": delay.min(),
            "duplicate_report_dates": int(
                reported_date
                .dt.normalize()
                .dropna()
                .duplicated()
                .sum()
            ),
        })

        add_anomaly(
            participant, filename,
            timestamp_column,
            "submitted_after_reported_day",
            (delay > 0).sum(),
        )

        add_anomaly(
            participant, filename,
            timestamp_column,
            "submitted_before_reported_day",
            (delay < 0).sum(),
        )

    else:

        result["status"] = (
            "DATE_COLUMNS_NOT_IDENTIFIED"
        )

    reporting_delays.append(result)


print("PMData PMSys ve Google Docs denetimi")
print("Veri klasörü:", DATA)

if not (DATA / "p01" / "pmsys").exists():

    raise FileNotFoundError(
        "p01/pmsys klasörü bulunamadı."
    )


for i in range(1, 17):

    participant = f"p{i:02d}"

    if participant in TEST_USERS:

        print(
            f"{participant}: Kapalı test, atlandı."
        )

        continue

    print(f"\nKatılımcı: {participant}")

    for filename in FILES:

        path = DATA / participant / filename

        print(f"  İnceleniyor: {filename}")

        if not path.exists():

            file_summary.append({
                "participant": participant,
                "file": filename,
                "status": "MISSING",
            })

            print("    Dosya bulunamadı.")
            continue

        report_lists = (column_profiles, value_distributions, timestamp_profiles,
                        srpe_summary, reporting_delays, anomalies, injury_summary)
        checkpoints = [len(rows) for rows in report_lists]
        try:

            df = pd.read_csv(
                path,
                encoding="utf-8-sig",
            )


            required = {
                "pmsys/srpe.csv": {"end_date_time", "activity_names", "perceived_exertion", "duration_min"},
                "pmsys/injury.csv": {"effective_time_frame", "injuries"},
                "googledocs/reporting.csv": {"date", "timestamp", "meals", "weight", "glasses_of_fluid", "alcohol_consumed"},
            }[filename]
            missing_columns = required - set(df.columns)
            if missing_columns:
                raise ValueError(f"Eksik sütunlar: {sorted(missing_columns)}")
            inspect_columns(df, participant, filename)

            add_anomaly(
                participant, filename, "",
                "duplicate_rows",
                df.duplicated().sum(),
            )

            if filename.endswith("srpe.csv"):

                inspect_srpe(
                    df, participant, filename
                )

            elif filename.endswith("injury.csv"):
                inspect_injury(df, participant, filename)

            elif filename.endswith(
                "reporting.csv"
            ):

                inspect_reporting(
                    df, participant, filename
                )

            file_summary.append({
                "participant": participant,
                "file": filename,
                "status": (
                    "EMPTY" if df.empty else "OK"
                ),
                "records": len(df),
                "columns": len(df.columns),
                "duplicate_rows": int(
                    df.duplicated().sum()
                ),
                "column_names": json.dumps(
                    list(df.columns),
                    ensure_ascii=False,
                ),
            })


        except Exception as exc:
            for rows, checkpoint in zip(report_lists, checkpoints):
                del rows[checkpoint:]

            file_summary.append({
                "participant": participant,
                "file": filename,
                "status": "ERROR",
                "error": str(exc),
            })

            print(f"    HATA: {exc}")


reports = {
    "pmsys_googledocs_file_summary.csv":
        file_summary,

    "pmsys_googledocs_column_profiles.csv":
        column_profiles,

    "pmsys_googledocs_distributions.csv":
        value_distributions,

    "pmsys_googledocs_timestamps.csv":
        timestamp_profiles,

    "srpe_summary.csv":
        srpe_summary,

    "injury_summary.csv":
        injury_summary,

    "googledocs_reporting_delays.csv":
        reporting_delays,

    "pmsys_googledocs_anomalies.csv":
        anomalies,
}

for filename, records in reports.items():

    report = pd.DataFrame(records)

    if filename.endswith("anomalies.csv"):

        report = report.reindex(columns=[
            "participant", "file",
            "column", "issue", "count"
        ])

    report.to_csv(
        OUTPUT / filename,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        f"Kaydedildi: {filename} "
        f"({len(report)} satır)"
    )


print("\n=== DENETİM TAMAMLANDI ===")

summary_df = pd.DataFrame(file_summary)

print(
    "Dosya durumları:",
    summary_df["status"]
    .value_counts()
    .to_dict()
)

print("Rapor klasörü:", OUTPUT)
