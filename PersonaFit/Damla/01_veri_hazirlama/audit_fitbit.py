
from pathlib import Path
from collections import Counter, defaultdict
import math
import re
import pandas as pd
import ijson

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs" / "data_audit"

OUTPUT.mkdir(parents=True, exist_ok=True)

TEST_USERS = {"p05", "p12"}

FILES = [
    "calories.json",
    "distance.json",
    "exercise.json",
    "heart_rate.json",
    "lightly_active_minutes.json",
    "moderately_active_minutes.json",
    "resting_heart_rate.json",
    "sedentary_minutes.json",
    "sleep.json",
    "sleep_score.csv",
    "steps.json",
    "time_in_heart_rate_zones.json",
    "very_active_minutes.json",
]

file_summary = []
field_profiles = []
timestamp_profiles = []

TIMESTAMP_PATTERN = re.compile(
    r"^\d{4}-\d{2}-\d{2}"
)


class FieldStats:

    def __init__(self):
        self.count = 0
        self.null = 0
        self.numeric = 0
        self.non_finite = 0
        self.zero = 0
        self.negative = 0
        self.minimum = math.inf
        self.maximum = -math.inf
        self.mean = 0.0
        self.m2 = 0.0
        self.types = Counter()

    def update(self, value):
        self.count += 1
        self.types[type(value).__name__] += 1

        if value is None:
            self.null += 1
            return

        if isinstance(value, bool):
            return

        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return

        if not math.isfinite(number):
            self.non_finite += 1
            return

        self.numeric += 1
        self.zero += int(number == 0)
        self.negative += int(number < 0)

        self.minimum = min(self.minimum, number)
        self.maximum = max(self.maximum, number)

        delta = number - self.mean
        self.mean += delta / self.numeric
        self.m2 += delta * (number - self.mean)

    def result(self):
        return {
            "observed_values": self.count,
            "null_values": self.null,
            "numeric_values": self.numeric,
            "non_finite": self.non_finite,
            "zero_values": self.zero,
            "negative_values": self.negative,
            "minimum": (
                self.minimum if self.numeric else None
            ),
            "maximum": (
                self.maximum if self.numeric else None
            ),
            "mean": (
                self.mean if self.numeric else None
            ),
            "std": (
                math.sqrt(
                    max(0, self.m2 / (self.numeric - 1))
                )
                if self.numeric > 1 else None
            ),
            "types": str(dict(self.types)),
        }


def new_time_stats():
    return {
        "count": 0,
        "invalid": 0,
        "timezone_present": 0,
        "timezone_missing": 0,
        "earliest": None,
        "latest": None,
        "dates": set(),
        "formats": Counter(),
    }


def inspect_timestamp(value, stats):

    stats["count"] += 1

    if not isinstance(value, str):
        stats["invalid"] += 1
        return

    value = value.strip()

    try:
        timestamp = pd.Timestamp(value)

        if pd.isna(timestamp):
            raise ValueError("Invalid timestamp")

    except (ValueError, TypeError, OverflowError):
        stats["invalid"] += 1
        return

    stats["dates"].add(str(timestamp.date()))

    if timestamp.tzinfo is None:
        stats["timezone_missing"] += 1
        normalized = timestamp
    else:
        stats["timezone_present"] += 1
        normalized = timestamp.tz_convert(
            "UTC"
        ).tz_localize(None)

    # ISO biçimindeki zamanların yapısı
    shape = re.sub(r"\d", "D", value)
    stats["formats"][shape] += 1

    text = normalized.isoformat()

    if (
        stats["earliest"] is None
        or text < stats["earliest"]
    ):
        stats["earliest"] = text

    if (
        stats["latest"] is None
        or text > stats["latest"]
    ):
        stats["latest"] = text


def walk_record(record, prefix=""):

    if isinstance(record, dict):
        for key, value in record.items():
            name = (
                f"{prefix}.{key}" if prefix else key
            )
            yield from walk_record(value, name)

    elif isinstance(record, list):
        for item in record:
            yield from walk_record(
                item, prefix + "[]"
            )

    else:
        yield prefix, record


def inspect_file(path, participant):

    fields = defaultdict(FieldStats)
    field_presence = Counter()
    times = defaultdict(new_time_stats)

    records = 0
    errors = ""
    invalid_records = 0

    def consume(record):

        nonlocal records, invalid_records

        records += 1

        if not isinstance(record, dict):
            invalid_records += 1
            return

        seen_fields = set()

        for field, value in walk_record(record):

            seen_fields.add(field)
            fields[field].update(value)

            key = field.lower().split(".")[-1]

            is_timestamp = key in {
                "datetime",
                "date",
                "dateofsleep",
                "starttime",
                "endtime",
                "originalstarttime",
                "timestamp",
                "lastmodified",
                "lastmodifiedtime",
            }

            looks_like_date = (
                isinstance(value, str)
                and TIMESTAMP_PATTERN.match(value)
            )

            if is_timestamp or looks_like_date:
                inspect_timestamp(
                    value, times[field]
                )

        field_presence.update(seen_fields)

    try:
        if path.suffix.lower() == ".json":

            with path.open("rb") as f:

                # JSON kökünün dizi olduğunu doğrula.
                first = b""

                while True:
                    char = f.read(1)

                    if not char:
                        break

                    if not char.isspace():
                        first = char
                        break

                if first != b"[":
                    raise ValueError(
                        "Beklenen JSON dizi yapısı yok."
                    )

                f.seek(0)

                for record in ijson.items(f, "item"):

                    consume(record)

                    if records % 500000 == 0:
                        print(
                            f"    {records:,} kayıt"
                        )

        elif path.suffix.lower() == ".csv":

            for chunk in pd.read_csv(
                path, chunksize=10000
            ):
                for record in chunk.to_dict(
                    orient="records"
                ):

                    record = {
                        k: None if pd.isna(v) else v
                        for k, v in record.items()
                    }

                    consume(record)

    except Exception as exc:
        errors = str(exc)

    file_summary.append({
        "participant": participant,
        "file": path.name,
        "exists": True,
        "size_mb": round(
            path.stat().st_size / 1024**2, 3
        ),
        "records": records,
        "invalid_records": invalid_records,
        "distinct_fields": len(fields),
        "status": "ERROR" if errors else "OK",
        "error": errors,
    })

    for field, stats in sorted(fields.items()):

        present = field_presence[field]

        field_profiles.append({
            "participant": participant,
            "file": path.name,
            "field": field,
            "total_records": records,
            "records_with_field": present,
            "records_without_field": (
                records - present
            ),
            "field_missing_fraction": (
                (records - present) / records
                if records else None
            ),
            **stats.result(),
        })

    for field, stats in sorted(times.items()):

        timestamp_profiles.append({
            "participant": participant,
            "file": path.name,
            "field": field,
            "timestamp_count": stats["count"],
            "invalid_timestamps": stats["invalid"],
            "timezone_present": stats[
                "timezone_present"
            ],
            "timezone_missing": stats[
                "timezone_missing"
            ],
            "unique_dates": len(stats["dates"]),
            "earliest": stats["earliest"],
            "latest": stats["latest"],
            "formats": str(dict(stats["formats"])),
        })


print("PMData Fitbit denetimi")
print("Veri klasörü:", DATA)

if not (DATA / "p01" / "fitbit").exists():
    raise FileNotFoundError(
        "p01/fitbit klasörü bulunamadı."
    )

for i in range(1, 17):

    participant = f"p{i:02d}"

    if participant in TEST_USERS:
        print(
            f"{participant}: Kapalı test, atlandı."
        )
        continue

    print(f"\nKatılımcı: {participant}")

    folder = DATA / participant / "fitbit"

    for filename in FILES:

        path = folder / filename

        if not path.exists():

            print(f"  EKSİK: {filename}")

            file_summary.append({
                "participant": participant,
                "file": filename,
                "exists": False,
                "status": "MISSING",
            })

            continue

        print(f"  İnceleniyor: {filename}")

        inspect_file(path, participant)


summary_df = pd.DataFrame(file_summary)

summary_df.to_csv(
    OUTPUT / "fitbit_file_summary.csv",
    index=False,
    encoding="utf-8-sig",
)

pd.DataFrame(field_profiles).to_csv(
    OUTPUT / "fitbit_field_profiles.csv",
    index=False,
    encoding="utf-8-sig",
)

pd.DataFrame(timestamp_profiles).to_csv(
    OUTPUT / "fitbit_timestamp_profiles.csv",
    index=False,
    encoding="utf-8-sig",
)

print("\n=== FITBIT DENETİMİ TAMAMLANDI ===")

print(
    "Katılımcı sayısı:",
    summary_df["participant"].nunique()
)

print(
    "Dosya durumları:",
    summary_df["status"].value_counts().to_dict()
)

print("Rapor klasörü:", OUTPUT)
