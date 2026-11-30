"""PMData local file inventory and privacy-preserving schema/activity overview.

Examples:
  python pmdata_tarayici.py --root "C:\\Users\\Damla Nur\\Desktop\\pmdata"
  python pmdata_tarayici.py --root "C:\\Users\\Damla Nur\\Desktop\\pmdata" --max-json-items 5000
  python pmdata_tarayici.py --root ./example --include-test-data   # only if ethically approved

Default: all p01..p16 FILES are inventoried, but p05/p12 CONTENT is not opened.
Outputs contain filenames, field names, summary counts and aggregate activity names,
not raw health records or actual fatigue values.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
from pathlib import Path
import re

try:
    import ijson
except ImportError:
    ijson = None

TEST_IDS = {"p05", "p12"}
PARTICIPANT = re.compile(r"^p(0[1-9]|1[0-6])$", re.IGNORECASE)
JSON_TYPES = {".json"}
CSV_TYPES = {".csv", ".tsv"}


def safe_str(obj):
    if obj is None:
        return ""
    return str(obj).strip()


def get_field(row: dict, names):
    lower = {str(k).lower(): v for k, v in row.items()}
    for name in names:
        v = lower.get(name.lower())
        if v not in (None, ""):
            return v
    return None


def activity_tokens(value):
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    s = str(value).strip()
    if not s:
        return []
    if s.startswith("["):
        try:
            obj = ast.literal_eval(s)
            if isinstance(obj, (tuple, list)):
                return [str(v).strip() for v in obj if str(v).strip()]
        except (ValueError, SyntaxError):
            pass
    return [s]


def add_activities(counter: Counter, pid: str, rel: str, row: dict):
    source = "pmsys_srpe" if "srpe" in rel.lower() else "fitbit_exercise" if "exercise" in rel.lower() else "other"
    raw = get_field(row, ["activity_names", "activityName", "activity_name"])
    if raw is None:
        return
    for name in activity_tokens(raw):
        counter[(pid, source, name)] += 1


def csv_scan(path: Path, pid: str, rel: str, counter: Counter):
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as file:
        delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
        reader = csv.DictReader(file, delimiter=delimiter)
        fields = reader.fieldnames or []
        count = 0
        for row in reader:
            count += 1
            if "srpe" in rel.lower() or "exercise" in rel.lower():
                add_activities(counter, pid, rel, row)
        return count, fields, False


def json_scan(path: Path, pid: str, rel: str, counter: Counter, max_items: int):
    if ijson is None:
        raise RuntimeError("'ijson' kurulu değil. Terminal: python -m pip install ijson")
    fields = set()
    count = 0
    clipped = False
    # PMData JSON files are top-level arrays. Parse incrementally rather than json.load().
    with path.open("rb") as f:
        for item in ijson.items(f, "item"):
            count += 1
            if isinstance(item, dict):
                fields.update(str(k) for k in item.keys())
                if "exercise" in rel.lower() or "srpe" in rel.lower():
                    add_activities(counter, pid, rel, item)
            if count >= max_items and not ("exercise" in rel.lower() or "srpe" in rel.lower()):
                clipped = True
                break
    return count, sorted(fields), clipped


def write_csv(path: Path, cols, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description="PMData dosyalarını tarar, ham verileri dışarı çıkarmadan küçük özetler üretir.")
    p.add_argument("--root", type=Path, required=True, help="p01..p16 klasörlerinin bulunduğu dizin")
    p.add_argument("--output", type=Path, help="Sonuç dizini (varsayılan: root/PMData_tarama_sonuclari)")
    p.add_argument("--max-json-items", type=int, default=2000, help="Büyük JSONlarda taranacak ilk kayıt sayısı")
    p.add_argument("--include-test-data", action="store_true", help="p05/p12 içerik taramasını AÇAR. Model geliştirme için kullanma.")
    args = p.parse_args()
    root = args.root.expanduser().resolve()
    out = (args.output or root / "PMData_tarama_sonuclari").resolve()
    if not root.is_dir():
        p.error(f"Klasör bulunamadı: {root}")
    out.mkdir(parents=True, exist_ok=True)
    inventory, schemas, errors = [], [], []
    counter = Counter()
    found = []
    for pid_dir in sorted(root.iterdir()):
        if not pid_dir.is_dir() or not PARTICIPANT.fullmatch(pid_dir.name):
            continue
        pid = pid_dir.name.lower()
        found.append(pid)
        for path in sorted(p for p in pid_dir.rglob("*") if p.is_file()):
            rel = path.relative_to(pid_dir).as_posix()
            extension = path.suffix.lower()
            safe = pid not in TEST_IDS or args.include_test_data
            status = "ok"
            records, fields, clipped = "", [], False
            if not safe:
                status = "sealed_test_inventory_only"
            elif extension in CSV_TYPES | JSON_TYPES:
                try:
                    if extension in CSV_TYPES:
                        records, fields, clipped = csv_scan(path, pid, rel, counter)
                    else:
                        records, fields, clipped = json_scan(path, pid, rel, counter, args.max_json_items)
                    if clipped:
                        status = "sampled_json_count_not_total"
                except Exception as exc:
                    status = "error"
                    errors.append({"participant": pid, "file": rel, "error": str(exc)[:250]})
            else:
                status = "file_only_nondata"
            inventory.append({"participant": pid, "path": rel, "extension": extension, "size_bytes": path.stat().st_size,
                              "read_status": status, "records_scanned": records, "field_count": len(fields)})
            if fields:
                schemas.append({"participant": pid, "path": rel, "field_names": " | ".join(fields),
                                "records_scanned": records, "is_partial": "yes" if clipped else "no"})

    write_csv(out / "dosya_envanteri.csv", ["participant", "path", "extension", "size_bytes", "read_status", "records_scanned", "field_count"], inventory)
    write_csv(out / "sutun_semasi.csv", ["participant", "path", "field_names", "records_scanned", "is_partial"], schemas)
    write_csv(out / "aktivite_turleri.csv", ["participant", "source", "activity_name", "count"],
              [{"participant": pid, "source": source, "activity_name": act, "count": num}
               for (pid, source, act), num in sorted(counter.items())])
    write_csv(out / "tarama_hatalari.csv", ["participant", "file", "error"], errors)

    files_by_ext = Counter(r["extension"] or "(no_ext)" for r in inventory)
    sources = Counter({src: sum(v for (pid, s, name), v in counter.items() if s == src)
                       for src in {key[1] for key in counter}})
    summary = [
        "PMData — YEREL DOSYA TARAMASI",
        "==========================",
        f"Bulunan katılımcılar: {', '.join(found) if found else 'YOK'}",
        f"Bulunan dosya: {len(inventory)}",
        "Dosya uzantıları: " + ", ".join(f"{k}={v}" for k,v in sorted(files_by_ext.items())),
        f"JSON kayıt tarama sınırı: {args.max_json_items} (exercise dosyaları tam taranır)",
        f"Mühürlü test: {'içerik tarandı (dikkat)' if args.include_test_data else 'p05 ve p12 sadece dosya adı/boyut, içerik okunmadı'}",
        "Aktivite kaynakları: " + ", ".join(f"{k}={v}" for k,v in sorted(sources.items())),
        f"Tarama hataları: {len(errors)}",
        "",
        "AÇIKLAMA:",
        "- records_scanned: CSV/exercise dosyalarında gerçek satır/kayıt sayısıdır.",
        "- sampled_json_count_not_total: büyük JSONlarda yalnızca ilk N kayıt taranmıştır.",
        "- activity_names listesi ayrıştırılır, bu yüzden tek seansta birden çok etiket olabilir.",
        "- Bu çıktı ham yorgunluk değerleri veya kişisel sağlık kayıtları içermez.",
        "- Bu çıktı model eğitimi değil; dosya envanteri ve şema/aktivite analizidir.",
    ]
    (out / "OZET.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary[:9]));print(f"\nÇıktılar: {out}")


if __name__ == "__main__":
    main()
