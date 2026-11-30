"""PMData: 16 katılımcı için dosya envanteri ve isteğe bağlı temel veri kalitesi.
Ham verileri değiştirmez. Kapalı test için hedef dağılımı, korelasyon veya
model performansı üretmez. Ayrıntılı geliştirme audit raporlarından ayrıdır.
"""
from pathlib import Path
import argparse
import csv
import math
from datetime import datetime
from collections import Counter
import pandas as pd

PARTICIPANTS = [f'p{i:02d}' for i in range(1, 17)]
TEST_USERS = {'p05', 'p12'}
BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
FITBIT = ['calories.json', 'distance.json', 'exercise.json', 'heart_rate.json',
          'lightly_active_minutes.json', 'moderately_active_minutes.json',
          'resting_heart_rate.json', 'sedentary_minutes.json', 'sleep.json',
          'sleep_score.csv', 'steps.json', 'time_in_heart_rate_zones.json',
          'very_active_minutes.json']
EXPECTED = {f'fitbit/{name}' for name in FITBIT} | {
    'pmsys/wellness.csv', 'pmsys/srpe.csv', 'pmsys/injury.csv',
    'googledocs/reporting.csv'}

# Alan: (alt sınır, üst sınır, biçim). None: sınır yok.
# Bunlar temel denetim kriterleridir; temizleme veya model seçimi değildir.
RULES = {
    'pmsys/wellness.csv': {'effective_time_frame': 'iso', 'fatigue': (1, 5),
        'mood': (1, 5), 'stress': (1, 5), 'soreness': (1, 5),
        'sleep_quality': (1, 5), 'readiness': (0, 10), 'sleep_duration_h': (0, 24)},
    'pmsys/srpe.csv': {'end_date_time': 'iso', 'perceived_exertion': (0, 10),
        'duration_min': (0.000001, None)},
    'pmsys/injury.csv': {'effective_time_frame': 'iso', 'injuries': 'present'},
    'googledocs/reporting.csv': {'date': '%d/%m/%Y', 'timestamp': '%d/%m/%Y %H:%M:%S',
        'weight': (0.000001, None), 'glasses_of_fluid': (0, None),
        'meals': 'present', 'alcohol_consumed': 'present'},
    'fitbit/sleep_score.csv': {'timestamp': 'iso', 'overall_score': (0, 100),
        'resting_heart_rate': (0.000001, None)},
    'fitbit/sleep.json': {'dateOfSleep': 'iso', 'startTime': 'iso', 'endTime': 'iso',
        'minutesAsleep': (0, 1440), 'efficiency': (0, 100)},
    'fitbit/exercise.json': {'startTime': 'iso', 'duration': (0, None)},
    'fitbit/heart_rate.json': {'dateTime': 'iso', 'value.bpm': (0.000001, None),
        'value.confidence': (0, None)},
    'fitbit/resting_heart_rate.json': {'dateTime': 'iso', 'value.value': (0.000001, None)},
    'fitbit/time_in_heart_rate_zones.json': {'dateTime': 'iso',
        **{f'value.valuesInZones.{z}': (0, 1440) for z in
           ['BELOW_DEFAULT_ZONE_1', 'IN_DEFAULT_ZONE_1', 'IN_DEFAULT_ZONE_2', 'IN_DEFAULT_ZONE_3']}},
}
for name in FITBIT:
    key = f'fitbit/{name}'
    if key not in RULES:
        RULES[key] = {'dateTime': 'iso', 'value': (0, 1440 if 'minutes' in name else None)}


def get_value(row, field):
    for part in field.split('.'):
        if not isinstance(row, dict):
            return None
        row = row.get(part)
    return row


def check(value, rule):
    if value is None or (isinstance(value, str) and value.strip().lower() in {'', 'nan', 'null', 'none', 'na', 'n/a'}):
        return 'missing'
    if rule == 'present':
        return 'valid'
    try:
        if isinstance(rule, tuple):
            number = float(value)
            lo, hi = rule
            if not math.isfinite(number) or (lo is not None and number < lo) or (hi is not None and number > hi):
                return 'invalid'
        elif rule == 'iso':
            datetime.fromisoformat(str(value).strip().replace('Z', '+00:00'))
        else:
            datetime.strptime(str(value).strip(), rule)
    except (ValueError, TypeError, OverflowError):
        return 'invalid'
    return 'valid'


def iter_rows(path):
    if path.suffix.lower() == '.csv':
        with path.open(encoding='utf-8-sig', newline='') as stream:
            yield from csv.DictReader(stream)
    else:
        import ijson
        with path.open('rb') as stream:
            first = stream.read(1)
            while first and first.isspace():
                first = stream.read(1)
            if first != b'[':
                raise ValueError('JSON kökü dizi değil veya dosya boş')
            stream.seek(0)
            yield from ijson.items(stream, 'item')


# Kaynak: Thambawita vd. (2020), PMData: A Sports Logging Dataset,
# Şekil 3 ve Tablo 1. DOI: 10.1145/3339825.3394926
ARTICLE_COUNTS = dict(zip([
    'calories.json', 'distance.json', 'exercise.json', 'heart_rate.json',
    'lightly_active_minutes.json', 'moderately_active_minutes.json',
    'resting_heart_rate.json', 'sedentary_minutes.json', 'sleep.json',
    'sleep_score.csv', 'steps.json', 'time_in_heart_rate_zones.json',
    'very_active_minutes.json'],
    [3377529, 1534705, 2440, 20991392, 2244, 2396, 1803, 2396,
     2064, 1836, 1534705, 2178, 2396]))
ARTICLE_COUNTS = {f'fitbit/{k}': v for k, v in ARTICLE_COUNTS.items()}
ARTICLE_COUNTS.update({'pmsys/wellness.csv': 1747, 'pmsys/srpe.csv': 783,
                       'pmsys/injury.csv': 225, 'googledocs/reporting.csv': 1569})


def write_summaries(quality, fields, output):
    """Denetim sonuçlarından iki tekrarlanabilir özet üretir."""
    q = pd.DataFrame(quality)
    f = pd.DataFrame(fields)
    expected_pairs = {(p, name) for p in PARTICIPANTS for name in EXPECTED}
    if q.duplicated(['participant', 'file']).any() or set(zip(q.participant, q.file)) != expected_pairs:
        raise ValueError('Kayıt kalite raporunda eksik veya tekrarlı dosya anahtarı var.')
    if not f.empty and (f.duplicated(['participant', 'file', 'field']).any() or
                        not (f.valid + f.missing + f.invalid == f.records).all()):
        raise ValueError('Alan kalite raporu tutarsız.')
    comparison = []
    for name, reference in sorted(ARTICLE_COUNTS.items()):
        subset = q[q.file == name]
        readable = subset[subset.status.isin(['OK', 'EMPTY'])]
        count = int(readable.records.sum())
        errors = int((~subset.status.isin(['OK', 'EMPTY', 'YOK'])).sum())
        comparison.append({'dosya': name, 'gercek_kayit': count,
                           'makale_kayit': reference, 'fark': count-reference,
                           'eksik_dosya': int((subset.status == 'YOK').sum()),
                           'okuma_sorunu': errors,
                           'durum': 'EKSIK_DENETIM' if errors else 'ESLESIYOR' if count == reference else 'FARKLI'})
    pd.DataFrame(comparison).to_csv(output / 'makale_karsilastirma.csv', index=False, encoding='utf-8-sig')

    # Her alanı (sıfır sorunlu alanlar dahil) raporla. Dosya yokluğu,
    # alan düzeyinde eksik ölçüm sayısına eklenmez.
    summary = []
    for name, rules in sorted(RULES.items()):
        for field in sorted(rules):
            subset = f[(f.file == name) & (f.field == field)]
            row = {'dosya': name, 'alan': field}
            for group, label in [('development', 'gelistirme'), ('test', 'test')]:
                part = subset[subset.group == group]
                expected = q[(q.file == name) & (q.group == group)]
                readable = expected[expected.status.isin(['OK', 'EMPTY'])]
                complete = set(part.participant) == set(readable.participant) and expected.status.isin(['OK', 'EMPTY', 'YOK']).all()
                row[f'{label}_eksik_dosya'] = int((expected.status == 'YOK').sum())
                for metric, tr in [('records', 'kayit'), ('missing', 'eksik'), ('invalid', 'gecersiz')]:
                    row[f'{label}_{tr}'] = int(part[metric].sum()) if complete and not part.empty else None
            for tr in ['kayit', 'eksik', 'gecersiz']:
                a, b = row[f'gelistirme_{tr}'], row[f'test_{tr}']
                row[f'toplam_{tr}'] = a+b if a is not None and b is not None else None
            summary.append(row)
    pd.DataFrame(summary).to_csv(output / 'gecersiz_eksik_deger_ozeti.csv', index=False, encoding='utf-8-sig')
    print('İki özet rapor kaydedildi.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=None)
    parser.add_argument('--quality', action='store_true', help='Temel alan ve kayıt kontrollerini de yap')
    parser.add_argument('--summaries-only', action='store_true', help='Mevcut kalite CSV raporlarından özetleri üret')
    args = parser.parse_args()
    if args.summaries_only:
        output = ROOT / 'outputs' / 'data_audit' / 'all_participants'
        quality = pd.read_csv(output / 'temel_kayit_kalitesi_16.csv')
        fields = pd.read_csv(output / 'temel_alan_kalitesi_16.csv')
        write_summaries(quality, fields, output)
        return
    data = args.data_root or (BASE if (BASE / 'p01').is_dir() else ROOT / 'data')
    data = data.resolve()
    if not all((data / p).is_dir() for p in PARTICIPANTS):
        missing = [p for p in PARTICIPANTS if not (data / p).is_dir()]
        raise SystemExit(f'Katılımcı klasörleri eksik: {missing}. --data-root ile doğru klasörü belirt: {data}')
    if args.quality:
        try:
            import ijson
        except ImportError:
            raise SystemExit('Önce python -m pip install ijson komutunu çalıştır.')
    output = ROOT / 'outputs' / 'data_audit' / 'all_participants'
    output.mkdir(parents=True, exist_ok=True)
    found = {p: {x.relative_to(data / p).as_posix() for x in (data / p).rglob('*') if x.is_file()} for p in PARTICIPANTS}
    paths = EXPECTED.union(*(found[p] for p in PARTICIPANTS))
    matrix, core = [], []
    for name in sorted(paths):
        row = {'dosya': name, 'temel_dosya': name in EXPECTED}
        for p in PARTICIPANTS:
            path = data / p / name
            row[p] = ('YOK' if name not in found[p] else 'BOS_DOSYA' if path.stat().st_size == 0 else 'VAR')
            if name in EXPECTED:
                core.append({'participant': p, 'group': 'test' if p in TEST_USERS else 'development',
                             'file': name, 'status': row[p], 'size_bytes': path.stat().st_size if path.is_file() else None})
        row['bulunan_katilimci'] = sum(row[p] != 'YOK' for p in PARTICIPANTS)
        matrix.append(row)
    pd.DataFrame(matrix).to_csv(output / 'dosya_karsilastirma_16.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(core).to_csv(output / 'temel_dosya_durumu_16.csv', index=False, encoding='utf-8-sig')
    print('Katılımcı:', len(PARTICIPANTS), '| Temel dosya yolları:', len(core))
    print('Temel dosya durumları:', dict(Counter(r['status'] for r in core)))
    for row in core:
        if row['status'] != 'VAR':
            print(row['participant'], row['file'], row['status'])
    if args.quality:
        quality, fields = [], []
        for row in core:
            p, name = row['participant'], row['file']
            print('Kalite kontrolü:', p, name, flush=True)
            result = {**row, 'records': None, 'error': ''}
            if row['status'] != 'VAR':
                quality.append(result)
                continue
            counts = {field: Counter() for field in RULES[name]}
            n = 0
            try:
                for record in iter_rows(data / p / name):
                    n += 1
                    for field, rule in RULES[name].items():
                        counts[field][check(get_value(record, field), rule)] += 1
                result.update(records=n, status='OK' if n else 'EMPTY')
                for field, counter in counts.items():
                    fields.append({'participant': p, 'group': row['group'], 'file': name, 'field': field,
                                   'records': n, **{k: counter[k] for k in ('valid', 'missing', 'invalid')}})
            except Exception as exc:
                result.update(status='ERROR', error=str(exc))
            quality.append(result)
        pd.DataFrame(quality).to_csv(output / 'temel_kayit_kalitesi_16.csv', index=False, encoding='utf-8-sig')
        pd.DataFrame(fields).to_csv(output / 'temel_alan_kalitesi_16.csv', index=False, encoding='utf-8-sig')
        write_summaries(quality, fields, output)
        print('Kalite durumları:', dict(Counter(r['status'] for r in quality)))
    print('Raporlar:', output)


if __name__ == '__main__':
    main()
