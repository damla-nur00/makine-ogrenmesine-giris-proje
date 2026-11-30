"""PMData geliştirme verisini hazırlar; kapalı test dosyalarını okumaz."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from pmdata_pipeline import build_daily_dataset, TEST_PARTICIPANTS

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / 'outputs'
DEV = {f'p{i:02d}' for i in range(1,17)} - TEST_PARTICIPANTS

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=HERE)
    parser.add_argument('--features-out', type=Path, default=OUTPUT / 'fatigue_daily.csv')
    parser.add_argument('--audit-out', type=Path, default=OUTPUT / 'data_audit.json')
    parser.add_argument('--sleep-delay-minutes', type=int, default=0)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--include-reporting', dest='include_reporting', action='store_true')
    group.add_argument('--no-reporting', dest='include_reporting', action='store_false')
    parser.set_defaults(include_reporting=True)
    args = parser.parse_args()
    missing = sorted(p for p in DEV if not (args.data_root / p / 'pmsys' / 'wellness.csv').is_file())
    if missing:
        raise ValueError(f'Eksik geliştirme katılımcıları: {missing}')
    data, audit = build_daily_dataset(args.data_root, include_reporting=args.include_reporting, participants=DEV, sleep_delay_minutes=args.sleep_delay_minutes)
    if set(data['participant']) != DEV or data.duplicated(['participant','date']).any() or not data['fatigue'].between(1,5).all():
        raise ValueError('Katılımcı, günlük anahtar veya hedef doğrulaması başarısız.')
    audit['include_reporting'] = args.include_reporting
    audit['sealed_test_participants'] = sorted(TEST_PARTICIPANTS)
    for path in (args.features_out, args.audit_out):
        path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.features_out,index=False)
    args.audit_out.write_text(json.dumps(audit, indent=2, ensure_ascii=False)+'\n',encoding='utf-8')
    print(f"Katılımcı: {len(DEV)} | Etiketli gün: {len(data)} | Aday özellik: {audit['feature_count']}")
    print('Fatigue dağılımı:', audit['label_counts'])
    print('Yüksek yorgunluk (<=2):', audit['high_fatigue_days'])
    print('Kapalı test:', sorted(TEST_PARTICIPANTS), '| okunmadı')
    print('Çıktılar:', args.features_out, args.audit_out)

if __name__ == '__main__':
    main()
