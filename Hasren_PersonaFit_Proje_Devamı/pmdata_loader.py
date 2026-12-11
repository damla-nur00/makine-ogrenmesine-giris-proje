import argparse, json, csv
from pathlib import Path
from collections import defaultdict
from datetime import date, timedelta
import math

def number(v):
    try:
        x=float(v)
        return x if math.isfinite(x) else None
    except (TypeError,ValueError): return None

def day(v):
    return date.fromisoformat(str(v)[:10]).isoformat()

def process(p):
    rows=defaultdict(dict)
    for name,col in [('steps','adim'),('calories','kalori'),('heart_rate','nabiz'),('resting_heart_rate','dinlenik_nabiz'),('sleep','uyku_saat')]:
        path=p/'fitbit'/f'{name}.json'
        if not path.exists():
            print('Eksik:',path); continue
        agg=defaultdict(lambda:[0.,0, -math.inf])
        with path.open(encoding='utf-8-sig') as f: records=json.load(f)
        for r in records:
            try:
                if name=='sleep':
                    if not r.get('mainSleep',True): continue
                    d=day(r['dateOfSleep']); v=number(r['minutesAsleep']); v=None if v is None else v/60
                else:
                    d=day(r['dateTime']); v=r['value']
                    if name=='heart_rate': v=v['bpm']
                    elif name=='resting_heart_rate': v=v['value']
                    v=number(v)
                if v is None or v<0: continue
                a=agg[d]; a[0]+=v; a[1]+=1; a[2]=max(a[2],v)
            except (KeyError,TypeError,ValueError): continue
        del records
        for d,(s,n,m) in agg.items():
            rows[d][col]=s if name in ('steps','calories') else m if name=='sleep' else s/n
            rows[d][col+'_kayit']=n
            if name=='heart_rate': rows[d]['nabiz_maks']=m
    path=p/'pmsys'/'wellness.csv'
    if path.exists():
        with path.open(encoding='utf-8-sig',newline='') as f:
            records=sorted(csv.DictReader(f),key=lambda r:r.get('effective_time_frame',''))
        for r in records:
            try: d=day(r['effective_time_frame'])
            except (KeyError,ValueError): continue
            if 'wellness_zaman' in rows[d]: continue
            rows[d]['wellness_zaman']=r['effective_time_frame']
            for k in ['fatigue','mood','readiness','sleep_duration_h','sleep_quality','soreness','stress']:
                rows[d][k]=number(r.get(k))
    else: print('Eksik:',path)
    out=[]
    for d,r in sorted(rows.items()):
        prev=rows.get((date.fromisoformat(d)-timedelta(days=1)).isoformat(),{})
        out.append({'kisi_id':p.name,'tarih':d,**r,**{'onceki_gun_'+k:prev.get(k) for k in ['adim','kalori','nabiz','nabiz_maks','dinlenik_nabiz']}})
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--pmdata',required=True,type=Path); ap.add_argument('--out',type=Path,default=Path('sonuclar/pmdata')); a=ap.parse_args()
    people=sorted(p for p in a.pmdata.glob('p[0-9][0-9]') if p.is_dir())
    if not people: ap.error('p01, p02 ... klasorlerini iceren ana dizini secin.')
    rows=[]
    for p in people:
        r=process(p); rows.extend(r); print(p.name,':',len(r),'gun',flush=True)
    if not rows: ap.error('Hic veri okunamadi.')
    a.out.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    def save(name,data,cols):
        with (a.out/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore'); w.writeheader(); w.writerows(data)
    save('gunluk_veriler.csv',rows,fields)
    features=['uyku_saat','onceki_gun_adim','onceki_gun_kalori','onceki_gun_nabiz','onceki_gun_dinlenik_nabiz']
    # Use self-reported sleep for training only; recorded at same survey as target.
    features[0]='sleep_duration_h'
    train=[r for r in rows if r.get('fatigue') in (1,2,3,4,5) and all(r.get(k) is not None for k in features)]
    save('yorgunluk_verisi.csv',train,['kisi_id','tarih',*features,'fatigue'])
    report={'katilimci':len(people),'gunluk_satir':len(rows),'egitim_satir':len(train),'eksik_alanlar':{k:sum(r.get(k) is None for r in rows) for k in fields}}
    (a.out/'veri_raporu.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2)); print('Cikti:',a.out.resolve())
if __name__=='__main__': main()
