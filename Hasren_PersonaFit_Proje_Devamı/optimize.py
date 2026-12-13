"""Validation-only parameter search using existing training scripts."""
import argparse, subprocess, sys, json
from pathlib import Path
import pandas as pd
BASE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--episodes',type=int,default=500)
    p.add_argument('--agent',choices=['q','dqn','both'],default='both')
    p.add_argument('--seeds',type=int,nargs='+',default=[43,44])
    a=p.parse_args()
    if a.episodes<1 or any(not 0<=s<100000 for s in a.seeds): p.error('Invalid episodes or seeds')
    out=BASE/'sonuclar'/f'optimizasyon_ep{a.episodes}'; out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for agent in ['q','dqn']:
        if a.agent not in [agent,'both']: continue
        rates=[.05,.1,.2] if agent=='q' else [.0003,.001,.003]
        script='q_learning.py' if agent=='q' else 'dqn.py'
        flag='alpha' if agent=='q' else 'lr'; label='a' if agent=='q' else 'lr'
        for rate,gamma in [(r,.95) for r in rates]+[(rates[1],.9),(rates[1],.99)]:
            for seed in a.seeds:
                folder=BASE/'sonuclar'/f'{agent}_seed{seed}_ep{a.episodes}_{label}{rate}_g{gamma}'
                print(f'\n{agent}: {flag}={rate}, gamma={gamma}, seed={seed}',flush=True)
                subprocess.run([sys.executable,str(BASE/script),'--episodes',str(a.episodes),'--seed',str(seed),'--'+flag,str(rate),'--gamma',str(gamma)],cwd=BASE,check=True)
                df=pd.read_csv(folder/'dogrulama.csv'); df=df[df.ajan==('q_learning' if agent=='q' else 'dqn')].copy()
                if df.empty: raise ValueError('No trained agent results')
                df['algoritma']=agent; df['oran']=rate; df['gamma']=gamma; df['egitim_seed']=seed; df['model_klasoru']=str(folder.relative_to(BASE))
                rows.append(df)
                pd.concat(rows,ignore_index=True).to_csv(out/f'{a.agent}_deneyler.csv',index=False,encoding='utf-8-sig')
    data=pd.concat(rows,ignore_index=True)
    metrics=['toplam_odul','kondisyon_kazanimi','onerilen_riskli_orani','riskli_oneri_orani']
    keys=['algoritma','oran','gamma']
    by_seed=data.groupby(keys+['egitim_seed'])[metrics].mean().reset_index()
    summary=by_seed.groupby(keys)[metrics].mean().reset_index()
    summary['odul_seed_std']=by_seed.groupby(keys)['toplam_odul'].std().to_numpy()
    summary=summary.sort_values(['algoritma','toplam_odul','onerilen_riskli_orani'],ascending=[True,False,True])
    summary.to_csv(out/f'{a.agent}_siralamalar.csv',index=False,encoding='utf-8-sig')
    data.groupby(keys+['profil'])[metrics].mean().to_csv(out/f'{a.agent}_profil.csv',encoding='utf-8-sig')
    best=summary.groupby('algoritma',sort=False).head(1)
    (out/f'{a.agent}_en_iyi.json').write_text(best.to_json(orient='records',indent=2),encoding='utf-8')
    print(summary.to_string(index=False)); print('EN IYI AYARLAR (dogrulama):\n',best.to_string(index=False)); print(out)
if __name__=='__main__': main()
