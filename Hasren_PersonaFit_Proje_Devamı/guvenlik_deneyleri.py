"""Paired validation ablation; no changes to existing modules."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from q_learning import environment, sim, greedy, BINS
from dqn import network
from baseline import random_policy, rule_based

BASE = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repeats', type=int, default=30)
    p.add_argument('--q', type=Path, default=BASE/'sonuclar/q_seed42_ep3000_a0.1_g0.95/q_table.npz')
    p.add_argument('--dqn', type=Path, default=BASE/'sonuclar/dqn_seed42_ep1000_lr0.001_g0.95/dqn_model.pt')
    a = p.parse_args()
    if not 1 <= a.repeats <= 30: p.error('repeats 1..30 olmali')
    for path in (a.q, a.dqn):
        if not path.is_file(): p.error(f'Model bulunamadi: {path}')
    torch.set_num_threads(1)
    with np.load(a.q, allow_pickle=False) as f: q = f['q']
    ck = torch.load(a.dqn, map_location='cpu', weights_only=True)
    model = network(ck['n'], ck['m']); model.load_state_dict(ck['state_dict']); model.eval()
    lo = np.asarray(ck['low'], dtype=np.float32); hi = np.asarray(ck['high'], dtype=np.float32)
    def dqn_policy(obs, env):
        with torch.no_grad():
            x = ((np.asarray(obs,dtype=np.float32)-lo)/(hi-lo)*2-1).astype(np.float32)
            return int(model(torch.from_numpy(x)).argmax().item())
    env = environment()
    out = BASE/'sonuclar'/f'guvenlik_validation_{a.repeats}'
    rows=[]; traces=[]
    try:
        assert q.shape == tuple(len(b)+1 for b in BINS)+(env.action_space.n,)
        assert np.array_equal(lo,env.observation_space.low) and np.array_equal(hi,env.observation_space.high)
        profiles=sorted(set(env.k['profil_uyeleri'].values()))
        for profile in profiles:
            for seed in range(100000,100000+a.repeats):
                for name in ('random','rule_based','q_learning','dqn'):
                    for filtered in (False,True):
                        env.guvenlik_filtresi = sim.guvenlik_filtresi if filtered else None
                        rng=np.random.default_rng(seed)
                        policy={'random':random_policy(rng),'rule_based':rule_based,'q_learning':lambda obs,e:greedy(q,obs,rng),'dqn':dqn_policy}[name]
                        df=sim.bolum_oynat(env,policy,seed=seed,profil=profile)
                        if len(df)!=60: raise RuntimeError('Beklenmeyen bolum uzunlugu')
                        label='filtreli' if filtered else 'filtresiz'
                        rows.append(dict(ajan=name,profil=profile,seed=seed,filtre=label,**sim.bolum_ozeti(df)))
                        if seed==100000: traces.append(df.assign(ajan=name,filtre=label))
            print('Profil tamamlandi:',profile,flush=True)
        out.mkdir(parents=True,exist_ok=True)
        results=pd.DataFrame(rows)
        results.to_csv(out/'deneyler.csv',index=False,encoding='utf-8-sig')
        pd.concat(traces,ignore_index=True).to_csv(out/'ornek_60_gun.csv',index=False,encoding='utf-8-sig')
        keys=['ajan','profil','filtre']; grouped=results.drop(columns='seed').groupby(keys)
        summary=grouped.mean(numeric_only=True)
        summary.to_csv(out/'ortalama.csv',encoding='utf-8-sig')
        grouped.std(numeric_only=True).to_csv(out/'std.csv',encoding='utf-8-sig')
        paired=results.set_index(['ajan','profil','seed','filtre']).unstack('filtre')
        delta=paired.xs('filtreli',axis=1,level=1)-paired.xs('filtresiz',axis=1,level=1)
        delta.to_csv(out/'eslestirilmis_farklar.csv',encoding='utf-8-sig')
        delta.groupby(level=['ajan','profil']).mean().to_csv(out/'ortalama_farklar.csv',encoding='utf-8-sig')
        (out/'ayarlar.json').write_text(json.dumps(dict(q=str(a.q),dqn=str(a.dqn),repeats=a.repeats,seed_start=100000,odul=env.odul_k,riskli_ceza=env.riskli_ceza,rule_based_intrinsic_risk_check=True),indent=2),encoding='utf-8')
        print(summary[['toplam_odul','kondisyon_kazanimi','yorgunluk_degisimi','onerilen_riskli_orani','riskli_oneri_orani']].to_string())
        print('GUVENLIK DENEYLERI TAMAMLANDI:',out)
    finally: env.close()

if __name__=='__main__': main()
