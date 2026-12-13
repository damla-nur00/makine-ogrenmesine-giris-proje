"""PersonaFit: tabular Q-learning, Damla simulator unchanged."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
DAMLA = BASE.parent / 'Damla_NabizModeli'
sys.path.insert(0, str(DAMLA))
import simulator as sim

# Eight observation dimensions, deliberately coarse to limit table size.
BINS = [[50,80], [50,80], [-20,-10,5], [5], [50,100], [6], [.5], [2]]

def state(obs):
    return tuple(int(np.digitize(x, b)) for x,b in zip(obs,BINS))

def environment():
    return sim.ExerciseEnv(guvenlik_filtresi=sim.guvenlik_filtresi,
                           odul={'asiri_yorgunluk':2.0}, riskli_ceza='onerilen')

def greedy(q, obs, rng):
    values = q[state(obs)]
    return int(rng.choice(np.flatnonzero(values == values.max())))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--episodes',type=int,default=3000)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--alpha',type=float,default=.1)
    p.add_argument('--gamma',type=float,default=.95)
    a=p.parse_args()
    if a.episodes<1 or not 0<=a.seed<100000 or not 0<a.alpha<=1 or not 0<=a.gamma<=1:
        p.error('Gecersiz parametre')
    rng=np.random.default_rng(a.seed)
    env=environment()
    profiles=sorted(set(env.k['profil_uyeleri'].values()))
    q=np.zeros(tuple(len(b)+1 for b in BINS)+(env.action_space.n,))
    out=BASE/'sonuclar'/f'q_seed{a.seed}_ep{a.episodes}_a{a.alpha}_g{a.gamma}'
    out.mkdir(parents=True,exist_ok=True)
    history=[]; start=time.perf_counter()
    for ep in range(a.episodes):
        profile=profiles[ep%len(profiles)]
        obs,_=env.reset(seed=int(rng.integers(0,100000)),options={'profil':profile})
        eps=max(.05,1-.95*ep/max(1,a.episodes*.8))
        done=False; total=0
        while not done:
            s=state(obs)
            action=int(rng.integers(env.action_space.n)) if rng.random()<eps else greedy(q,obs,rng)
            nxt,reward,terminated,truncated,_=env.step(action)
            done=terminated or truncated
            target=reward if done else reward+a.gamma*q[state(nxt)].max()
            q[s+(action,)]+=a.alpha*(target-q[s+(action,)])
            obs=nxt; total+=reward
        history.append({'episode':ep+1,'profil':profile,'epsilon':eps,'toplam_odul':total})
        if (ep+1)%100==0 or ep+1==a.episodes:
            print(f'Bolum {ep+1}/{a.episodes} | Son 100 ortalama odul: {np.mean([r["toplam_odul"] for r in history[-100:]]):.2f}',flush=True)
    np.savez_compressed(out/'q_table.npz',q=q)
    with (out/'egitim.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=history[0].keys());w.writeheader();w.writerows(history)
    import pandas as pd
    rows=[]; traces=[]
    # Validation only; reserve 200000+ for final comparison.
    for profile in profiles:
        for seed in range(100000,100030):
            for name,table in [('egitilmemis',np.zeros_like(q)),('q_learning',q)]:
                erng=np.random.default_rng(seed)
                df=sim.bolum_oynat(env,lambda obs,e:greedy(table,obs,erng),seed=seed,profil=profile)
                rows.append({'ajan':name,'profil':profile,'seed':seed,**sim.bolum_ozeti(df)})
                if seed==100000: traces.append(df.assign(ajan=name))
    results=pd.DataFrame(rows);results.to_csv(out/'dogrulama.csv',index=False,encoding='utf-8-sig')
    pd.concat(traces).to_csv(out/'ornek_60_gun.csv',index=False,encoding='utf-8-sig')
    summary=results.groupby(['ajan','profil']).mean(numeric_only=True).drop(columns='seed')
    summary.to_csv(out/'dogrulama_ortalama.csv',encoding='utf-8-sig')
    config={**vars(a),'bins':BINS,'epsilon_start':1,'epsilon_min':.05,'epsilon_decay_fraction':.8,'odul':env.odul_k,'filtre':True,'riskli_ceza':'onerilen','sure_saniye':time.perf_counter()-start}
    (out/'ayarlar.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(summary[['toplam_odul','kondisyon_kazanimi','onerilen_riskli_orani','riskli_oneri_orani']].to_string())
    print('Q-LEARNING TAMAMLANDI:',out)
    env.close()

if __name__=='__main__': main()
