"""DQN for the unchanged PersonaFit simulator. CPU training."""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from q_learning import environment, sim

BASE=Path(__file__).resolve().parent

def network(n,m):
    return nn.Sequential(nn.Linear(n,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,m))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--episodes',type=int,default=1000)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--gamma',type=float,default=.95)
    a=p.parse_args()
    if a.episodes<1 or not 0<=a.seed<100000 or a.lr<=0 or not 0<=a.gamma<=1: p.error('Gecersiz parametre')
    torch.set_num_threads(1); torch.manual_seed(a.seed)
    rng=np.random.default_rng(a.seed); env=environment()
    profiles=sorted(set(env.k['profil_uyeleri'].values()))
    lo=env.observation_space.low; hi=env.observation_space.high
    n=len(lo); m=env.action_space.n
    def norm(x): return ((np.asarray(x,dtype=np.float32)-lo)/(hi-lo)*2-1).astype(np.float32)
    online=network(n,m); target=network(n,m); target.load_state_dict(online.state_dict()); target.eval()
    initial=network(n,m); initial.load_state_dict(online.state_dict()); initial.eval()
    opt=torch.optim.Adam(online.parameters(),lr=a.lr)
    capacity=20000; batch=64
    states=np.empty((capacity,n),np.float32); nexts=np.empty_like(states)
    acts=np.empty(capacity,np.int64); rewards=np.empty(capacity,np.float32); ends=np.empty(capacity,np.float32)
    steps=0; history=[]; start=time.perf_counter()
    def greedy(model,obs):
        with torch.no_grad(): return int(model(torch.from_numpy(norm(obs))).argmax().item())
    for ep in range(a.episodes):
        profile=profiles[ep%len(profiles)]
        obs,_=env.reset(seed=int(rng.integers(0,100000)),options={'profil':profile})
        eps=max(.05,1-.95*ep/max(1,a.episodes*.8)); total=0.; losses=[]; done=False
        while not done:
            action=int(rng.integers(m)) if rng.random()<eps else greedy(online,obs)
            nxt,r,terminated,truncated,_=env.step(action); done=terminated or truncated
            i=steps%capacity; states[i]=norm(obs); nexts[i]=norm(nxt); acts[i]=action; rewards[i]=r; ends[i]=done
            steps+=1; total+=r; obs=nxt
            if steps>=256 and steps%4==0:
                idx=rng.choice(min(steps,capacity),batch,replace=False)
                q=online(torch.from_numpy(states[idx])).gather(1,torch.from_numpy(acts[idx,None])).squeeze(1)
                with torch.no_grad(): y=torch.from_numpy(rewards[idx])+a.gamma*(1-torch.from_numpy(ends[idx]))*target(torch.from_numpy(nexts[idx])).max(1).values
                loss=nn.functional.smooth_l1_loss(q,y); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(online.parameters(),10); opt.step(); losses.append(loss.item())
            if steps%500==0: target.load_state_dict(online.state_dict())
        history.append(dict(episode=ep+1,profil=profile,epsilon=eps,toplam_odul=total,loss=np.mean(losses) if losses else None))
        if (ep+1)%50==0 or ep+1==a.episodes: print(f'Bolum {ep+1}/{a.episodes} | Son 100 ortalama odul: {np.mean([x["toplam_odul"] for x in history[-100:]]):.2f}',flush=True)
    out=BASE/'sonuclar'/f'dqn_seed{a.seed}_ep{a.episodes}_lr{a.lr}_g{a.gamma}'; out.mkdir(parents=True,exist_ok=True)
    torch.save({'state_dict':online.state_dict(),'low':lo.tolist(),'high':hi.tolist(),'n':n,'m':m},out/'dqn_model.pt')
    pd.DataFrame(history).to_csv(out/'egitim.csv',index=False,encoding='utf-8-sig')
    rows=[]; traces=[]
    for profile in profiles:
        for seed in range(100000,100030):
            for name,model in [('egitilmemis_dqn',initial),('dqn',online)]:
                df=sim.bolum_oynat(env,lambda obs,e:greedy(model,obs),seed=seed,profil=profile)
                rows.append(dict(ajan=name,profil=profile,seed=seed,**sim.bolum_ozeti(df)))
                if seed==100000: traces.append(df.assign(ajan=name))
    results=pd.DataFrame(rows); results.to_csv(out/'dogrulama.csv',index=False,encoding='utf-8-sig')
    pd.concat(traces).to_csv(out/'ornek_60_gun.csv',index=False,encoding='utf-8-sig')
    summary=results.groupby(['ajan','profil']).mean(numeric_only=True).drop(columns='seed'); summary.to_csv(out/'dogrulama_ortalama.csv',encoding='utf-8-sig')
    (out/'ayarlar.json').write_text(json.dumps({**vars(a),'hidden':[64,64],'batch':batch,'replay_capacity':capacity,'warmup':256,'train_every':4,'target_every':500,'epsilon_min':.05,'epsilon_decay_fraction':.8,'odul':env.odul_k,'filtre':True,'riskli_ceza':'onerilen','sure_saniye':time.perf_counter()-start},indent=2),encoding='utf-8')
    print(summary[['toplam_odul','kondisyon_kazanimi','onerilen_riskli_orani','riskli_oneri_orani']].to_string()); print('DQN TAMAMLANDI:',out); env.close()

if __name__=='__main__': main()
