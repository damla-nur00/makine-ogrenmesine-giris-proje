"""Experimental one-step bridge; not a clinical recommendation."""
import numpy as np

def restrict(env, action, score, complete):
    from q_learning import sim
    # Experimental thresholds, not validated health limits.
    allowed = ('dinlenme',) if not complete or not np.isfinite(score) or score <= 2 else (('dinlenme','hafif') if score < 3 else ('dinlenme','hafif','orta','yuksek'))
    if sim.AKSIYONLAR[action]['sinif'] in allowed:
        candidate = action
    else:
        target = env.seans_yuku(action)[0]
        candidates = [(env.seans_yuku(i)[0], i) for i,a in enumerate(sim.AKSIYONLAR) if a['sinif'] in allowed and env.seans_yuku(i)[0] <= target]
        candidate = max(candidates, default=(0,0))[1]
    final = int(sim.guvenlik_filtresi(env,candidate))
    if sim.AKSIYONLAR[final]['sinif'] not in allowed:
        final = 0
    return candidate, final

def compare(name, profile, seed, day, score, complete):
    from q_learning import environment, sim, greedy
    from dashboard_utils import ROOT, DIRS
    env=environment(); rng=np.random.default_rng(seed)
    try:
        folder=ROOT/DIRS[name][0]
        if name=='Q-Learning':
            with np.load(folder/'q_table.npz',allow_pickle=False) as f: q=f['q']
            policy=lambda o:greedy(q,o,rng)
        elif name=='DQN':
            import torch
            from dqn import network
            ck=torch.load(folder/'dqn_model.pt',map_location='cpu',weights_only=False)
            net=network(int(ck['n']),int(ck['m'])); net.load_state_dict(ck['state_dict']); net.eval()
            lo=np.asarray(ck['low'],dtype=np.float32); hi=np.asarray(ck['high'],dtype=np.float32)
            def policy(o):
                with torch.no_grad(): return int(net(torch.from_numpy(((np.asarray(o,dtype=np.float32)-lo)/(hi-lo)*2-1).astype(np.float32))).argmax())
        else: raise ValueError('Bilinmeyen ajan')
        obs,_=env.reset(seed=seed,options={'profil':profile})
        for _ in range(day-1):
            obs,_,term,trunc,_=env.step(policy(obs))
            if term or trunc: raise ValueError('Simulasyon sona erdi')
        action=policy(obs); base=int(sim.guvenlik_filtresi(env,action)); candidate,final=restrict(env,action,score,complete)
        return {k:sim.AKSIYONLAR[v]['ad'] for k,v in [('Ajan seçimi',action),('Orijinal filtre',base),('Wellness kuralı',candidate),('İki katman sonrası',final)]}
    finally: env.close()

def show(score, complete):
    import streamlit as st
    st.subheader('Deneysel RL karar desteği')
    st.warning('Gerçek Wellness tahmini, bağımsız bir simülasyon durumuna uygulanır. Katılımcının gerçek ATL/CTL değeri değildir; klinik öneri değildir.')
    st.caption('Deneysel kural: puan ≤2 veya temel anket girdisi eksikse dinlenme; 2–3 arasında yalnız hafif/dinlenme; ≥3 ise ek kısıt yok. Eşikler doğrulanmış değildir.')
    name=st.selectbox('RL ajanı',['Q-Learning','DQN']); profile=st.selectbox('Bağımsız simülasyon profili',['Az aktif','Orta','Sporcu']); day=st.slider('Bağımsız simülasyon günü',1,60,1)
    if st.button('Kararları karşılaştır'):
        try:
            result=compare(name,profile,100000,day,score,complete)
            a,b=st.columns(2)
            with a:
                with st.container(border=True):
                    st.markdown('**Deneysel son karar**'); st.success(result['İki katman sonrası'])
                    st.write('Ajan seçimi: '+result['Ajan seçimi'])
                    st.write('Orijinal filtre: '+result['Orijinal filtre'])
            with b:
                with st.container(border=True):
                    st.markdown('**Kararın gerekçesi**')
                    reason = 'Temel anket girdisi eksik.' if not complete else ('Wellness puanı ≤2.' if score<=2 else ('Wellness puanı 2–3 arasında.' if score<3 else 'Wellness ek kısıt uygulamıyor.'))
                    st.write(reason); st.write('Wellness kuralı: '+result['Wellness kuralı'])
                    st.write('Orijinal güvenlik filtresi de son kararda uygulanır.')
        except Exception as e: st.error(f'Karar desteği çalışmadı: {e}')
