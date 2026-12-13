"""PersonaFit validation baselines; original simulator and agents unchanged."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from q_learning import environment, sim

BASE = Path(__file__).resolve().parent

def random_policy(rng):
    return lambda obs, env: int(rng.integers(env.action_space.n))

def rule_based(obs, env):
    atl, ctl, tsb, pulse, load, sleep, motivation, hard_days = obs
    # Fixed simulation heuristics, not clinical thresholds.
    if tsb < -20 or sleep < 5 or motivation < .25:
        return 0
    if tsb < -10 or sleep < 6 or pulse > 5 or hard_days >= 2:
        allowed = ('hafif',)
    elif tsb >= 5 and sleep >= 7 and motivation >= .65 and ctl >= 80:
        allowed = ('hafif', 'orta', 'yuksek')
    else:
        allowed = ('hafif', 'orta')
    candidates = [i for i,a in enumerate(sim.AKSIYONLAR)
                  if a['sinif'] in allowed and not env.riskli_mi(i)]
    if not candidates:
        return 0
    # Choose safe session closest to current chronic load, weighted by completion.
    target = max(15., float(ctl))
    return min(candidates, key=lambda i: abs(env.seans_yuku(i)[0]*env.tamamlama_olasiligi(i)-target))

def main():
    env = environment()
    profiles = sorted(set(env.k['profil_uyeleri'].values()))
    rows, traces = [], []
    out = BASE/'sonuclar'/'baseline_validation'
    out.mkdir(parents=True, exist_ok=True)
    try:
        for profile in profiles:
            for seed in range(100000,100030):
                for name, policy in [('random', random_policy(np.random.default_rng(seed))), ('rule_based', rule_based)]:
                    df = sim.bolum_oynat(env, policy, seed=seed, profil=profile)
                    rows.append(dict(ajan=name, profil=profile, seed=seed, **sim.bolum_ozeti(df)))
                    if seed == 100000:
                        traces.append(df.assign(ajan=name))
            print('Profil tamamlandi:', profile, flush=True)
        results = pd.DataFrame(rows)
        results.to_csv(out/'dogrulama.csv', index=False, encoding='utf-8-sig')
        pd.concat(traces, ignore_index=True).to_csv(out/'ornek_60_gun.csv', index=False, encoding='utf-8-sig')
        grouped = results.drop(columns='seed').groupby(['ajan','profil'])
        summary = grouped.mean(numeric_only=True)
        summary.to_csv(out/'dogrulama_ortalama.csv', encoding='utf-8-sig')
        grouped.std(numeric_only=True).to_csv(out/'dogrulama_std.csv', encoding='utf-8-sig')
        (out/'ayarlar.json').write_text(json.dumps(dict(seed_start=100000, seed_end=100029, filtre=True, odul=env.odul_k, riskli_ceza='onerilen', rule_version=1), indent=2), encoding='utf-8')
        print(summary[['toplam_odul','kondisyon_kazanimi','onerilen_riskli_orani','riskli_oneri_orani']].to_string())
        print('BASELINE TAMAMLANDI:', out)
    finally:
        env.close()

if __name__ == '__main__':
    main()
