"""Ajanları eğitir ve dört politikayı aynı test senaryolarında karşılaştırır."""
import argparse
import csv
from pathlib import Path

import numpy as np

from ajanlar import DQN, QLearning
from exercise_env import ExerciseEnv, PROFILES


def train(agent, env, seed, episodes):
    rng = np.random.default_rng(seed)
    profiles = tuple(PROFILES)
    for episode in range(episodes):
        profile = profiles[episode % len(profiles)]
        state, _ = env.reset(seed=seed * 10_000 + episode, options={"profil": profile})
        epsilon = max(0.05, 1 - episode / max(1, episodes * 0.8))
        while True:
            if rng.random() < epsilon:
                action = int(rng.integers(env.action_space.n))
            else:
                action = agent.act(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            agent.learn(state, action, reward, next_state, terminated)
            state = next_state
            if terminated or truncated:
                break


def rule(state):
    _, fatigue, _, recovery = state[:4]
    if fatigue >= 0.75 or recovery < 0.30:
        return 0
    if fatigue >= 0.48:
        return 1
    return 2


def evaluate(env, policy, profile, seed):
    state, start = env.reset(seed=seed, options={"profil": profile})
    total = risk = exercise = completed = minutes = 0
    fatigue = []
    while True:
        action = policy(state)
        state, reward, terminated, truncated, info = env.step(action)
        total += reward
        risk += info["riskli_aksiyon"]
        exercise += action != 0
        completed += info["tamamlandi"]
        minutes += info["sure_dakika"] if info["tamamlandi"] else 0
        fatigue.append(info["yorgunluk_1_5"])
        if terminated or truncated:
            break
    return {
        "toplam_odul": total,
        "riskli_gun_yuzde": 100 * risk / len(fatigue),
        "kondisyon_degisim": info["kondisyon"] - start["kondisyon"],
        "yorgunluk_degisim": info["yorgunluk_1_5"] - start["yorgunluk_1_5"],
        "ortalama_yorgunluk": float(np.mean(fatigue)),
        "tamamlanan_egzersiz_dakika": minutes,
        "egzersiz_secilen_gun": exercise,
        "tamamlama_yuzde": 100 * completed / exercise if exercise else None,
    }


def write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(calibration, out, episodes):
    env = ExerciseEnv(calibration)
    out.mkdir(parents=True, exist_ok=True)
    test_rows = []
    for seed in (11, 22, 33):
        agents = {}
        for name, cls in (("Q-Learning", QLearning), ("DQN", DQN)):
            agent = cls(env.action_space.n, seed, env.observation_space.shape)
            train(agent, env, seed, episodes)
            agent.save(out / f"{name.lower()}_{seed}.npz")
            agents[name] = agent
            print(f"{name} | tohum {seed} | {episodes} eğitim bölümü tamamlandı", flush=True)

        for profile in PROFILES:
            for test_seed in range(900_001, 900_011):
                random = np.random.default_rng(test_seed)
                policies = {
                    "Rastgele": lambda _: int(random.integers(env.action_space.n)),
                    "Kural tabanlı": rule,
                    **{name: agent.act for name, agent in agents.items()},
                }
                for name, policy in policies.items():
                    test_rows.append({
                        "yontem": name, "profil": profile, "egitim_tohumu": seed,
                        "test_tohumu": test_seed, **evaluate(env, policy, profile, test_seed),
                    })
    env.close()
    write_rows(out / "test_bolumleri.csv", test_rows)
    summary = []
    for name in ("Rastgele", "Kural tabanlı", "Q-Learning", "DQN"):
        rows = [row for row in test_rows if row["yontem"] == name]
        # Önce her eğitim tohumunun senaryo ortalamasını al.
        # Sabit politikalar için her senaryo üç kez aynıdır, bir kopyası yeterli.
        seeds = (11,) if name in ("Rastgele", "Kural tabanlı") else (11, 22, 33)
        summary_row = {"yontem": name, "egitim_tekrari": 0 if len(seeds) == 1 else len(seeds)}
        for key in list(rows[0])[4:]:
            means = []
            for seed in seeds:
                values = [row[key] for row in rows if row["egitim_tohumu"] == seed and row[key] is not None]
                if values:
                    means.append(np.mean(values))
            summary_row[key + "_ortalama"] = round(float(np.mean(means)), 4) if means else ""
            summary_row[key + "_tohum_std"] = round(float(np.std(means, ddof=1)), 4) if len(means) > 1 else ""
        summary.append(summary_row)
        print(f"{name}: ödül {summary_row['toplam_odul_ortalama']} | "
              f"riskli gün %{summary_row['riskli_gun_yuzde_ortalama']}", flush=True)
    write_rows(out / "karsilastirma.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kalibrasyon", type=Path)
    parser.add_argument("--cikti", type=Path, default=Path("sonuclar_10_5"))
    parser.add_argument("--bolum", type=int, default=360)
    args = parser.parse_args()
    if not 3 <= args.bolum <= 10_000:
        parser.error("--bolum 3 ile 10000 arasında olmalı.")
    compare(args.kalibrasyon, args.cikti, args.bolum)


if __name__ == "__main__":
    main()
