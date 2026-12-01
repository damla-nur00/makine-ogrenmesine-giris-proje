"""Üç profilde rastgele aksiyonlarla simülasyon ortamını çalıştırır."""
import argparse
import csv
from pathlib import Path

from exercise_env import ExerciseEnv, PROFILES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kalibrasyon", type=Path)
    parser.add_argument("--cikti", type=Path, default=Path("simulasyon_ornegi.csv"))
    args = parser.parse_args()
    env = ExerciseEnv(args.kalibrasyon)
    rows = []
    for profile in PROFILES:
        env.action_space.seed(42)
        _, info = env.reset(seed=42, options={"profil": profile})
        initial = info["kondisyon"]
        total = 0.0
        for _ in range(env.days):
            _, reward, ended, truncated, info = env.step(env.action_space.sample())
            total += reward
            rows.append({"odul": reward, **info})
            if ended or truncated:
                break
        print(f"{profile}: {info['tamamlanan_gun']} gün | kondisyon "
              f"{initial:.2f} → {info['kondisyon']:.2f} | toplam ödül {total:.2f}")
    with args.cikti.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    env.close()


if __name__ == "__main__":
    main()
