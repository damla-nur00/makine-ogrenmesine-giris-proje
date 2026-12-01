"""Kaydedilmiş bir ajanın simülasyon önerilerini gösterir."""
import argparse
from pathlib import Path

import numpy as np

from ajanlar import DQN, QLearning
from exercise_env import ACTIONS, ExerciseEnv, PROFILES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ajan", choices=("q-learning", "dqn"), default="dqn")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--kalibrasyon", type=Path)
    parser.add_argument("--profil", choices=tuple(PROFILES), default="yeni")
    args = parser.parse_args()
    env = ExerciseEnv(args.kalibrasyon)
    cls = DQN if args.ajan == "dqn" else QLearning
    agent = cls(env.action_space.n, 0, env.observation_space.shape)
    path = args.model or Path(__file__).with_name("ornek_sonuclar") / f"{args.ajan}_11.npz"
    with np.load(path, allow_pickle=False) as saved:
        if args.ajan == "dqn":
            agent.weights = [saved[key] for key in ("w1", "b1", "w2", "b2")]
        else:
            agent.table.update((tuple(key), values)
                               for key, values in zip(saved["keys"], saved["values"]))
    state, info = env.reset(seed=900_001, options={"profil": args.profil})
    for day in range(1, env.days + 1):
        action = agent.act(state)
        exercise = ACTIONS[action]
        before = info["yorgunluk_1_5"]
        state, reward, ended, truncated, info = env.step(action)
        print(f"Gün {day:02d} | {before:.2f}/5 | {exercise.name} "
              f"({exercise.minutes} dk) | ödül {reward:+.3f}")
        if ended or truncated:
            break
    env.close()


if __name__ == "__main__":
    main()
