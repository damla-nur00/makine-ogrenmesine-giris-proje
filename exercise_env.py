"""PersonaFit'in 60 günlük Gymnasium egzersiz simülasyonu."""
from dataclasses import dataclass
import json
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np


@dataclass(frozen=True)
class Profile:
    fitness: float
    motivation: float
    recovery: float
    recovery_speed: float


PROFILES = {
    "yeni": Profile(0.25, 0.75, 0.65, 0.13),
    "aktif": Profile(0.48, 0.70, 0.72, 0.17),
    "antrenmanli": Profile(0.70, 0.78, 0.80, 0.21),
}


@dataclass(frozen=True)
class Exercise:
    name: str
    minutes: int
    intensity: float

    @property
    def load(self):
        return self.minutes / 30 * self.intensity


ACTIONS = (
    Exercise("Dinlenme", 0, 0.0),
    Exercise("Yürüyüş", 20, 0.35),
    Exercise("Bisiklet", 25, 0.60),
    Exercise("Koşu", 20, 0.90),
)
OBSERVATION_NAMES = (
    "kondisyon", "yorgunluk", "motivasyon", "toparlanma",
    "uyku_dakika_olcekli", "dinlenik_nabiz_olcekli", "onceki_gun_adim_olcekli",
    "birikmis_egzersiz_yuku", "kalan_gun_orani", "toparlanma_hizi",
)


def unit(value):
    return float(np.clip(value, 0.0, 1.0))


class ExerciseEnv(gym.Env):
    """Aksiyon seçimi, ertesi gün durumu ve ödül tek adımda hesaplanır."""

    metadata = {"render_modes": []}

    def __init__(self, calibration_path=None, days=60):
        super().__init__()
        if isinstance(days, bool) or not isinstance(days, int) or days < 1:
            raise ValueError("days pozitif bir tam sayı olmalı.")
        path = (Path(calibration_path) if calibration_path is not None
                else Path(__file__).with_name("kalibrasyon.json"))
        self.calibration = json.loads(path.read_text(encoding="utf-8-sig"))
        self.days = days
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Box(0, 1, shape=(len(OBSERVATION_NAMES),), dtype=np.float32)
        self.finished = True

    def sample_signal(self, name):
        return float(np.interp(
            self.np_random.random(), self.calibration["yuzdelikler"],
            self.calibration["sinyaller"][name]["degerler"],
        ))

    def scale_signal(self, field, value):
        lower, *_, upper = self.calibration["sinyaller"][field]["degerler"]
        return unit((value - lower) / (upper - lower)) if upper > lower else 0.5

    def update_morning(self):
        self.sleep_minutes = self.sample_signal("uyku_dakika")
        self.resting_hr = self.sample_signal("dinlenik_nabiz")
        self.previous_steps = self.sample_signal("adim")

    def observation(self):
        return np.array([
            self.fitness, self.fatigue, self.motivation, self.recovery,
            self.scale_signal("uyku_dakika", self.sleep_minutes),
            self.scale_signal("dinlenik_nabiz", self.resting_hr),
            self.scale_signal("adim", self.previous_steps),
            self.training_load, (self.days - self.day) / self.days,
            self.profile.recovery_speed,
        ], dtype=np.float32)

    def info(self):
        return {
            "tamamlanan_gun": self.day, "profil": self.profile_name,
            "kondisyon": self.fitness, "yorgunluk_1_5": 1 + 4 * self.fatigue,
            "motivasyon": self.motivation, "toparlanma": self.recovery,
            "uyku_dakika": self.sleep_minutes, "dinlenik_nabiz": self.resting_hr,
            "onceki_gun_adim": self.previous_steps,
            "birikmis_egzersiz_yuku": self.training_load,
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.profile_name = (options or {}).get("profil")
        if self.profile_name is None:
            self.profile_name = str(self.np_random.choice(tuple(PROFILES)))
        if self.profile_name not in PROFILES:
            raise ValueError(f"Bilinmeyen profil: {self.profile_name}")
        self.profile = PROFILES[self.profile_name]
        self.day = 0
        self.finished = False
        self.fitness = self.profile.fitness
        self.motivation = self.profile.motivation
        self.recovery = self.profile.recovery
        self.fatigue = unit((self.sample_signal("yorgunluk") - 1) / 4)
        self.training_load = 0.0
        self.update_morning()
        return self.observation(), self.info()

    def step(self, action):
        if self.finished:
            raise RuntimeError("Yeni bölüm için önce reset() çağrılmalı.")
        if not self.action_space.contains(action):
            raise ValueError(f"Geçersiz aksiyon: {action}")
        exercise = ACTIONS[action]
        sleep_score = self.scale_signal("uyku_dakika", self.sleep_minutes)
        hr_score = self.scale_signal("dinlenik_nabiz", self.resting_hr)
        steps_score = self.scale_signal("adim", self.previous_steps)
        risky = exercise.intensity >= 0.6 and (self.fatigue >= 0.75 or self.recovery < 0.30)
        probability = unit(0.85 + 0.2 * self.motivation + 0.12 * self.fitness
                           - 0.5 * self.fatigue * exercise.intensity)
        completion_draw = self.np_random.random()
        completed = exercise.minutes > 0 and completion_draw < probability
        load = exercise.load * (1.0 if completed else 0.3)
        old_fitness, old_fatigue = self.fitness, self.fatigue
        self.fitness = unit(self.fitness + 0.07 * load * (1 - self.fitness)
                            * (0.5 + 0.5 * self.recovery) - 0.004)
        recovered = self.profile.recovery_speed * (0.65 + 0.65 * sleep_score)
        daily_stress = 0.03 + 0.04 * hr_score + 0.04 * steps_score
        self.fatigue = unit(0.86 * self.fatigue + daily_stress + 0.38 * load
                            + 0.10 * self.training_load - recovered
                            + self.np_random.normal(0, 0.035))
        self.recovery = unit(0.62 * self.recovery + recovered + 0.25
                             - 0.25 * load - 0.12 * self.fatigue)
        self.motivation = unit(0.92 * self.motivation + 0.08 * self.profile.motivation
                               + 0.02 * completed - 0.04 * self.fatigue - 0.03 * risky)
        self.training_load = unit(0.72 * self.training_load + 0.28 * load)
        excess = max(0.0, self.fatigue - max(old_fatigue, 0.60))
        reward = 8 * (self.fitness - old_fitness) + 0.08 * completed - 1.2 * excess - 0.75 * risky
        self.day += 1
        self.finished = self.day == self.days
        self.update_morning()
        info = self.info()
        info.update(aksiyon=exercise.name, sure_dakika=exercise.minutes,
                    tamamlandi=bool(completed), riskli_aksiyon=bool(risky))
        return self.observation(), float(reward), self.finished, False, info
