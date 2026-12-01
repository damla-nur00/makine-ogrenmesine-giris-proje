"""PersonaFit için tablo tabanlı Q-Learning ve NumPy ile DQN."""
from collections import defaultdict

import numpy as np


class QLearning:
    def __init__(self, actions, seed, shape=(), gamma=0.97):
        self.actions = actions
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)
        self.table = defaultdict(lambda: np.zeros(actions))

    @staticmethod
    def key(state):
        fitness, fatigue, motivation, recovery, _, _, _, load, remaining, speed = state
        return tuple(np.digitize([fitness, fatigue, motivation, recovery, load, remaining, speed],
                                 [0.33, 0.66])) + (
            int(fatigue >= 0.75), int(recovery < 0.30), int(np.digitize(speed, [0.15, 0.19])),
        )

    def act(self, state):
        values = self.table.get(self.key(state))
        return 1 if values is None else int(np.argmax(values))

    def learn(self, state, action, reward, next_state, terminated):
        values = self.table[self.key(state)]
        target = reward if terminated else reward + self.gamma * self.table[self.key(next_state)].max()
        values[action] += 0.15 * (target - values[action])

    def save(self, path):
        np.savez_compressed(path, keys=np.array(list(self.table)), values=np.array(list(self.table.values())))


class DQN:
    def __init__(self, actions, seed, shape, gamma=0.97):
        self.rng = np.random.default_rng(seed)
        self.gamma = gamma
        inputs = shape[0]
        hidden = 48
        self.weights = [
            self.rng.normal(0, np.sqrt(2 / inputs), (inputs, hidden)),
            np.zeros(hidden),
            self.rng.normal(0, np.sqrt(2 / hidden), (hidden, actions)),
            np.zeros(actions),
        ]
        self.target = [array.copy() for array in self.weights]
        self.first = [np.zeros_like(array) for array in self.weights]
        self.second = [np.zeros_like(array) for array in self.weights]
        self.capacity = 8192
        self.states = np.empty((self.capacity, inputs))
        self.next_states = np.empty_like(self.states)
        self.actions = np.empty(self.capacity, dtype=int)
        self.rewards = np.empty(self.capacity)
        self.terminal = np.empty(self.capacity, dtype=bool)
        self.count = self.updates = 0

    @staticmethod
    def forward(states, weights):
        w1, b1, w2, b2 = weights
        hidden = np.maximum(states @ w1 + b1, 0)
        return hidden @ w2 + b2, hidden

    def act(self, state):
        q, _ = self.forward(state[None, :], self.weights)
        return int(np.argmax(q[0]))

    def learn(self, state, action, reward, next_state, terminated):
        slot = self.count % self.capacity
        self.states[slot], self.actions[slot], self.rewards[slot] = state, action, reward
        self.next_states[slot], self.terminal[slot] = next_state, terminated
        self.count += 1
        if self.count < 256 or self.count % 4:
            return
        batch_size = 64
        batch = self.rng.integers(min(self.count, self.capacity), size=batch_size)
        x = self.states[batch]
        target_q, _ = self.forward(self.next_states[batch], self.target)
        y = self.rewards[batch] + self.gamma * (~self.terminal[batch]) * target_q.max(axis=1)
        q, hidden = self.forward(x, self.weights)
        rows = np.arange(batch_size)
        delta = np.zeros_like(q)
        # Huber kaybının türevi. Yalnızca seçilen aksiyonun Q değeri güncellenir.
        delta[rows, self.actions[batch]] = np.clip(q[rows, self.actions[batch]] - y, -1, 1) / batch_size
        hidden_delta = (delta @ self.weights[2].T) * (hidden > 0)
        gradients = (x.T @ hidden_delta, hidden_delta.sum(axis=0), hidden.T @ delta, delta.sum(axis=0))
        self.updates += 1
        for i, gradient in enumerate(gradients):
            self.first[i] = 0.9 * self.first[i] + 0.1 * gradient
            self.second[i] = 0.999 * self.second[i] + 0.001 * gradient**2
            m = self.first[i] / (1 - 0.9**self.updates)
            v = self.second[i] / (1 - 0.999**self.updates)
            self.weights[i] -= 0.001 * m / (np.sqrt(v) + 1e-8)
        if self.updates % 100 == 0:
            self.target = [array.copy() for array in self.weights]

    def save(self, path):
        np.savez_compressed(path, w1=self.weights[0], b1=self.weights[1],
                            w2=self.weights[2], b2=self.weights[3])
