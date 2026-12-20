"""Uniform experience replay buffer shared by the DQN variants."""

from __future__ import annotations

import random
from collections import deque
from typing import NamedTuple

import numpy as np


class Batch(NamedTuple):
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_states: np.ndarray
    dones: np.ndarray


class ReplayBuffer:
    """Circular buffer of ``(s, a, r, s', done)`` transitions."""

    def __init__(self, capacity: int = 100_000, seed: int = 42) -> None:
        self.buffer: deque[tuple] = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def push(self, state, action: int, reward: float, next_state, done: bool) -> None:
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Batch:
        if batch_size > len(self.buffer):
            raise ValueError(f"cannot sample {batch_size} transitions from buffer of {len(self.buffer)}")
        batch = self.rng.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return Batch(
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(dones, dtype=np.bool_),
        )

    def __len__(self) -> int:
        return len(self.buffer)