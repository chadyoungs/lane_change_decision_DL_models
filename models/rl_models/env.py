"""Offline lane-change decision environment backed by highD Feature-A episodes.

Each episode is one recorded driving event (lane change or lane keep).  The
agent observes the 16-dim Feature-A state at every frame (25 fps -> 50 frames
= 2 s) and picks an action in {0: keep, 1: left, 2: right}.

Offline-environment caveat
--------------------------
The next state always advances along the recorded trajectory regardless of the
chosen action, and the terminal reward is the ground-truth match.  The agents
therefore learn a *supervised* sequence classifier wrapped in an RL loop; they
do not change the traffic scene.  Interpret results accordingly.

Reward
------
* per-step safety: -0.05 for each surrounding TTC below 2 s,
* per-step comfort: -0.01 * |lateral acceleration|,
* terminal: +1 if action == ground-truth label else -1.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

Episode = tuple[np.ndarray, int]

STATE_DIM = 16
N_ACTIONS = 3  # keep=0, left=1, right=2

# Indices inside the 16-dim Feature-A vector
IDX_LEFT_LANE_EXIST = 0
IDX_RIGHT_LANE_EXIST = 1
IDX_DELTA_Y = 2
IDX_Y_VEL = 3
IDX_Y_ACC = 4
IDX_X_VEL = 5
IDX_X_ACC = 6
IDX_CAR_TYPE = 7
IDX_TTC_PRECEDING = 8
IDX_TTC_FOLLOWING = 9
IDX_TTC_LEFT_PREC = 10
IDX_TTC_LEFT_ALONG = 11
IDX_TTC_LEFT_FOLLOW = 12
IDX_TTC_RIGHT_PREC = 13
IDX_TTC_RIGHT_ALONG = 14
IDX_TTC_RIGHT_FOLLOW = 15

TTC_INDICES = (
    IDX_TTC_PRECEDING, IDX_TTC_FOLLOWING,
    IDX_TTC_LEFT_PREC, IDX_TTC_LEFT_ALONG, IDX_TTC_LEFT_FOLLOW,
    IDX_TTC_RIGHT_PREC, IDX_TTC_RIGHT_ALONG, IDX_TTC_RIGHT_FOLLOW,
)

TTC_CLIP_MAX = 30.0
TTC_THRESHOLD = 2.0
SAFETY_PENALTY = -0.05
COMFORT_PENALTY = -0.01
CORRECT_REWARD = 1.0
WRONG_PENALTY = -1.0


def encode_obs(raw: Sequence[float]) -> np.ndarray:
    """Convert one raw Feature-A frame to the env observation (TTC clipped)."""
    obs = np.asarray(raw, dtype=np.float32).copy()
    obs[list(TTC_INDICES)] = np.clip(obs[list(TTC_INDICES)], 0.0, TTC_CLIP_MAX)
    return obs


class LaneChangeEnv:
    """Data-driven lane-change decision environment (gym-like interface)."""

    def __init__(self, data: Sequence[Episode], seed: int = 42) -> None:
        if not data:
            raise ValueError("LaneChangeEnv requires at least one episode")
        self.data = list(data)
        self.rng = np.random.default_rng(seed)
        self._seq: np.ndarray | None = None
        self._label: int = 0
        self._t = 0
        self._T = 0

    # ------------------------------------------------------------------ #
    # gym-like interface
    # ------------------------------------------------------------------ #

    def reset(self, index: int | None = None) -> np.ndarray:
        """Sample (or select by ``index``) an episode and return its first state."""
        if index is None:
            index = int(self.rng.integers(len(self.data)))
        self._seq, self._label = self.data[index]
        self._seq = np.asarray(self._seq, dtype=np.float32)
        self._T = len(self._seq)
        self._t = 0
        return self._get_obs()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        """Advance one frame; returns ``(next_obs, reward, done, info)``."""
        state = self._get_obs()
        terminal = self._t == self._T - 1
        reward = self._compute_reward(state, action, terminal=terminal)

        self._t += 1
        done = self._t >= self._T
        next_obs = self._get_obs() if not done else np.zeros(STATE_DIM, dtype=np.float32)
        return next_obs, reward, done, {"label": self._label, "t": self._t}

    # ------------------------------------------------------------------ #
    # internal helpers
    # ------------------------------------------------------------------ #

    def _get_obs(self) -> np.ndarray:
        return encode_obs(self._seq[self._t])

    def _compute_reward(self, state: np.ndarray, action: int, terminal: bool) -> float:
        reward = 0.0
        for idx in TTC_INDICES:
            ttc = float(state[idx])
            if 0.0 < ttc < TTC_THRESHOLD:
                reward += SAFETY_PENALTY
        reward += COMFORT_PENALTY * abs(float(state[IDX_Y_ACC]))
        if terminal:
            reward += CORRECT_REWARD if action == self._label else WRONG_PENALTY
        return reward

    # ------------------------------------------------------------------ #
    # properties
    # ------------------------------------------------------------------ #

    @property
    def state_dim(self) -> int:
        return STATE_DIM

    @property
    def n_actions(self) -> int:
        return N_ACTIONS

    def __len__(self) -> int:
        return len(self.data)