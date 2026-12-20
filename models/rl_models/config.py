"""Hyper-parameters for all four RL lane-change agents (single source of truth)."""

from __future__ import annotations

from dataclasses import dataclass

DQN_ALGOS = ("dqn", "double_dqn", "dueling_dqn")
ALL_ALGOS = DQN_ALGOS + ("ppo",)


@dataclass(slots=True)
class RLConfig:
    """All hyper-parameters for the four RL agents in one place.

    ``algo`` selects the network / update rule; the DQN family shares the
    Q-learning loop, while PPO uses the on-policy actor-critic loop.
    """

    # --- common ---
    algo: str = "dqn"            # dqn | double_dqn | dueling_dqn | ppo
    seed: int = 1
    device: str = "auto"         # auto | cuda | cpu
    hidden_dim: int = 128
    lr: float = 1e-3
    gamma: float = 0.99
    output_dir: str = ""         # "" -> <repo>/output
    test_ratio: float = 0.2
    max_episodes: int = 0        # 0 -> use every episode in the split

    # --- DQN family ---
    num_episodes: int = 3000
    batch_size: int = 64
    buffer_capacity: int = 100_000
    min_buffer_size: int = 1000
    target_update: int = 200
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay: float = 0.995
    eval_every: int = 100
    n_eval: int = 200

    # --- PPO ---
    num_iterations: int = 300
    rollout_steps: int = 512
    mini_batch_size: int = 64
    ppo_epochs: int = 4
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    ppo_eval_every: int = 10