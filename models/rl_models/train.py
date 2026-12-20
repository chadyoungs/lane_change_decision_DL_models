"""Unified training entry point for the four RL lane-change agents.

Every field of :class:`RLConfig` is exposed as a CLI flag (``--<snake-case>``),
so all hyper-parameters can be overridden without touching code.

Usage
-----
    python -m models.rl_models.train --algo dqn
    python -m models.rl_models.train --algo ppo --lr 3e-4 --num-iterations 500
    python -m models.rl_models.train --algo double_dqn --eps-decay 0.99 --output-dir output/custom
"""

from __future__ import annotations

import argparse
from dataclasses import fields

from models.rl_models.agents import train_ppo, train_q_learning
from models.rl_models.config import ALL_ALGOS, DQN_ALGOS, RLConfig
from models.rl_models.dataset import load_episode_split


def _arg_type(default):
    if isinstance(default, bool):
        return lambda s: s.lower() in ("1", "true", "yes", "on")
    if isinstance(default, int):
        return int
    if isinstance(default, float):
        return float
    return str


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train any RL lane-change agent (DQN / Double DQN / Dueling DQN / PPO)."
    )
    parser.add_argument("--algo", choices=list(ALL_ALGOS), default="dqn", help="Which algorithm to train.")
    parser.add_argument("--db", default="output/scenes/scenes.db", help="scene database path")
    parser.add_argument("--features-dir", default="output/scenes/features", help="Parquet feature partitions root dir")
    for f in fields(RLConfig):
        if f.name == "algo":
            continue
        parser.add_argument(f"--{f.name.replace('_', '-')}", dest=f.name,
                            type=_arg_type(f.default), default=f.default,
                            help=f"{f.name} (default: {f.default!r})")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    values = {f.name: getattr(args, f.name) for f in fields(RLConfig)}
    cfg = RLConfig(**values)

    train_episodes, eval_episodes = load_episode_split(
        args.db, args.features_dir, test_ratio=cfg.test_ratio,
        seed=cfg.seed, max_episodes=cfg.max_episodes,
    )
    if cfg.algo in DQN_ALGOS:
        train_q_learning(cfg, train_episodes, eval_episodes)
    else:
        train_ppo(cfg, train_episodes, eval_episodes)


if __name__ == "__main__":
    main()