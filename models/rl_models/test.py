"""Evaluate a trained RL agent checkpoint on the held-out recordings.

Reports accuracy, miss rate, false-alarm rate and a 3x3 confusion matrix, and
writes a confusion-matrix figure next to the checkpoint.

Usage
-----
    python -m models.rl_models.test --algo dqn --checkpoint output/dqn_best.pth
    python -m models.rl_models.test --algo ppo --checkpoint output/ppo_best.pth --n-eval 1000
"""

from __future__ import annotations

import argparse
from pathlib import Path

from models.rl_models.agents import (
    build_q_network,
    evaluate_policy,
    evaluate_q,
)
from models.rl_models.config import ALL_ALGOS
from models.rl_models.dataset import load_episode_split
from models.rl_models.networks import PolicyNet
from training.engine import get_logger, load_state_dict, resolve_device
from training.plotting import plot_confusion_matrix

logger = get_logger("rl.test")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained RL agent checkpoint on the test recordings")
    parser.add_argument("--algo", choices=list(ALL_ALGOS), required=True)
    parser.add_argument("--checkpoint", required=True, help="path to the trained .pth (state_dict)")
    parser.add_argument("--db", default="output/scenes/scenes.db")
    parser.add_argument("--features-dir", default="output/scenes/features")
    parser.add_argument("--n-eval", type=int, default=200, help="max episodes to evaluate (distinct)")
    parser.add_argument("--hidden-dim", type=int, default=128, help="network hidden width (must match training)")
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=1, help="split seed (must match training)")
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto | cuda | cpu")
    args = parser.parse_args()

    device = resolve_device(args.device)
    _, test_episodes = load_episode_split(
        args.db, args.features_dir, test_ratio=args.test_ratio,
        seed=args.seed, max_episodes=args.max_episodes,
    )
    logger.info("test episodes: %d", len(test_episodes))

    if args.algo == "ppo":
        policy = PolicyNet(16, 3, args.hidden_dim).to(device)
        policy.load_state_dict(load_state_dict(args.checkpoint, device))
        metrics = evaluate_policy(policy, test_episodes, args.n_eval, device)
    else:
        net = build_q_network(args.algo, 16, 3, args.hidden_dim).to(device)
        net.load_state_dict(load_state_dict(args.checkpoint, device))
        metrics = evaluate_q(net, test_episodes, args.n_eval, device)

    print(metrics.report(f"RL test ({args.algo})"))

    plot_path = Path(args.checkpoint).with_name("plots") / f"{args.algo}_confusion.png"
    plot_confusion_matrix(metrics.confusion, plot_path, title=f"{args.algo} test confusion")
    logger.info("confusion matrix figure: %s", plot_path)


if __name__ == "__main__":
    main()