"""DQN / Double DQN / Dueling DQN / PPO training and evaluation loops.

The four agents share data loading, ε-greedy action selection, greedy evaluation,
checkpointing and plotting; only the network and update rule differ.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from models.rl_models.config import DQN_ALGOS, RLConfig
from models.rl_models.env import Episode, LaneChangeEnv, encode_obs
from models.rl_models.networks import DuelingQNetwork, PolicyNet, QNetwork, ValueNet
from models.rl_models.replay_buffer import ReplayBuffer
from training.engine import get_logger, resolve_device, save_state_dict, seed_everything
from training.metrics import ClassificationMetrics, classification_metrics
from training.plotting import plot_history

logger = get_logger("rl.agents")

REPO_ROOT = Path(__file__).resolve().parents[2]


def output_dir(cfg: RLConfig) -> Path:
    path = Path(cfg.output_dir) if cfg.output_dir else REPO_ROOT / "output"
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_q_network(algo: str, state_dim: int, n_actions: int, hidden_dim: int) -> nn.Module:
    """Return the Q-network matching ``algo``."""
    if algo == "dueling_dqn":
        return DuelingQNetwork(state_dim, n_actions, hidden_dim)
    return QNetwork(state_dim, n_actions, hidden_dim)


# --------------------------------------------------------------------------- #
# greedy evaluation (deterministic: distinct episodes, final-frame decision)
# --------------------------------------------------------------------------- #

def _sample_episodes(episodes: Sequence[Episode], n_eval: int, seed: int = 99) -> list[Episode]:
    rng = np.random.default_rng(seed)
    n = min(max(n_eval, 1), len(episodes))
    indices = rng.choice(len(episodes), size=n, replace=False)
    return [episodes[int(i)] for i in indices]


@torch.no_grad()
def evaluate_q(q_net: nn.Module, episodes: Sequence[Episode], n_eval: int,
               device: torch.device) -> ClassificationMetrics:
    """Greedy accuracy of a Q-network: prediction at the final frame of each episode."""
    chosen = _sample_episodes(episodes, n_eval)
    obs = torch.from_numpy(np.stack([encode_obs(seq[-1]) for seq, _ in chosen])).to(device)
    preds = q_net(obs).argmax(dim=1).cpu().numpy()
    labels = np.array([label for _, label in chosen], dtype=np.int64)
    return classification_metrics(labels, preds)


@torch.no_grad()
def evaluate_policy(policy: PolicyNet, episodes: Sequence[Episode], n_eval: int,
                    device: torch.device) -> ClassificationMetrics:
    """Greedy (argmax) accuracy of the PPO policy at the final frame of each episode."""
    chosen = _sample_episodes(episodes, n_eval)
    obs = torch.from_numpy(np.stack([encode_obs(seq[-1]) for seq, _ in chosen])).to(device)
    preds = policy.get_dist(obs).probs.argmax(dim=1).cpu().numpy()
    labels = np.array([label for _, label in chosen], dtype=np.int64)
    return classification_metrics(labels, preds)


# --------------------------------------------------------------------------- #
# DQN family
# --------------------------------------------------------------------------- #

def select_action(q_net: nn.Module, state: np.ndarray, eps: float, n_actions: int,
                  device: torch.device) -> int:
    """ε-greedy action selection."""
    if random.random() < eps:
        return random.randrange(n_actions)
    with torch.no_grad():
        s = torch.from_numpy(np.asarray(state, dtype=np.float32)).unsqueeze(0).to(device)
        return int(q_net(s).argmax(dim=1).item())


def compute_target(use_double: bool, online_next: torch.Tensor, target_next: torch.Tensor,
                   rewards: torch.Tensor, dones: torch.Tensor, gamma: float) -> torch.Tensor:
    """Bootstrap target: plain DQN uses target max; Double/Dueling select with the online net."""
    with torch.no_grad():
        if use_double:
            best_actions = online_next.argmax(dim=1, keepdim=True)
            next_q = target_next.gather(1, best_actions).squeeze(1)
        else:
            next_q = target_next.max(dim=1).values
        next_q = next_q.masked_fill(dones, 0.0)
        return rewards + gamma * next_q


def train_step_q(q_net: nn.Module, target_net: nn.Module, optimizer: optim.Optimizer,
                 replay_buffer: ReplayBuffer, loss_fn: nn.Module, cfg: RLConfig,
                 use_double: bool, device: torch.device) -> float:
    """One Q-learning gradient step on a sampled mini-batch."""
    batch = replay_buffer.sample(cfg.batch_size)
    states = torch.from_numpy(batch.states).to(device)
    actions = torch.from_numpy(batch.actions).to(device)
    rewards = torch.from_numpy(batch.rewards).to(device)
    next_states = torch.from_numpy(batch.next_states).to(device)
    dones = torch.from_numpy(batch.dones).to(device)

    q_values = q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
    targets = compute_target(use_double, q_net(next_states), target_net(next_states),
                             rewards, dones, cfg.gamma)

    loss = loss_fn(q_values, targets)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(q_net.parameters(), max_norm=10.0)
    optimizer.step()
    return float(loss.item())


def train_q_learning(cfg: RLConfig, train_episodes: Sequence[Episode],
                     eval_episodes: Sequence[Episode]) -> float:
    """Train one DQN-family agent and return the best eval accuracy."""
    if cfg.algo not in DQN_ALGOS:
        raise ValueError(f"train_q_learning expects one of {DQN_ALGOS}, got {cfg.algo!r}")
    device = resolve_device(cfg.device)
    seed_everything(cfg.seed)

    save_path = output_dir(cfg) / f"{cfg.algo}_best.pth"
    env = LaneChangeEnv(train_episodes, seed=cfg.seed)
    replay_buffer = ReplayBuffer(cfg.buffer_capacity, seed=cfg.seed)

    q_net = build_q_network(cfg.algo, env.state_dim, env.n_actions, cfg.hidden_dim).to(device)
    target_net = build_q_network(cfg.algo, env.state_dim, env.n_actions, cfg.hidden_dim).to(device)
    target_net.load_state_dict(q_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(q_net.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()
    use_double = cfg.algo in ("double_dqn", "dueling_dqn")

    eps = cfg.eps_start
    total_steps = 0
    best_acc = 0.0
    history: dict[str, list[float]] = {"avg_loss": [], "eval_acc": []}

    logger.info("training %s on %d episodes (eval on %d held-out episodes)",
                cfg.algo, len(train_episodes), len(eval_episodes))
    for episode in range(1, cfg.num_episodes + 1):
        state = env.reset()
        done = False
        ep_loss, ep_steps = 0.0, 0

        while not done:
            action = select_action(q_net, state, eps, env.n_actions, device)
            next_state, reward, done, _ = env.step(action)
            replay_buffer.push(state, action, reward, next_state, done)
            state = next_state
            total_steps += 1
            ep_steps += 1

            if len(replay_buffer) >= max(cfg.min_buffer_size, cfg.batch_size):
                ep_loss += train_step_q(q_net, target_net, optimizer, replay_buffer,
                                        loss_fn, cfg, use_double, device)

            if total_steps % cfg.target_update == 0:
                target_net.load_state_dict(q_net.state_dict())

        eps = max(cfg.eps_end, eps * cfg.eps_decay)

        if episode % cfg.eval_every == 0:
            metrics = evaluate_q(q_net, eval_episodes, cfg.n_eval, device)
            avg_loss = ep_loss / max(ep_steps, 1)
            history["avg_loss"].append(avg_loss)
            history["eval_acc"].append(metrics.accuracy)
            logger.info("episode %5d | steps %7d | eps %.3f | loss %.4f | eval_acc %.4f",
                        episode, total_steps, eps, avg_loss, metrics.accuracy)
            if metrics.accuracy > best_acc:
                best_acc = metrics.accuracy
                save_state_dict(q_net.state_dict(), save_path)
                logger.info("saved best model (acc=%.4f) -> %s", best_acc, save_path)

    if not save_path.exists():
        save_state_dict(q_net.state_dict(), save_path)
        logger.info("no eval improved yet; saved final model -> %s", save_path)
    _finish_run(cfg, history, save_path)
    logger.info("%s training complete. Best eval accuracy: %.4f", cfg.algo, best_acc)
    return best_acc


# --------------------------------------------------------------------------- #
# PPO
# --------------------------------------------------------------------------- #

def collect_rollout(env: LaneChangeEnv, policy: PolicyNet, value_net: ValueNet,
                    rollout_steps: int, device: torch.device):
    """Collect ``rollout_steps`` transitions and the bootstrap value."""
    states, actions, log_probs_old, rewards, dones, values = [], [], [], [], [], []
    state = env.reset()
    for _ in range(rollout_steps):
        s_t = torch.from_numpy(state).unsqueeze(0).to(device)
        with torch.no_grad():
            action, log_prob = policy.act(s_t)
            value = value_net(s_t)
        action_item = int(action.item())
        next_state, reward, done, _ = env.step(action_item)

        states.append(state)
        actions.append(action_item)
        log_probs_old.append(float(log_prob.item()))
        rewards.append(float(reward))
        dones.append(bool(done))
        values.append(float(value.item()))
        state = env.reset() if done else next_state

    s_last = torch.from_numpy(state).unsqueeze(0).to(device)
    with torch.no_grad():
        last_value = float(value_net(s_last).item())
    return states, actions, log_probs_old, rewards, dones, values, last_value


def compute_gae(rewards: Sequence[float], dones: Sequence[bool], values: Sequence[float],
                last_value: float, gamma: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Generalised Advantage Estimation and returns."""
    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(n)):
        next_val = last_value if t == n - 1 else values[t + 1]
        mask = 0.0 if dones[t] else 1.0
        delta = rewards[t] + gamma * next_val * mask - values[t]
        gae = delta + gamma * lam * mask * gae
        advantages[t] = gae
    returns = advantages + np.asarray(values, dtype=np.float32)
    return advantages, returns


def ppo_update(policy: PolicyNet, value_net: ValueNet, optimizer: optim.Optimizer, cfg: RLConfig,
               states, actions, log_probs_old, advantages, returns,
               device: torch.device) -> tuple[float, float, float]:
    """Clipped-surrogate PPO updates over one rollout."""
    n = len(states)
    indices = np.arange(n)
    states_t = torch.from_numpy(np.asarray(states, dtype=np.float32)).to(device)
    actions_t = torch.from_numpy(np.asarray(actions, dtype=np.int64)).to(device)
    log_probs_old_t = torch.tensor(log_probs_old, dtype=torch.float32, device=device)
    advantages_t = torch.from_numpy(np.asarray(advantages, dtype=np.float32)).to(device)
    returns_t = torch.from_numpy(np.asarray(returns, dtype=np.float32)).to(device)
    advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

    total_policy_loss = total_value_loss = total_entropy = 0.0
    num_updates = 0

    for _ in range(cfg.ppo_epochs):
        np.random.shuffle(indices)
        for start in range(0, n, cfg.mini_batch_size):
            mb_idx = indices[start:start + cfg.mini_batch_size]
            dist = policy.get_dist(states_t[mb_idx])
            new_log_prob = dist.log_prob(actions_t[mb_idx])
            entropy = dist.entropy().mean()

            ratio = (new_log_prob - log_probs_old_t[mb_idx]).exp()
            mb_adv = advantages_t[mb_idx]
            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * mb_adv
            policy_loss = -torch.min(surr1, surr2).mean()

            value_loss = nn.functional.mse_loss(value_net(states_t[mb_idx]), returns_t[mb_idx])
            loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(policy.parameters()) + list(value_net.parameters()), cfg.max_grad_norm
            )
            optimizer.step()

            total_policy_loss += float(policy_loss.item())
            total_value_loss += float(value_loss.item())
            total_entropy += float(entropy.item())
            num_updates += 1

    return (total_policy_loss / num_updates,
            total_value_loss / num_updates,
            total_entropy / num_updates)


def train_ppo(cfg: RLConfig, train_episodes: Sequence[Episode],
              eval_episodes: Sequence[Episode]) -> float:
    """Train the PPO actor-critic agent and return the best eval accuracy."""
    device = resolve_device(cfg.device)
    seed_everything(cfg.seed)

    save_path = output_dir(cfg) / "ppo_best.pth"
    env = LaneChangeEnv(train_episodes, seed=cfg.seed)
    policy = PolicyNet(env.state_dim, env.n_actions, cfg.hidden_dim).to(device)
    value_net = ValueNet(env.state_dim, cfg.hidden_dim).to(device)
    optimizer = optim.Adam(list(policy.parameters()) + list(value_net.parameters()), lr=cfg.lr)

    best_acc = 0.0
    history: dict[str, list[float]] = {"policy_loss": [], "value_loss": [], "entropy": [], "eval_acc": []}
    logger.info("training ppo on %d episodes (eval on %d held-out episodes)",
                len(train_episodes), len(eval_episodes))
    for iteration in range(1, cfg.num_iterations + 1):
        states, actions, log_probs_old, rewards, dones, values, last_value = \
            collect_rollout(env, policy, value_net, cfg.rollout_steps, device)
        advantages, returns = compute_gae(rewards, dones, values, last_value, cfg.gamma, cfg.gae_lambda)
        policy_loss, value_loss, entropy = ppo_update(
            policy, value_net, optimizer, cfg, states, actions, log_probs_old,
            advantages, returns, device,
        )

        if iteration % cfg.ppo_eval_every == 0:
            metrics = evaluate_policy(policy, eval_episodes, cfg.n_eval, device)
            history["policy_loss"].append(policy_loss)
            history["value_loss"].append(value_loss)
            history["entropy"].append(entropy)
            history["eval_acc"].append(metrics.accuracy)
            logger.info("iter %4d | policy_loss %.4f | value_loss %.4f | entropy %.4f | eval_acc %.4f",
                        iteration, policy_loss, value_loss, entropy, metrics.accuracy)
            if metrics.accuracy > best_acc:
                best_acc = metrics.accuracy
                save_state_dict(policy.state_dict(), save_path)
                logger.info("saved best policy (acc=%.4f) -> %s", best_acc, save_path)

    if not save_path.exists():
        save_state_dict(policy.state_dict(), save_path)
        logger.info("no eval improved yet; saved final policy -> %s", save_path)
    _finish_run(cfg, history, save_path)
    logger.info("ppo training complete. Best eval accuracy: %.4f", best_acc)
    return best_acc


def _finish_run(cfg: RLConfig, history: dict[str, list[float]], checkpoint: Path) -> None:
    """Persist training curves and the raw history next to the checkpoint."""
    if not any(history.values()):
        return
    plot_path = checkpoint.with_name("plots") / f"{cfg.algo}_training.png"
    plot_history(history, plot_path, title=f"{cfg.algo} training history")
    history_path = checkpoint.with_name("plots") / f"{cfg.algo}_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    logger.info("training curves: %s", plot_path)