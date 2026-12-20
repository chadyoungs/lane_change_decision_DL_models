"""All neural-network modules for the RL agents, kept in one place.

Because DQN and Double DQN share the same :class:`QNetwork`, and Dueling / PPO
are architecture variants of the same ideas, spreading the networks across
per-algorithm sub-packages caused duplication and inconsistency.  Centralising
them here means ``--algo`` selects both the network and the update rule from a
single source of truth.

Networks
--------
* :class:`QNetwork`        — plain DQN / Double DQN value network.
* :class:`DuelingQNetwork` — value + advantage streams (Dueling DQN).
* :class:`PolicyNet`       — stochastic actor (PPO).
* :class:`ValueNet`        — state-value critic (PPO).
"""

import torch
import torch.nn as nn
from torch.distributions import Categorical


class QNetwork(nn.Module):
    """Fully-connected Q-network used by DQN and Double DQN.

    Parameters
    ----------
    state_dim  : int   Input feature dimension (16 for Feature-A).
    n_actions  : int   Number of discrete actions (3: LK / LLC / RLC).
    hidden_dim : int   Width of each hidden layer.
    """

    def __init__(self, state_dim: int = 16, n_actions: int = 3, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class DuelingQNetwork(nn.Module):
    """Dueling Q-network: value stream V(s) + advantage stream A(s, a).

    Combined as ``Q(s, a) = V(s) + A(s, a) − mean_a A(s, a)``.
    """

    def __init__(self, state_dim: int = 16, n_actions: int = 3, hidden_dim: int = 128):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, n_actions),
        )

    def forward(self, x):
        feat = self.feature(x)
        value = self.value_stream(feat)               # (B, 1)
        advantage = self.advantage_stream(feat)       # (B, n_actions)
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
        return q_values


class PolicyNet(nn.Module):
    """Stochastic policy (actor) that outputs action logits (PPO)."""

    def __init__(self, state_dim: int = 16, n_actions: int = 3, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x):
        """Return action logits."""
        return self.net(x)

    def get_dist(self, x):
        """Return a Categorical distribution over actions."""
        return Categorical(logits=self.forward(x))

    def act(self, x):
        """Sample an action and return (action, log_prob)."""
        dist = self.get_dist(x)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob


class ValueNet(nn.Module):
    """State-value function (critic) for PPO."""

    def __init__(self, state_dim: int = 16, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)
