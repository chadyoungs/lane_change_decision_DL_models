"""CN_FC — the DOP (driving operational picture) CNN for lane-change decision.

Architecture is kept identical to the original implementation so existing
checkpoints remain loadable:
``ego_dop (1, 7, 8)`` and ``sur_dop (7, 7, 8)`` are encoded by two conv stacks
(16 and 64 flattened features), concatenated with the 10-dim ``ego_vector``
(90 total) and passed through the fully-connected head to 3 logits.
"""

from __future__ import annotations

import torch
import torch.nn as nn

NUM_CLASSES = 3


class CN_FC(nn.Module):
    """DOP CNN producing 3 class logits (keep / left / right)."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.conv_surround = nn.Sequential(
            nn.Conv2d(7, 16, 4),
            nn.Conv2d(16, 32, 4),
            nn.Flatten(),
        )
        self.conv_ego = nn.Sequential(
            nn.Conv2d(1, 16, 4),
            nn.Conv2d(16, 8, 4),
            nn.Flatten(),
        )
        self.fc = nn.Sequential(
            nn.Linear(90, 50),
            nn.Linear(50, 128),
            nn.Linear(128, 32),
            nn.Linear(32, 16),
            nn.Linear(16, num_classes),
        )

    def forward(self, ego_dop: torch.Tensor, sur_dop: torch.Tensor,
                ego_vector: torch.Tensor) -> torch.Tensor:
        ego_out = self.conv_ego(ego_dop)
        sur_out = self.conv_surround(sur_dop)
        fused = torch.cat([ego_out, sur_out, ego_vector], dim=1)
        return self.fc(fused)