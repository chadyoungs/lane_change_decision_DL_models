"""Dataset loading for the RNN lane-change model.

Reads Feature-A sequences from the shared scene library (SceneDB + per-scene
Parquet partitions) and exposes ``(seq_len, 16)`` float tensors with labels
{0: keep, 1: left lane change, 2: right lane change}.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from features.dataset import SceneFeatureDataset
from features.scene import TimeSeriesScene

DEFAULT_SEQ_LEN = 50
FEATURE_A_DIM = 16


class SequenceDataset(SceneFeatureDataset):
    """Feature-A sequences ``(T, 16)`` with integer labels 0/1/2."""

    def __init__(self, scenes: Sequence[TimeSeriesScene], seq_len: int = DEFAULT_SEQ_LEN) -> None:
        usable = [
            scene for scene in scenes
            if scene.feature_a is not None and scene.feature_a.shape[0] == seq_len
        ]
        super().__init__(usable)
        self.seq_len = seq_len

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        scene = self.scenes[index]
        array = np.asarray(scene.feature_a, dtype=np.float32)
        return torch.from_numpy(array), int(scene.label)