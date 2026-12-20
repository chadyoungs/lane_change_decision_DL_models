"""Dataset loading for the DOP CNN model.

Reads the DOP feature triple from the shared scene library (SceneDB + per-scene
Parquet partitions): ``ego_dop (1, 7, 8)``, ``sur_dop (7, 7, 8)`` and
``ego_vector (10,)`` with the integer lane-change label.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from features.dataset import SceneFeatureDataset
from features.scene import TimeSeriesScene

DOP_KEYS = ("ego_dop", "sur_dop", "ego_vector")


class DopDataset(SceneFeatureDataset):
    """CNN samples: ``(ego_dop, sur_dop, ego_vector, label)``."""

    def __init__(self, scenes: Sequence[TimeSeriesScene]) -> None:
        usable = [
            scene for scene in scenes
            if scene.ego_dop is not None
            and scene.sur_dop is not None
            and scene.ego_vector is not None
        ]
        super().__init__(usable)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        scene = self.scenes[index]
        ego_dop = np.asarray(scene.ego_dop, dtype=np.float32)               # (1, 7, 8)
        sur_dop = np.asarray(scene.sur_dop, dtype=np.float32)               # (7, 7, 8)
        ego_vector = np.asarray(scene.ego_vector, dtype=np.float32)         # (10,)
        return (torch.from_numpy(ego_dop), torch.from_numpy(sur_dop),
                torch.from_numpy(ego_vector), int(scene.label))