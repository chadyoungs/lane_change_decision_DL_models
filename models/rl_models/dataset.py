"""Episode loading for the RL agents, reading Feature-A from the scene library.

An episode is ``(state_sequence, label)`` where ``state_sequence`` is a
``(T, 16)`` float32 array of Feature-A frames and ``label`` is 0/1/2.
Train/test episodes come from disjoint recordings (see ``features.splits``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from features.dataset import hydrate, load_scene_records
from features.splits import partition_scenes
from features.scene import TimeSeriesScene
from models.rl_models.env import Episode


def episodes_from_scenes(scenes: Sequence[TimeSeriesScene]) -> list[tuple[np.ndarray, int]]:
    """Convert hydrated scenes to ``(feature_a, label)`` episodes."""
    return [
        (np.asarray(scene.feature_a, dtype=np.float32), int(scene.label))
        for scene in scenes
        if scene.feature_a is not None and scene.feature_a.ndim == 2 and scene.feature_a.shape[0] > 0
    ]


def load_episodes(db_path: str | Path, features_dir: str | Path, *,
                  recordings: Iterable[int] | None = None,
                  max_episodes: int = 0) -> list[tuple[np.ndarray, int]]:
    """Load episodes from the scene library (optionally filtered by recording)."""
    records = load_scene_records(db_path, features_dir, recordings=recordings)
    if max_episodes:
        records = records[:max_episodes]
    hydrate(records, features_dir, keys=("feature_a",))
    episodes = episodes_from_scenes(records)
    if not episodes:
        raise FileNotFoundError(
            f"No Feature-A scenes found in {db_path}. Run `python run.py build-scenes` first."
        )
    return episodes


def load_episode_split(db_path: str | Path, features_dir: str | Path, *,
                       test_ratio: float = 0.2, seed: int = 0,
                       max_episodes: int = 0) -> tuple[list[tuple[np.ndarray, int]],
                                                         list[tuple[np.ndarray, int]]]:
    """Return recording-grouped ``(train_episodes, test_episodes)``."""
    records = load_scene_records(db_path, features_dir)
    train_rec, test_rec = partition_scenes(records, test_ratio=test_ratio, seed=seed)
    if max_episodes:
        train_rec, test_rec = train_rec[:max_episodes], test_rec[:max_episodes]
    hydrate(train_rec, features_dir, keys=("feature_a",))
    hydrate(test_rec, features_dir, keys=("feature_a",))
    train_ep = episodes_from_scenes(train_rec)
    test_ep = episodes_from_scenes(test_rec)
    if not train_ep or not test_ep:
        raise FileNotFoundError(
            f"Not enough Feature-A scenes in {db_path} for a recording split. "
            "Run `python run.py build-scenes` first."
        )
    return train_ep, test_ep