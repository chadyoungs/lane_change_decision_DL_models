"""Recording-grouped train/test splitting.

Scenes from the same highD recording are highly correlated (same road, same
traffic flow), so a random scene-level split leaks information.  Every model
therefore splits by ``recording_id`` instead: no recording appears in both
sides of the split.  The split is deterministic for a given seed.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable, Sequence, TypeVar

from features.dataset import hydrate, load_scene_records
from features.scene import TimeSeriesScene

T = TypeVar("T")


def split_recordings(recording_ids: Iterable[int], test_ratio: float = 0.2,
                     seed: int = 0) -> tuple[list[int], list[int]]:
    """Split recording ids into disjoint ``(train, test)`` lists."""
    if not 0.0 < test_ratio < 1.0:
        raise ValueError(f"test_ratio must be in (0, 1), got {test_ratio}")
    ids = sorted(set(int(i) for i in recording_ids))
    if len(ids) < 2:
        raise ValueError(f"Need at least 2 recordings to split, got {ids}")
    shuffled = list(ids)
    random.Random(seed).shuffle(shuffled)
    n_test = max(1, min(len(ids) - 1, round(len(ids) * test_ratio)))
    return sorted(shuffled[:-n_test]), sorted(shuffled[-n_test:])


def partition_scenes(scenes: Sequence[T], test_ratio: float = 0.2, seed: int = 0,
                     recording_of=lambda scene: scene.recording_id) -> tuple[list[T], list[T]]:
    """Partition scenes into train/test by their recording id."""
    train_ids, test_ids = split_recordings({recording_of(s) for s in scenes}, test_ratio, seed)
    train_set, test_set = set(train_ids), set(test_ids)
    train = [s for s in scenes if recording_of(s) in train_set]
    test = [s for s in scenes if recording_of(s) in test_set]
    return train, test


def prepare_split(db_path: str | Path, features_dir: str | Path, *,
                  kinds: Iterable[str] | None = ("lane_change", "lane_keep"),
                  test_ratio: float = 0.2, seed: int = 0,
                  keys: Sequence[str] | None = None,
                  recordings: Iterable[int] | None = None,
                  max_scenes: int | None = None) -> tuple[list[TimeSeriesScene], list[TimeSeriesScene]]:
    """Load a recording-grouped train/test split with only the needed arrays hydrated.

    ``max_scenes`` caps *each* side independently (smoke tests) while keeping the
    split itself leak-free.
    """
    records = load_scene_records(db_path, features_dir, kinds=kinds, recordings=recordings)
    train_rec, test_rec = partition_scenes(records, test_ratio=test_ratio, seed=seed)
    if max_scenes is not None:
        train_rec, test_rec = train_rec[:max_scenes], test_rec[:max_scenes]
    return (hydrate(train_rec, features_dir, keys=keys),
            hydrate(test_rec, features_dir, keys=keys))