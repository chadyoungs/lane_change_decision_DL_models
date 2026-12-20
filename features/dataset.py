"""Shared dataset layer: load scenes from SceneDB (angles metadata) + Parquet features.

All three model families read the *same* scene library — SQLite metadata plus
recording-partitioned Parquet feature partitions:

* RNN  -> ``feature_a``           (T, 16) time series
* CNN  -> ``ego_dop`` / ``sur_dop`` / ``ego_vector``
* RL   -> ``feature_a``           (episodes for the offline environment)

Typical flow (same in every ``train.py``)::

    records = load_scene_records(db_path, features_dir, kinds=("lane_change", "lane_keep"))
    train_rec, test_rec = partition_scenes(records, test_ratio, seed)   # by recording id
    train_scenes = hydrate(train_rec[:max_scenes], features_dir, keys=("feature_a",))
    test_scenes  = hydrate(test_rec[:max_scenes], features_dir, keys=("feature_a",))

Hydration reads each recording's Parquet partition once (a handful of columnar
scans per split instead of thousands of per-scene file opens).

Model packages subclass :class:`SceneFeatureDataset` and only implement
``__getitem__``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

from torch.utils.data import Dataset

from features import parquet_store
from features.scene import SceneDB, TimeSeriesScene

ALL_FEATURE_KEYS = ("feature_a", "ego_dop", "sur_dop", "ego_vector")


def load_scene_records(db_path: str | Path, features_dir: str | Path, *,
                       kinds: Iterable[str] | None = None,
                       recordings: Iterable[int] | None = None) -> list[TimeSeriesScene]:
    """Read scene metadata from the DB (fast, feature arrays are NOT loaded yet)."""
    kinds_set = set(kinds) if kinds else None
    rec_set = set(recordings) if recordings else None
    with SceneDB(db_path, features_dir) as db:
        scenes = db.load_scenes(lazy=True)
    return [
        scene for scene in scenes
        if (kinds_set is None or scene.kind in kinds_set)
        and (rec_set is None or scene.recording_id in rec_set)
    ]


def hydrate(scenes: Sequence[TimeSeriesScene], features_dir: str | Path, *,
            keys: Sequence[str] | None = None) -> list[TimeSeriesScene]:
    """Load the requested arrays from the Parquet partitions into memory.

    Scenes are grouped by ``recording_id`` so each partition (``part-0.parquet``)
    is read exactly once, and only the requested columns are decoded.
    """
    wanted = tuple(keys) if keys else ALL_FEATURE_KEYS
    by_recording: dict[int, list[TimeSeriesScene]] = {}
    for scene in scenes:
        by_recording.setdefault(int(scene.recording_id), []).append(scene)

    for rec_id, group in by_recording.items():
        arrays_by_scene = parquet_store.read_partition(features_dir, rec_id, wanted)
        for scene in group:
            for key, value in arrays_by_scene.get(scene.scene_id, {}).items():
                setattr(scene, key, value)
    return list(scenes)


def load_scenes(db_path: str | Path, features_dir: str | Path, *,
                kinds: Iterable[str] | None = None,
                recordings: Iterable[int] | None = None,
                max_scenes: int | None = None,
                keys: Sequence[str] | None = None) -> list[TimeSeriesScene]:
    """Convenience: records -> filter -> cap -> hydrate in one call."""
    scenes = load_scene_records(db_path, features_dir, kinds=kinds, recordings=recordings)
    if max_scenes is not None:
        scenes = scenes[:max_scenes]
    return hydrate(scenes, features_dir, keys=keys)


class SceneFeatureDataset(Dataset):
    """Base torch ``Dataset`` over hydrated :class:`TimeSeriesScene` objects."""

    def __init__(self, scenes: Sequence[TimeSeriesScene]) -> None:
        self.scenes = list(scenes)

    def __len__(self) -> int:
        return len(self.scenes)

    def __getitem__(self, index: int):
        raise NotImplementedError

    def recordings(self) -> set[int]:
        """Recording ids covered by this dataset (useful for split bookkeeping)."""
        return {scene.recording_id for scene in self.scenes}