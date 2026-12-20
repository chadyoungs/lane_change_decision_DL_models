"""Feature extraction layer for the highD lane-change decision project.

Public modules
--------------
* ``raw_data_reading``  — read highD csv files into dicts.
* ``utils.lane``        — lane geometry helpers for one recording.
* ``utils.feature``     — per-frame Feature-A / DOP feature construction.
* ``scene``             — TimeSeriesScene, SceneDB (SQLite metadata + Parquet partitions).
* ``dataset``           — shared dataset base + scene loading helpers.
* ``splits``            — recording-grouped train/test split.
* ``build_scenes``      — CLI: raw highD -> SceneDB.
"""

from features.dataset import SceneFeatureDataset, hydrate, load_scene_records, load_scenes
from features.scene import KEEP, LEFT, RIGHT, SceneDB, TimeSeriesScene
from features.splits import partition_scenes, split_recordings

__all__ = [
    "KEEP",
    "LEFT",
    "RIGHT",
    "SceneDB",
    "SceneFeatureDataset",
    "TimeSeriesScene",
    "hydrate",
    "load_scene_records",
    "load_scenes",
    "partition_scenes",
    "split_recordings",
]