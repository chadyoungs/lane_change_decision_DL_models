"""Unified time-series scene model: SQLite metadata DB + Parquet feature store.

Stage B normalises the feature pipeline: every lane-change / lane-keep event in
highD becomes one :class:`TimeSeriesScene` carrying a stable identity
(``scene_id`` = ``{recording}_{vehicle}_{start_frame}``) and *dual-track*
features:

* ``feature_a``  — the 16-dim Feature-A sequence (used by RNN / RL),
* ``ego_dop`` / ``sur_dop`` / ``ego_vector`` — the CNN-FC driving-operational
  picture features (used by the DOP model).

Persistence design
------------------
* A **SQLite database** stores the *selected* scalar metadata — ``scene_id``,
  recording / vehicle ids, kind, direction, label, ``start_frame`` /
  ``end_frame``, presence flags, the Parquet partition path and Stage-C tags.
  It is lightweight, queryable and the natural home for labelling.
* The (potentially large) dual-track feature arrays are written to a
  **recording-partitioned Parquet dataset** by :mod:`features.parquet_store`
  (``<features_dir>/recording_id=<id>/part-0.parquet``) and referenced from the
  DB row.  One partition per recording keeps rebuilds incremental and lets a
  training split read its arrays with one columnar scan.

Use :class:`SceneDB` to persist/load a collection, :meth:`SceneDB.to_dataframe`
for pandas-based analysis, and :func:`load_features` to hydrate feature arrays
for a scene that was loaded lazily.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from features import parquet_store

SceneKind = Literal["lane_change", "lane_keep"]

# Label encoding shared with the models: 0 = keep, 1 = left change, 2 = right change.
KEEP = 0
LEFT = 1
RIGHT = 2

_FEATURE_KEYS = ("feature_a", "ego_dop", "sur_dop", "ego_vector")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS scenes (
    scene_id      TEXT PRIMARY KEY,
    recording_id  INTEGER NOT NULL,
    vehicle_id    INTEGER NOT NULL,
    kind          TEXT    NOT NULL,
    direction     INTEGER NOT NULL,
    label         INTEGER NOT NULL,
    start_frame   INTEGER NOT NULL,
    end_frame     INTEGER NOT NULL,
    n_frames      INTEGER NOT NULL,
    has_feature_a INTEGER NOT NULL,
    has_dop       INTEGER NOT NULL,
    feature_file  TEXT,
    tags          TEXT
);
"""


@dataclass
class TimeSeriesScene:
    """A single time-series driving scene (lane keep or lane change)."""

    scene_id: str
    recording_id: int
    vehicle_id: int
    kind: SceneKind
    direction: int
    label: int
    start_frame: int
    end_frame: int
    feature_a: np.ndarray | None = None
    ego_dop: np.ndarray | None = None
    sur_dop: np.ndarray | None = None
    ego_vector: np.ndarray | None = None
    feature_file: str = ""
    tags: dict[str, Any] = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        return int(self.end_frame - self.start_frame + 1)

    @property
    def has_feature_a(self) -> bool:
        return self.feature_a is not None

    @property
    def has_dop(self) -> bool:
        return any(x is not None for x in (self.ego_dop, self.sur_dop, self.ego_vector))

    # ------------------------------------------------------------------
    # meta row (what goes into the SQLite DB)
    # ------------------------------------------------------------------

    def to_meta_row(self) -> dict:
        """Scalar metadata row for the SQLite ``scenes`` table."""
        return {
            "scene_id": self.scene_id,
            "recording_id": int(self.recording_id),
            "vehicle_id": int(self.vehicle_id),
            "kind": self.kind,
            "direction": int(self.direction),
            "label": int(self.label),
            "start_frame": int(self.start_frame),
            "end_frame": int(self.end_frame),
            "n_frames": self.n_frames,
            "has_feature_a": int(self.has_feature_a),
            "has_dop": int(self.has_dop),
            "feature_file": self.feature_file,
            "tags": json.dumps(self.tags, ensure_ascii=False),
        }

    @classmethod
    def from_meta_row(cls, row: dict) -> "TimeSeriesScene":
        """Rebuild a scene from a DB row; feature arrays are not loaded here."""
        tags = json.loads(row["tags"]) if row.get("tags") else {}
        return cls(
            scene_id=row["scene_id"],
            recording_id=int(row["recording_id"]),
            vehicle_id=int(row["vehicle_id"]),
            kind=row["kind"],
            direction=int(row["direction"]),
            label=int(row["label"]),
            start_frame=int(row["start_frame"]),
            end_frame=int(row["end_frame"]),
            feature_file=row.get("feature_file") or "",
            tags=tags,
        )


# ---------------------------------------------------------------------------
# feature persistence (Parquet partitions)
# ---------------------------------------------------------------------------

def save_features(scene: TimeSeriesScene, features_dir: str | Path) -> str:
    """Persist one scene's feature arrays into its recording's Parquet partition.

    Returns the partition path relative to ``features_dir`` and stores it on the
    scene.  Prefer :meth:`SceneDB.save_scenes` for batches (it groups by
    recording so each partition is rewritten once).
    """
    path = parquet_store.write_recording([scene], features_dir, int(scene.recording_id))
    scene.feature_file = str(path.relative_to(Path(features_dir)))
    return scene.feature_file


def load_features(scene: TimeSeriesScene, features_dir: str | Path,
                  keys: tuple[str, ...] | None = None) -> TimeSeriesScene:
    """Hydrate one lazy-loaded scene's feature arrays from the Parquet store."""
    arrays = parquet_store.read_scene(features_dir, scene.recording_id, scene.scene_id, keys)
    for key, value in arrays.items():
        setattr(scene, key, value)
    return scene


# ---------------------------------------------------------------------------
# SQLite scene database
# ---------------------------------------------------------------------------

class SceneDB:
    """SQLite-backed store of scene metadata; arrays live in Parquet partitions."""

    def __init__(self, db_path: str | Path, features_dir: str | Path | None = None):
        self.db_path = Path(db_path)
        self.features_dir = Path(features_dir) if features_dir else None
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute(_SCHEMA)
        self._conn.commit()

    # ------------------------------------------------------------------
    # write
    # ------------------------------------------------------------------

    def save_scenes(self, scenes: list[TimeSeriesScene],
                    features_dir: str | Path | None = None) -> None:
        """Persist scenes: write Parquet partitions (per recording) and upsert rows."""
        feat_dir = Path(features_dir) if features_dir else self.features_dir
        if feat_dir is None:
            raise ValueError("features_dir is required to persist feature files")

        by_recording: dict[int, list[TimeSeriesScene]] = {}
        for scene in scenes:
            by_recording.setdefault(int(scene.recording_id), []).append(scene)

        rows = []
        for rec_id, group in sorted(by_recording.items()):
            path = parquet_store.write_recording(group, feat_dir, rec_id)
            rel = str(path.relative_to(feat_dir))
            for scene in group:
                scene.feature_file = rel
                rows.append(scene.to_meta_row())

        sql = (
            "INSERT OR REPLACE INTO scenes ("
            "scene_id, recording_id, vehicle_id, kind, direction, label, "
            "start_frame, end_frame, n_frames, has_feature_a, has_dop, "
            "feature_file, tags) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)"
        )
        self._conn.executemany(sql, [tuple(r.values()) for r in rows])
        self._conn.commit()

    # ------------------------------------------------------------------
    # read
    # ------------------------------------------------------------------

    def load_scenes(self, lazy: bool = True) -> list[TimeSeriesScene]:
        """Load all scenes from the DB (lazy by default: arrays not hydrated)."""
        cursor = self._conn.execute(
            "SELECT scene_id, recording_id, vehicle_id, kind, direction, label, "
            "start_frame, end_frame, n_frames, has_feature_a, has_dop, "
            "feature_file, tags FROM scenes"
        )
        cols = [d[0] for d in cursor.description]
        scenes = [TimeSeriesScene.from_meta_row(dict(zip(cols, r))) for r in cursor.fetchall()]
        if not lazy:
            for scene in scenes:
                load_features(scene, self._features_dir_required())
        return scenes

    def to_dataframe(self) -> pd.DataFrame:
        """Return the metadata table as a pandas DataFrame (no feature arrays)."""
        return pd.read_sql_query(
            "SELECT scene_id, recording_id, vehicle_id, kind, direction, label, "
            "start_frame, end_frame, n_frames, has_feature_a, has_dop, feature_file, tags "
            "FROM scenes",
            self._conn,
        )

    def query(self, where: str = "", params: tuple = ()) -> pd.DataFrame:
        """Run a filtered query on the metadata table."""
        sql = "SELECT * FROM scenes"
        if where:
            sql += f" WHERE {where}"
        return pd.read_sql_query(sql, self._conn, params=params)

    def update_tags(self, scene_id: str, tags: dict[str, Any]) -> None:
        """Persist a scene's labelling tags (Stage-C) into the ``tags`` column."""
        self._conn.execute(
            "UPDATE scenes SET tags = ? WHERE scene_id = ?",
            (json.dumps(tags, ensure_ascii=False), scene_id),
        )
        self._conn.commit()

    def count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM scenes").fetchone()[0])

    def close(self) -> None:
        self._conn.close()

    def _features_dir_required(self) -> Path:
        if self.features_dir is None:
            raise ValueError("features_dir was not provided; cannot load feature arrays")
        return self.features_dir

    def __enter__(self) -> "SceneDB":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def as_dict(scene: TimeSeriesScene) -> dict[str, Any]:
    """Dataclass -> dict with array fields kept as numpy arrays."""
    return asdict(scene)