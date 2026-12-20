"""Columnar feature store: one Parquet partition per highD recording.

Scene metadata (scene ids, frames, labels, tags) lives in SQLite (``SceneDB``);
the large feature arrays live here as Parquet:

    <features_dir>/recording_id=<id>/part-0.parquet

Each row is one scene; all array columns are flattened float32 lists whose
reshape rules are fixed by the feature family:

* ``feature_a``  — ``seq_len * 16`` floats -> ``(seq_len, 16)``
* ``ego_dop``    — 56 floats -> ``(1, 7, 8)``
* ``sur_dop``    — 392 floats -> ``(7, 7, 8)``
* ``ego_vector`` — 10 floats -> ``(10,)``

Why per-recording partitions: ``build_scenes`` already works recording by
recording, so a re-run only rewrites that recording's file, and training splits
(which are grouped by recording id) can read a whole side of the split with a
single columnar scan instead of opening thousands of tiny files.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from features.utils.feature import FEATURE_A_DIM

DOP_EGO_SHAPE = (1, 7, 8)
DOP_SUR_SHAPE = (7, 7, 8)
EGO_VECTOR_DIM = 10

ALL_KEYS = ("feature_a", "ego_dop", "sur_dop", "ego_vector")
_KEY_SHAPES: dict[str, tuple[int, ...]] = {
    "ego_dop": DOP_EGO_SHAPE,
    "sur_dop": DOP_SUR_SHAPE,
    "ego_vector": (EGO_VECTOR_DIM,),
}

_SCHEMA = pa.schema([
    pa.field("scene_id", pa.string(), nullable=False),
    pa.field("recording_id", pa.int32(), nullable=False),
    pa.field("kind", pa.string(), nullable=False),
    pa.field("label", pa.int8(), nullable=False),
    pa.field("seq_len", pa.int32(), nullable=False),
    pa.field("feature_a", pa.list_(pa.float32()), nullable=True),
    pa.field("ego_dop", pa.list_(pa.float32()), nullable=True),
    pa.field("sur_dop", pa.list_(pa.float32()), nullable=True),
    pa.field("ego_vector", pa.list_(pa.float32()), nullable=True),
])


def partition_path(features_dir: str | Path, recording_id: int) -> Path:
    """Path of the Parquet partition for one recording."""
    return Path(features_dir) / f"recording_id={int(recording_id)}" / "part-0.parquet"


def relative_partition_path(recording_id: int) -> str:
    """Partition path relative to ``features_dir`` (stored in the DB row)."""
    return f"recording_id={int(recording_id)}/part-0.parquet"


# --------------------------------------------------------------------------- #
# writing
# --------------------------------------------------------------------------- #

def _list_array(arrays: Sequence[np.ndarray | None]) -> pa.ListArray:
    """Build a ``list<float32>`` column from per-row arrays (``None`` -> null)."""
    lengths = np.zeros(len(arrays), dtype=np.int32)
    chunks: list[np.ndarray] = []
    valid = np.zeros(len(arrays), dtype=bool)
    for i, array in enumerate(arrays):
        if array is None:
            continue
        flat = np.asarray(array, dtype=np.float32).ravel()
        chunks.append(flat)
        lengths[i] = flat.size
        valid[i] = True
    values = np.concatenate(chunks).astype(np.float32, copy=False) if chunks else np.zeros(0, dtype=np.float32)
    offsets = np.concatenate([[0], np.cumsum(lengths, dtype=np.int32)]).astype(np.int32)
    list_array = pa.ListArray.from_arrays(pa.array(offsets, type=pa.int32()),
                                          pa.array(values, type=pa.float32()))
    if not valid.all():
        list_array = pa.array(list_array.to_pylist(), type=pa.list_(pa.float32()))
    return list_array


def _table_from_scenes(scenes: Sequence) -> pa.Table:
    return pa.table(
        {
            "scene_id": pa.array([s.scene_id for s in scenes], type=pa.string()),
            "recording_id": pa.array([int(s.recording_id) for s in scenes], type=pa.int32()),
            "kind": pa.array([s.kind for s in scenes], type=pa.string()),
            "label": pa.array([int(s.label) for s in scenes], type=pa.int8()),
            "seq_len": pa.array(
                [int(s.feature_a.shape[0]) if s.feature_a is not None else 0 for s in scenes],
                type=pa.int32(),
            ),
            "feature_a": _list_array([s.feature_a for s in scenes]),
            "ego_dop": _list_array([s.ego_dop for s in scenes]),
            "sur_dop": _list_array([s.sur_dop for s in scenes]),
            "ego_vector": _list_array([s.ego_vector for s in scenes]),
        },
        schema=_SCHEMA,
    )


def write_recording(scenes: Sequence, features_dir: str | Path, recording_id: int,
                    replace: bool = True) -> Path:
    """Write (or merge into) the Parquet partition for one recording.

    With ``replace=True`` scenes with the same ``scene_id`` overwrite old rows
    and other rows are kept, so re-running one recording is incremental.
    """
    if not scenes:
        return partition_path(features_dir, recording_id)
    path = partition_path(features_dir, recording_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_table = _table_from_scenes(scenes)

    if path.exists() and not replace:
        existing = pq.read_table(path, schema=_SCHEMA)
        new_ids = {s.scene_id for s in scenes}
        keep_mask = pa.compute.invert(pa.compute.is_in(existing.column("scene_id"), value_set=pa.array(list(new_ids))))
        table = pa.concat_tables([existing.filter(keep_mask), new_table])
    elif path.exists():
        existing = pq.read_table(path, schema=_SCHEMA)
        new_ids = {s.scene_id for s in scenes}
        keep_mask = pa.compute.invert(pa.compute.is_in(existing.column("scene_id"), value_set=pa.array(list(new_ids))))
        table = pa.concat_tables([existing.filter(keep_mask), new_table])
    else:
        table = new_table

    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)
    return path


def write_scenes(scenes: Sequence, features_dir: str | Path) -> list[Path]:
    """Write all scenes grouped by ``recording_id``; returns partition paths."""
    by_rec: dict[int, list] = {}
    for scene in scenes:
        by_rec.setdefault(int(scene.recording_id), []).append(scene)
    return [write_recording(group, features_dir, rec_id) for rec_id, group in sorted(by_rec.items())]


# --------------------------------------------------------------------------- #
# reading
# --------------------------------------------------------------------------- #

def read_partition(features_dir: str | Path, recording_id: int,
                   keys: Sequence[str] | None = None) -> dict[str, dict[str, np.ndarray]]:
    """Read one recording partition -> ``{scene_id: {key: array}}``."""
    path = partition_path(features_dir, recording_id)
    if not path.exists():
        return {}
    wanted = tuple(keys) if keys else ALL_KEYS
    columns = ["scene_id", "seq_len", *[k for k in wanted if k in ALL_KEYS]]
    table = pq.read_table(path, columns=columns)
    scene_ids = table.column("scene_id").to_pylist()
    seq_lens = table.column("seq_len").to_numpy(zero_copy_only=False)

    decoded: dict[str, list[np.ndarray | None]] = {}
    for key in wanted:
        if key not in table.column_names:
            continue
        arr = table.column(key).combine_chunks()
        offsets = arr.offsets.to_numpy(zero_copy_only=False)
        values = arr.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        nulls = arr.is_null().to_numpy(zero_copy_only=False)
        rows: list[np.ndarray | None] = []
        for i in range(len(scene_ids)):
            if nulls[i] or offsets[i + 1] <= offsets[i]:
                rows.append(None)
                continue
            flat = values[offsets[i]:offsets[i + 1]]
            if key == "feature_a":
                shape = (int(seq_lens[i]), FEATURE_A_DIM)
            else:
                shape = _KEY_SHAPES.get(key, (-1,))
            rows.append(np.array(flat, dtype=np.float32).reshape(shape))
        decoded[key] = rows

    out: dict[str, dict[str, np.ndarray]] = {}
    for i, scene_id in enumerate(scene_ids):
        out[scene_id] = {k: rows[i] for k, rows in decoded.items() if rows[i] is not None}
    return out


def read_scene(features_dir: str | Path, recording_id: int, scene_id: str,
               keys: Sequence[str] | None = None) -> dict[str, np.ndarray]:
    """Read the arrays of one scene (loads its recording partition)."""
    return read_partition(features_dir, recording_id, keys).get(scene_id, {})


def has_partition(features_dir: str | Path, recording_id: int) -> bool:
    return partition_path(features_dir, recording_id).exists()