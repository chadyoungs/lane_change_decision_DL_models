#!/usr/bin/env python3
"""One-off migration: per-scene ``.npz`` feature files -> recording Parquet partitions.

Reads every scene's metadata from ``scenes.db``, loads its arrays from the old
``<features_dir>/<scene_id>.npz`` file, writes one Parquet partition per
recording and updates the ``feature_file`` column to the partition path.

Idempotent: scenes whose ``feature_file`` already points at a partition are
skipped, so it can be re-run after an interruption.

Usage
-----
    python scripts/migrate_npz_to_parquet.py \
        --db output/scenes/scenes.db --features-dir output/scenes/features
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from features import parquet_store  # noqa: E402
from features.scene import SceneDB  # noqa: E402


def migrate(db_path: Path, features_dir: Path, delete_npz: bool = False) -> int:
    scenes = []
    with SceneDB(db_path, features_dir) as db:
        scenes = db.load_scenes(lazy=True)

    by_recording: dict[int, list] = {}
    for scene in scenes:
        if scene.feature_file.endswith(".npz"):
            by_recording.setdefault(scene.recording_id, []).append(scene)

    if not by_recording:
        print("nothing to migrate (no scenes point at .npz files)")
        return 0

    migrated = 0
    for rec_id, group in sorted(by_recording.items()):
        for scene in group:
            npz_path = features_dir / scene.feature_file
            if not npz_path.exists():
                print(f"  [warn] missing {npz_path}, skipped {scene.scene_id}")
                continue
            with np.load(npz_path, allow_pickle=False) as data:
                for key in parquet_store.ALL_KEYS:
                    if key in data:
                        setattr(scene, key, data[key])
            migrated += 1

        usable = [s for s in group if s.feature_a is not None or s.has_dop]
        if not usable:
            continue
        path = parquet_store.write_recording(usable, features_dir, rec_id)
        rel = str(path.relative_to(features_dir))
        with sqlite3.connect(db_path) as conn:
            conn.executemany(
                "UPDATE scenes SET feature_file = ? WHERE scene_id = ?",
                [(rel, s.scene_id) for s in usable],
            )
        print(f"recording {rec_id:02d}: {len(usable)} scenes -> {path}")

    if delete_npz:
        for rec_id, group in by_recording.items():
            for scene in group:
                npz_path = features_dir / scene.feature_file
                if npz_path.exists():
                    npz_path.unlink()
        print("removed old .npz files")
    print(f"migrated {migrated} scenes")
    return migrated


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate per-scene .npz features to Parquet partitions")
    parser.add_argument("--db", default="output/scenes/scenes.db")
    parser.add_argument("--features-dir", default="output/scenes/features")
    parser.add_argument("--delete-npz", action="store_true", help="delete the old .npz files after migration")
    args = parser.parse_args()
    migrate(Path(args.db), Path(args.features_dir), delete_npz=args.delete_npz)


if __name__ == "__main__":
    main()