"""Apply Stage-C automatic labels to every scene in a SceneDB and persist them.

Usage
-----
    python -m metadata.apply_labels --db output/scenes/scenes.db \
        --features-dir output/scenes/features
"""

from __future__ import annotations

import argparse
from pathlib import Path

from features.dataset import hydrate, load_scene_records
from features.scene import SceneDB
from metadata.labeler import label_scene
from training.engine import get_logger

logger = get_logger("metadata.apply_labels")


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply automatic fine-grained labels to all scenes")
    parser.add_argument("--db", default="output/scenes/scenes.db", help="SQLite scene database path")
    parser.add_argument("--features-dir", default="output/scenes/features", help="Parquet feature partitions root dir")
    args = parser.parse_args()

    # Stage-C rules only need feature_a; hydrate in one pass (one read per recording partition).
    scenes = load_scene_records(args.db, args.features_dir)
    hydrate(scenes, Path(args.features_dir), keys=("feature_a",))
    with SceneDB(args.db, args.features_dir) as db:
        for scene in scenes:
            db.update_tags(scene.scene_id, label_scene(scene))
    logger.info("labelled %d scenes in %s", len(scenes), args.db)


if __name__ == "__main__":
    main()