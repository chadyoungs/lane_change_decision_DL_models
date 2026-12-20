"""Stage B: raw highD tracks -> dual-track TimeSeriesScene -> SceneDB.

For every lane-change / lane-keep event this script builds *both* feature
tracks on the same frames, so every downstream model reads one shared artifact:

* ``feature_a``  — 16-dim Feature-A sequence ``(T, 16)`` (RNN / RL),
* ``ego_dop`` / ``sur_dop`` / ``ego_vector`` — DOP features (CNN).

Persistence is handled by :class:`features.scene.SceneDB`: scalar metadata
(including start/end frames and labels) in SQLite, arrays in recording-partitioned
Parquet files (``features/parquet_store.py``).

Usage
-----
    python -m features.build_scenes                             # all 60 recordings
    python -m features.build_scenes --recordings 1 2 3
    python -m features.build_scenes --recordings 1 --limit 20   # smoke test
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np

from configs.settings import Settings, load_settings
from features.raw_data_reading import (
    FRAME,
    HEIGHT,
    LANE_ID,
    NUMBER_LANE_CHANGES,
    Y,
    read_tracks_csv,
    read_tracks_meta,
)
from features.scene import SceneDB, TimeSeriesScene
from features.utils.feature import Feature, time_series_process
from features.utils.lane import LaneInfo
from training.engine import get_logger

logger = get_logger("features.build_scenes")


# --------------------------------------------------------------------------- #
# per-frame feature helpers
# --------------------------------------------------------------------------- #

def _per_frame(laneinfo: LaneInfo, tracks_meta: dict, tracks: dict, vid: int,
               frame: int, lane: int) -> tuple[tuple, tuple, dict, tuple]:
    """Build Feature A, ego DOP, surrounding DOP and the ego vector for one frame."""
    feature = Feature(laneinfo, tracks_meta, tracks, vid, frame, lane)
    feature.construct_feature_A()
    feat_a = feature.ret

    feature = Feature(laneinfo, tracks_meta, tracks, vid, frame, lane)
    feature.construct_feature_B("ego_dop")
    ego = feature.ret

    feature = Feature(laneinfo, tracks_meta, tracks, vid, frame, lane)
    feature.construct_feature_B("sur_dop")
    sur = feature.ret

    feature = Feature(laneinfo, tracks_meta, tracks, vid, frame, lane)
    feature.construct_feature_B_vector()
    ego_vector = feature.ret
    return feat_a, ego, sur, ego_vector


# --------------------------------------------------------------------------- #
# event detection
# --------------------------------------------------------------------------- #

def _lanechange_frames(settings: Settings, laneinfo: LaneInfo, tracks: dict,
                       tracks_meta: dict, vid: int) -> list[tuple[int, int, int]]:
    """Detect lane-change events -> list of ``(start_idx, end_idx, direction)``."""
    last_boundary = 0
    events: list[tuple[int, int, int]] = []
    track = tracks[vid]
    for frame_num in range(1, len(track[FRAME])):
        if track[LANE_ID][frame_num] == track[LANE_ID][frame_num - 1]:
            continue
        original_lane = track[LANE_ID][frame_num - 1]
        new_lane = track[LANE_ID][frame_num]
        direction = LaneInfo._determine_change_direction(laneinfo.lane_num, original_lane, new_lane)

        starting_change = frame_num - 1
        while starting_change > last_boundary:
            if LaneInfo._detect_lane_change(
                laneinfo.lanes_info[original_lane], track[Y][starting_change],
                laneinfo.lane_width, tracks_meta[vid][HEIGHT],
            ):
                break
            starting_change -= 1

        if settings.features.frame_before_flag:
            starting_point = starting_change - settings.features.frame_taken - settings.features.frame_before
            ending_point = starting_change - settings.features.frame_before
        else:
            starting_point = starting_change - settings.features.frame_taken
            ending_point = starting_change
        if starting_point > last_boundary:
            events.append((starting_point, ending_point, direction))
        last_boundary = frame_num
    return events


def _scene_id(recording_id: int, vehicle_id: int, start: int) -> str:
    return f"{recording_id:02d}_{vehicle_id}_{start}"


# --------------------------------------------------------------------------- #
# scene builders (dual-track)
# --------------------------------------------------------------------------- #

def _build_scene(settings: Settings, rec_id: int, laneinfo: LaneInfo, tracks: dict,
                 tracks_meta: dict, vid: int, frames: range, *, kind: str,
                 label: int, start_frame: int, original_lane: int) -> TimeSeriesScene:
    feat_a, ego, sur = [], [], []
    ego_vector = None
    for frame in frames:
        fa, e, s, ev = _per_frame(laneinfo, tracks_meta, tracks, vid, frame, original_lane)
        feat_a.append(fa)
        ego.append(e)
        sur.append(s)
        ego_vector = ev

    log = logger
    scene = TimeSeriesScene(
        scene_id=_scene_id(rec_id, vid, start_frame),
        recording_id=rec_id,
        vehicle_id=vid,
        kind=kind,
        direction=label,
        label=label,
        start_frame=int(start_frame),
        end_frame=int(frames[-1]),
        feature_a=np.asarray(feat_a, dtype=np.float32),
        ego_dop=time_series_process(ego, "ego_dop"),
        sur_dop=time_series_process(sur, "sur_dop"),
        ego_vector=np.asarray(ego_vector, dtype=np.float32),
    )
    log.debug("built %s %s frames=%d", kind, scene.scene_id, len(frames))
    return scene


def _build_change_scene(settings: Settings, rec_id: int, laneinfo: LaneInfo, tracks: dict,
                        tracks_meta: dict, vid: int, start: int, end: int,
                        direction: int) -> TimeSeriesScene:
    return _build_scene(settings, rec_id, laneinfo, tracks, tracks_meta, vid,
                        range(start, end), kind="lane_change", label=int(direction),
                        start_frame=start, original_lane=int(tracks[vid][LANE_ID][start]))


def _build_keep_scene(settings: Settings, rec_id: int, laneinfo: LaneInfo, tracks: dict,
                      tracks_meta: dict, vid: int) -> TimeSeriesScene:
    frames = range(1, settings.features.frame_taken + 1)
    return _build_scene(settings, rec_id, laneinfo, tracks, tracks_meta, vid,
                        frames, kind="lane_keep", label=0, start_frame=1,
                        original_lane=int(tracks[vid][LANE_ID][0]))


# --------------------------------------------------------------------------- #
# per-recording orchestration
# --------------------------------------------------------------------------- #

def build_recording(settings: Settings, rec_id: int, max_change: int | None = None,
                    include_keep: bool = True, seed: int = 0) -> list[TimeSeriesScene]:
    data_dir = Path(settings.dataset.root) / "data"
    rec = f"{rec_id:02d}"
    tracks = read_tracks_csv(data_dir / f"{rec}_tracks.csv")
    tracks_meta = read_tracks_meta(data_dir / f"{rec}_tracksMeta.csv")
    laneinfo = LaneInfo(rec, str(settings.dataset.root))

    changing_ids = [k for k, m in tracks_meta.items() if m[NUMBER_LANE_CHANGES] > 0]
    keeping_ids = [k for k, m in tracks_meta.items() if m[NUMBER_LANE_CHANGES] == 0]

    scenes: list[TimeSeriesScene] = []
    change_count = 0
    for vid in changing_ids:
        try:
            for start, end, direction in _lanechange_frames(settings, laneinfo, tracks, tracks_meta, vid):
                if tracks[vid][LANE_ID][start] not in laneinfo.lanes_info:
                    continue
                scenes.append(_build_change_scene(settings, rec_id, laneinfo, tracks,
                                                  tracks_meta, vid, start, end, direction))
                change_count += 1
                if max_change is not None and change_count >= max_change:
                    return scenes
        except Exception as exc:  # noqa: BLE001 — one bad track must not kill the recording
            logger.debug("skip vehicle %s in recording %s: %s", vid, rec, exc)
            continue

    if include_keep and change_count > 0:
        n_keep = int(change_count * settings.features.lane_change_keep_ratio)
        rng = random.Random(seed)
        keep_sample = rng.sample(keeping_ids, n_keep) if n_keep <= len(keeping_ids) else keeping_ids
        for vid in keep_sample:
            try:
                scenes.append(_build_keep_scene(settings, rec_id, laneinfo, tracks, tracks_meta, vid))
            except Exception as exc:  # noqa: BLE001
                logger.debug("skip keep vehicle %s in recording %s: %s", vid, rec, exc)
                continue

    return scenes


def main() -> None:
    parser = argparse.ArgumentParser(description="Build dual-track TimeSeriesScene collection into SceneDB")
    parser.add_argument("--recordings", nargs="*", type=int, help="highD recording ids (default: all 1..60)")
    parser.add_argument("--limit", type=int, default=None, help="max lane-change scenes per recording (smoke test)")
    parser.add_argument("--no-lanekeep", action="store_true", help="skip lane-keep scenes")
    parser.add_argument("--db", default="output/scenes/scenes.db", help="SQLite database path")
    parser.add_argument("--features-dir", default="output/scenes/features", help="Parquet feature partitions root dir")
    args = parser.parse_args()

    settings = load_settings()
    recordings = args.recordings or list(range(1, 61))

    with SceneDB(args.db, args.features_dir) as db:
        for rec_id in recordings:
            scenes = build_recording(settings, rec_id, max_change=args.limit,
                                     include_keep=not args.no_lanekeep)
            db.save_scenes(scenes)
            logger.info("recording %02d: +%d scenes (db total %d)", rec_id, len(scenes), db.count())
    logger.info("done: %s", args.db)


if __name__ == "__main__":
    main()