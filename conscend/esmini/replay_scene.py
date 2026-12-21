"""End-to-end esmini offline replay driven by the SceneDB scene library.

Unlike ``extract_conscend.py`` (ConScenD/ALKS, which enforces a 120 km/h cap and
therefore produces almost nothing from highway data), this pipeline replays any
scene from our own library (``output/scenes/scenes.db``):

1. pick scenes from SceneDB (by recording / scene id / kind / limit);
2. build a single-scenario OpenSCENARIO (ego lane change / keep) + reuse the
   recording's OpenDRIVE road;
3. EsminiRunner replays it headlessly — **real esmini** if ``ESMINI_BIN`` /
   ``PATH`` finds one, otherwise a **dry-run** synthesises a replay so the
   capture/record pipeline is fully verifiable locally;
4. TrajectoryRecorder persists per-frame actor states to
   ``{out_root}/esmini/records/{scene_id}/``.

Usage
-----
    # dry-run (no esmini binary, e.g. macOS) — validates the whole pipeline
    python3 conscend/esmini/replay_scene.py --recording 1 --limit 3

    # real esmini (Linux/Windows)
    ESMINI_BIN=/path/to/esmini python3 conscend/esmini/replay_scene.py \
        --recording 1 --scene-id 01_11_112 --real
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))

from configs.settings import load_settings

DATASET_ROOT = str(load_settings().dataset.root)
from conscend.esmini.capture import TrajectoryRecorder
from conscend.esmini.esmini_runner import EsminiRunner, ReplayFrame
from conscend.scenario_extraction import ConScenDExtractor
from conscend.utils.osc_builder import OpenScenarioBuilder
from conscend.utils.scenario import ScenarioRecord
from features.raw_data_reading import FRAME, LANE_ID, X, X_VELOCITY, Y, read_recording_meta, read_tracks_csv


def _frame_index(frame_array: np.ndarray, target: int) -> int:
    """Index of ``target`` in the vehicle frame array, snapped to nearest if missing."""
    idx = np.argwhere(frame_array == target)
    if len(idx):
        return int(idx[0][0])
    return int(np.argmin(np.abs(frame_array - target)))


def _scene_to_scenario(scene, tracks, lane_id_map, lane_width, road_file, recording_id: str) -> ScenarioRecord:
    """Build a ScenarioRecord (for the OSC builder) from one SceneDB scene."""
    vid = scene.vehicle_id
    start_idx = _frame_index(tracks[vid][FRAME], scene.start_frame)
    end_idx = _frame_index(tracks[vid][FRAME], scene.end_frame)

    lane = int(tracks[vid][LANE_ID][start_idx])
    target_lane = lane + (1 if scene.direction == 1 else -1)
    ego_speed = float(tracks[vid][X_VELOCITY][start_idx])
    ego_x = float(tracks[vid][X][start_idx])
    ego_y = float(tracks[vid][Y][start_idx])
    duration = max((scene.end_frame - scene.start_frame) / 25.0, 1.0)

    direction_str = "left" if scene.direction == 1 else "right"
    if scene.kind == "lane_change":
        scenario_type = scene.tags.get("scene_type", "simple_lane_change") if scene.tags else "simple_lane_change"
    else:
        scenario_type = scene.tags.get("scene_type", "free_flow") if scene.tags else "free_flow"

    trajectory = []
    for i in range(start_idx, end_idx + 1):
        trajectory.append({
            "frame": int(tracks[vid][FRAME][i]),
            "x_m": float(tracks[vid][X][i]),
            "y_m": float(tracks[vid][Y][i]),
            "lane_id": int(tracks[vid][LANE_ID][i]),
            "openx_lane_id": lane_id_map.get(int(tracks[vid][LANE_ID][i]), int(tracks[vid][LANE_ID][i])),
            "speed_mps": float(tracks[vid][X_VELOCITY][i]),
            "lateral_velocity_mps": 0.0,
        })

    return ScenarioRecord(
        scenario_id=scene.scene_id,
        recording_id=recording_id,
        ego_vehicle_id=vid,
        scenario_type=scenario_type,
        start_frame=scene.start_frame,
        end_frame=scene.end_frame,
        event_frame=scene.start_frame,
        direction=direction_str,
        lane_id=lane,
        target_lane_id=target_lane,
        openx_lane_id=lane_id_map.get(lane, lane),
        openx_target_lane_id=lane_id_map.get(target_lane, target_lane),
        ego_speed_mps=ego_speed,
        ego_x_m=ego_x,
        ego_y_m=ego_y,
        thw_s=0.0,
        required_following_distance_m=0.0,
        peak_lateral_velocity_mps=0.0,
        longitudinal_acceleration_mps2=0.0,
        adjacent_vehicle_id=0,
        preceding_vehicle_id=0,
        lane_change_duration_s=duration,
        lane_width_m=lane_width,
        road_file=road_file,
        actors=[{"role": "ego_vehicle", "vehicle_id": vid}],
        trajectory=trajectory,
    )


def replay_recording(
    db_path: str,
    features_dir: str,
    recording_id: str,
    out_root: str,
    scene_ids: List[str] = (),
    kind: Optional[str] = None,
    limit: Optional[int] = None,
    force_real: bool = False,
    timestep: float = 0.04,
) -> List[dict]:
    from features.scene import SceneDB

    runner = EsminiRunner()
    if force_real and not runner.available:
        sys.exit("--real requested but no esmini binary found (set ESMINI_BIN or PATH).")
    mode = "REAL" if runner.available else "DRY-RUN"
    print(f"esmini mode: {mode}" + (f" ({runner.esmini_bin})" if runner.available else ""))

    # road (OpenDRIVE) for this recording
    recording_meta = read_recording_meta(os.path.join(DATASET_ROOT, "data", f"{recording_id}_recordingMeta.csv"))
    ext = ConScenDExtractor(output_root=out_root)
    lane_id_map, lane_width = ext._build_lane_mapping(recording_meta)
    road_dir = os.path.join(out_root, "roads")
    os.makedirs(road_dir, exist_ok=True)
    road_file = os.path.join(road_dir, f"{recording_id}_straight_highway.xodr")
    from conscend.utils.odr_builder import OpenDriveBuilder
    OpenDriveBuilder()._write_opendrive_file(road_file, lane_width, recording_meta, lane_id_map)

    # pick scenes from the library
    tracks = read_tracks_csv(os.path.join(DATASET_ROOT, "data", f"{recording_id}_tracks.csv"))
    with SceneDB(db_path, features_dir) as db:
        df = db.to_dataframe()
        if recording_id:
            df = df[df["recording_id"] == int(recording_id)]
        if kind:
            df = df[df["kind"] == kind]
        if scene_ids:
            df = df[df["scene_id"].isin(set(scene_ids))]
        if limit:
            df = df.head(limit)

    builder = OpenScenarioBuilder()
    from features.scene import TimeSeriesScene
    records: List[dict] = []
    for _, row in df.iterrows():
        scene = TimeSeriesScene.from_meta_row(row.to_dict())  # includes tags (Stage-C)
        try:
            scenario = _scene_to_scenario(scene, tracks, lane_id_map, lane_width, road_file, recording_id)
        except Exception as exc:
            print(f"  skip {scene.scene_id}: {exc}")
            continue
        scenario_dir = os.path.join(out_root, "scenarios", recording_id)
        os.makedirs(scenario_dir, exist_ok=True)
        xosc_path = os.path.join(scenario_dir, f"{scenario.scenario_id}.xosc")
        with open(xosc_path, "w") as fh:
            fh.write(builder._build_openscenario_xml(scenario))

        record_dir = os.path.join(out_root, "esmini", "records", scenario.scenario_id)
        scenario_dict = asdict(scenario)
        scenario_dict["direction"] = scene.direction  # int 1=left / 2=right, used by dry-run
        frames: List[ReplayFrame] = runner.run(
            xosc_path=xosc_path, road_path=road_file, out_dir=record_dir,
            timestep=timestep, ego_vehicle_id=scenario.ego_vehicle_id, scenario=scenario_dict,
        )
        paths = TrajectoryRecorder(record_dir, scenario.scenario_id).record(frames, meta=asdict(scenario))
        records.append({"scene_id": scenario.scenario_id, "type": scenario.scenario_type,
                        "frames": len(frames), **paths})
        print(f"  {scenario.scenario_id:16s} {scenario.scenario_type:22s} frames={len(frames):3d} -> {record_dir}")
    return records


def main():
    parser = argparse.ArgumentParser(description="esmini offline replay driven by the SceneDB scene library")
    parser.add_argument("--db", default="output/scenes/scenes.db")
    parser.add_argument("--features-dir", default="output/scenes/features")
    parser.add_argument("--recording", type=int, default=1)
    parser.add_argument("--out-root", default="output/esmini_replay")
    parser.add_argument("--scene-id", nargs="*", default=(), help="only replay these scene ids")
    parser.add_argument("--kind", choices=["lane_change", "lane_keep"], default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timestep", type=float, default=0.04)
    parser.add_argument("--real", action="store_true", help="require a real esmini binary")
    args = parser.parse_args()

    replay_recording(args.db, args.features_dir, f"{args.recording:02d}", args.out_root,
                     scene_ids=args.scene_id, kind=args.kind, limit=args.limit,
                     force_real=args.real, timestep=args.timestep)


if __name__ == "__main__":
    main()
