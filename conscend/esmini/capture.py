"""TrajectoryRecorder — persist esmini replay frames for offline analysis.

Captures the per-frame actor states produced by :class:`EsminiRunner` and
writes three artefacts per replayed scene:

* ``replay.csv``   — one row per (frame, actor): id, role, x, y, speed, lane.
* ``replay.npz``   — compact numpy arrays (t, actor_id, x, y, speed, lane) for
  numerical / model-input consumption.
* ``summary.json`` — scene metadata + basic kinematics (max speed, lateral
  displacement, lane-change detection).
"""

from __future__ import annotations

import csv
import json
import os
from typing import Dict, List, Optional

import numpy as np

from conscend.esmini.esmini_runner import ReplayFrame


class TrajectoryRecorder:
    """Write a captured replay (list of ReplayFrame) to disk."""

    def __init__(self, out_dir: str, scene_id: str):
        self.out_dir = out_dir
        self.scene_id = scene_id
        os.makedirs(out_dir, exist_ok=True)

    def record(self, frames: List[ReplayFrame], meta: Optional[Dict] = None) -> Dict[str, str]:
        """Persist ``frames`` and return the paths written."""
        if not frames:
            raise ValueError(f"no replay frames for scene {self.scene_id}")

        csv_path = os.path.join(self.out_dir, "replay.csv")
        npz_path = os.path.join(self.out_dir, "replay.npz")
        json_path = os.path.join(self.out_dir, "summary.json")

        # flat CSV
        with open(csv_path, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["frame", "sim_time", "obj_id", "role", "x", "y", "speed_mps", "lane_id"])
            for fr in frames:
                for a in fr.actors:
                    writer.writerow([fr.frame, f"{fr.sim_time:.3f}", a.obj_id, a.role,
                                     f"{a.x:.3f}", f"{a.y:.3f}", f"{a.speed_mps:.3f}", a.lane_id])

        # compact npz
        rows = []
        for fr in frames:
            for a in fr.actors:
                rows.append((fr.sim_time, a.obj_id, a.x, a.y, a.speed_mps, a.lane_id))
        arr = np.array(rows, dtype=np.float32)
        np.savez_compressed(
            npz_path,
            t=arr[:, 0], obj_id=arr[:, 1], x=arr[:, 2], y=arr[:, 3],
            speed=arr[:, 4], lane=arr[:, 5],
        )

        # summary
        summary = {"scene_id": self.scene_id, "n_frames": len(frames), "records": csv_path}
        if meta:
            summary.update(meta)
        ego = [a for fr in frames for a in fr.actors if a.role == "ego_vehicle"]
        if ego:
            xs = [a.x for a in ego]
            ys = [a.y for a in ego]
            sp = [a.speed_mps for a in ego]
            summary["ego"] = {
                "max_speed_mps": round(max(sp), 3),
                "lateral_displacement_m": round(max(xs) - min(xs), 3),
                "longitudinal_travel_m": round(max(ys) - min(ys), 3),
                "frames": len(ego),
            }
        with open(json_path, "w") as fh:
            json.dump(summary, fh, indent=2)

        return {"csv": csv_path, "npz": npz_path, "json": json_path}
