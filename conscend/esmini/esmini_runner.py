"""EsminiRunner — invoke the esmini simulator and capture per-frame results.

esmini (https://github.com/esmini/esmini) is a Linux/Windows OpenSCENARIO
player. This runner wraps its CLI so a generated ``.xosc`` (+ its ``.xodr``)
can be replayed headlessly and every actor's per-frame state captured and
returned as structured :class:`ReplayFrame` objects.

Because esmini is a native binary that only exists on Linux/Windows, this
runner works in two modes:

* **real mode**  — ``esmini_bin`` points at the binary (via ``ESMINI_BIN`` env
  or ``PATH``); the scenario is replayed and esmini's output is parsed.
* **dry-run mode** — no esmini binary found (e.g. on macOS): a synthetic
  replay is produced from the scenario description so the full capture /
  recording pipeline can still be developed and verified locally.

The produced frame stream is simulator-agnostic, so later switching from
dry-run to a real esmini only changes which block produces the frames.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

# --------------------------------------------------------------------------- #
# data model
# --------------------------------------------------------------------------- #

@dataclass
class ActorState:
    """One actor's state at one simulation step."""
    obj_id: int
    role: str
    x: float
    y: float
    speed_mps: float
    heading_rad: float
    lane_id: int = 0

@dataclass
class ReplayFrame:
    """The state of every actor at one simulation step."""
    frame: int
    sim_time: float
    actors: List[ActorState] = field(default_factory=list)

    def get(self, role: str) -> Optional[ActorState]:
        for a in self.actors:
            if a.role == role:
                return a
        return None


# --------------------------------------------------------------------------- #
# runner
# --------------------------------------------------------------------------- #

class EsminiRunner:
    """Execute (or dry-run) an esmini replay of an OpenSCENARIO scenario."""

    def __init__(self, esmini_bin: Optional[str] = None):
        self.esmini_bin = esmini_bin or os.environ.get("ESMINI_BIN") or shutil.which("esmini")
        self.dry_run = self.esmini_bin is None

    @property
    def available(self) -> bool:
        return not self.dry_run

    # -- public API ---------------------------------------------------------- #
    def run(
        self,
        xosc_path: str,
        road_path: Optional[str] = None,
        out_dir: str = "output/esmini",
        timestep: float = 0.04,
        ego_vehicle_id: int = 1,
        scenario: Optional[dict] = None,
    ) -> List[ReplayFrame]:
        """Replay ``xosc_path`` and return the captured per-frame actor states.

        ``scenario`` (a dict with ``ego_x_m / ego_y_m / ego_speed_mps /
        direction / lane_width_m / lane_change_duration_s``) is only used to
        synthesise a plausible replay in dry-run mode.
        """
        os.makedirs(out_dir, exist_ok=True)
        if self.dry_run:
            return self._dry_run(scenario or {}, ego_vehicle_id)
        return self._run_real(xosc_path, road_path, out_dir, timestep)

    # -- real esmini --------------------------------------------------------- #
    def _run_real(self, xosc_path: str, road_path: Optional[str],
                  out_dir: str, timestep: float) -> List[ReplayFrame]:
        cmd = [
            self.esmini_bin,
            "--osc", xosc_path,
            "--headless",
            "--fixed_timestep", f"{timestep:.3f}",
        ]
        if road_path:
            cmd += ["--road", road_path]
        log_file = os.path.join(out_dir, "esmini.log")
        cmd += ["--logfile", log_file, "--logfile_append", "true"]

        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            raise RuntimeError(f"esmini failed ({proc.returncode}):\n{proc.stderr}")

        return self._parse_esmini_log(log_file)

    def _parse_esmini_log(self, log_file: str) -> List[ReplayFrame]:
        """Parse esmini.log into ReplayFrames.

        esmini.log records one line per simulation step.  Each line starts with
        ``frame simTime numObjects`` followed by per-object
        ``objId laneId s t x y heading speed ...`` fields.  The exact column
        layout is esmini-version dependent; this parser reads the documented
        layout and should be calibrated against the deployed esmini version.
        """
        frames: List[ReplayFrame] = []
        with open(log_file, "r", errors="replace") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 3:
                    continue
                try:
                    frame = int(parts[0])
                    sim_time = float(parts[1])
                except ValueError:
                    continue
                n_objs = int(parts[2])
                frame_obj = ReplayFrame(frame=frame, sim_time=sim_time)
                idx = 3
                for _ in range(n_objs):
                    # objId s t laneId x y heading speed (role unknown from log)
                    if idx + 8 > len(parts):
                        break
                    frame_obj.actors.append(ActorState(
                        obj_id=int(parts[idx]),
                        role="unknown",
                        x=float(parts[idx + 4]),
                        y=float(parts[idx + 5]),
                        lane_id=int(parts[idx + 3]),
                        heading_rad=float(parts[idx + 6]),
                        speed_mps=float(parts[idx + 7]),
                    ))
                    idx += 8
                frames.append(frame_obj)
        return frames

    # -- dry-run (macOS / no binary) ----------------------------------------- #
    def _dry_run(self, scenario: dict, ego_vehicle_id: int) -> List[ReplayFrame]:
        """Synthesise a plausible replay for pipeline development & verification.

        Ego follows a sinusoidal lane change (left=1 / right=2), the leader (if
        any) keeps its lane at a near-constant speed. This exercises the same
        frame capture / recording path a real esmini run would.
        """
        ego_x = float(scenario.get("ego_x_m", 0.0))
        ego_y = float(scenario.get("ego_y_m", 0.0))
        speed = float(scenario.get("ego_speed_mps", 25.0))
        direction = int(scenario.get("direction", 0))
        lane_width = float(scenario.get("lane_width_m", 3.75))
        duration = max(float(scenario.get("lane_change_duration_s", 3.0)), 1.0)
        leader_speed = speed - 2.0

        dt = 0.04
        n_steps = int(duration / dt)
        frames: List[ReplayFrame] = []
        for i in range(n_steps + 1):
            t = i * dt
            t_end = 1.0 if i >= n_steps else t / duration
            # sinusoidal lateral profile
            lateral_offset = lane_width * direction * (0.5 - 0.5 * math.cos(math.pi * min(t_end, 1.0)))
            frame_obj = ReplayFrame(frame=i, sim_time=t)
            frame_obj.actors.append(ActorState(
                obj_id=ego_vehicle_id, role="ego_vehicle",
                x=ego_x + lateral_offset, y=ego_y + speed * t,
                heading_rad=0.0, speed_mps=speed,
                lane_id=int(scenario.get("openx_lane_id", 1)) + (1 if direction == 1 else -1) * (i >= n_steps),
            ))
            if scenario.get("preceding_vehicle_id", 0):
                frame_obj.actors.append(ActorState(
                    obj_id=int(scenario["preceding_vehicle_id"]), role="preceding_vehicle",
                    x=0.0, y=ego_y + max(10.0, scenario.get("required_following_distance_m", 10.0)) + leader_speed * t,
                    heading_rad=0.0, speed_mps=leader_speed, lane_id=1,
                ))
            frames.append(frame_obj)
        return frames
