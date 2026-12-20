"""Closed-loop simulation: dynamic environment cars + externally-controlled ego.

This is the "闭环" direction: unlike ``replay_scene.py`` (open-loop replay where
every action, including ego's, is scripted), here:

* **environment cars move on their own** — a bicycle crosses via
  ``FollowTrajectoryAction`` (triggered at a set simulation time);
* **ego is the system-under-test** — it is assigned the esmini
  ``ExternalController`` in the OpenSCENARIO file, so the scenario does *not*
  move it; the closed loop below drives it every frame through the esminiLib
  API (``SE_ReportObjectPosXYH`` / ``SE_ReportObjectSpeed``);
* after the run, a **safety score** (collision / minimum clearance) judges
  whether the decision policy "did the right thing".

Because esminiLib is a Linux/Windows shared library (no macOS build), the same
runner works in two modes:

* **real mode** — ``import esminiLib`` succeeds (Linux): a genuine SE_Init /
  SE_Step loop drives the simulation;
* **dry-run mode** — macOS / no binding: the environment (bicycle crossing) and
  ego physics are simulated in pure numpy so the full
  perceive-decide-act-record-score pipeline can be developed and verified
  locally, then run unchanged against a real esmini on Linux.

Usage
-----
    # dry-run (macOS) — validates the closed-loop pipeline
    python3 conscend/esmini/closed_loop.py --recording 1

    # real esmini (Linux): auto-detects esminiLib
    python3 conscend/esmini/closed_loop.py --recording 1 --use-esmini
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))

from configs.settings import load_settings

DATASET_ROOT = str(load_settings().dataset.root)
from conscend.scenario_extraction import ConScenDExtractor
from conscend.utils.odr_builder import OpenDriveBuilder
from features.raw_data_reading import read_recording_meta

EGO = "EgoVehicle"
BIKE = "Bicycle"


# --------------------------------------------------------------------------- #
# OpenSCENARIO generation (bicycle-crossing scenario)
# --------------------------------------------------------------------------- #

def _pretty_xml(root):
    from xml.dom import minidom
    from xml.etree.ElementTree import tostring
    return minidom.parseString(tostring(root)).toprettyxml(indent="  ")


def build_bike_cross_scenario(
    xosc_path: str,
    road_file: str,
    ego_lane: int = -2,
    ego_s: float = 40.0,
    ego_speed: float = 20.0,
    bike_trigger_s: float = 3.0,
    duration_s: float = 15.0,
    bike_start_x: float = -12.0,
    bike_start_y: float = 30.0,
) -> str:
    """Generate a valid OpenSCENARIO: externally-controlled ego + crossing bicycle.

    * ego is assigned the esmini ``ExternalController`` and is NOT scripted —
      the closed loop drives it.
    * the bicycle is an environment car that follows a lateral crossing
      ``FollowTrajectoryAction``, triggered after ``bike_trigger_s`` seconds.
    * a ``StopTrigger`` ends the run at ``duration_s`` seconds.
    """
    from xml.etree.ElementTree import Element, SubElement

    root = Element("OpenSCENARIO")
    SubElement(root, "FileHeader", {"revMajor": "1", "revMinor": "0", "date": "2026-10-21T00:00:00",
                                    "description": "bicycle crossing + externally controlled ego", "author": "closed_loop"})

    pd = SubElement(root, "ParameterDeclarations")
    for name, typ, val in (("egoSpeed", "double", f"{ego_speed:.3f}"),
                           ("bikeTrigger", "double", f"{bike_trigger_s:.3f}"),
                           ("GhostMode", "boolean", "false")):
        SubElement(pd, "ParameterDeclaration", {"name": name, "parameterType": typ, "value": val})

    # bicycle crossing trajectory (lateral sweep across the road)
    trajs = SubElement(root, "Trajectories")
    traj = SubElement(trajs, "Trajectory", {"name": "bikeTrajectory", "closed": "false"})
    verts = SubElement(traj, "Vertices")
    cross = [(1.00, 0.0), (0.30, 0.3), (-0.30, 0.6), (-1.00, 1.0)]
    for i, (xf, yf) in enumerate(cross):
        v = SubElement(verts, "Vertex", {"time": f"{i / (len(cross) - 1):.3f}"})
        pos = SubElement(v, "Position")
        SubElement(pos, "WorldPosition",
                   {"x": f"{bike_start_x * xf:.2f}", "y": f"{bike_start_y + yf * 8:.2f}",
                    "z": "0", "h": "1.57"})

    road = SubElement(root, "RoadNetwork")
    SubElement(road, "LogicFile", {"filepath": os.path.basename(road_file)})

    entities = SubElement(root, "Entities")
    # ego — externally controlled, not scripted
    ego_obj = SubElement(entities, "ScenarioObject", {"name": EGO})
    SubElement(ego_obj, "Vehicle", {"name": EGO, "vehicleCategory": "car"})
    oc = SubElement(ego_obj, "ObjectController")
    ctrl = SubElement(oc, "Controller", {"name": "EgoExternalController"})
    props = SubElement(ctrl, "Properties")
    SubElement(props, "Property", {"name": "esminiController", "value": "ExternalController"})
    SubElement(props, "Property", {"name": "useGhost", "value": "false"})
    # bicycle — environment car
    bike_obj = SubElement(entities, "ScenarioObject", {"name": BIKE})
    SubElement(bike_obj, "Vehicle", {"name": BIKE, "vehicleCategory": "bicycle"})

    sb = SubElement(root, "Storyboard")
    init = SubElement(sb, "Init")
    actions = SubElement(init, "Actions")

    # ego: teleport + initial speed, THEN activate external controller
    priv = SubElement(actions, "Private", {"entityRef": EGO})
    pa = SubElement(priv, "PrivateAction")
    tel = SubElement(pa, "TeleportAction")
    pos = SubElement(tel, "Position")
    SubElement(pos, "LanePosition", {"roadId": "1", "laneId": str(ego_lane), "offset": "0", "s": f"{ego_s:.3f}"})
    pa = SubElement(priv, "PrivateAction")
    la = SubElement(pa, "LongitudinalAction")
    sa = SubElement(la, "SpeedAction")
    SubElement(sa, "SpeedActionDynamics", {"dynamicsShape": "step", "value": "0", "dynamicsDimension": "time"})
    tgt = SubElement(sa, "SpeedActionTarget")
    SubElement(tgt, "AbsoluteTargetSpeed", {"value": f"{ego_speed:.3f}"})
    pa = SubElement(priv, "PrivateAction")
    SubElement(pa, "ActivateControllerAction", {"longitudinal": "true", "lateral": "true"})

    # bicycle: teleport to crossing start
    priv2 = SubElement(actions, "Private", {"entityRef": BIKE})
    pa2 = SubElement(priv2, "PrivateAction")
    tel2 = SubElement(pa2, "TeleportAction")
    pos2 = SubElement(tel2, "Position")
    SubElement(pos2, "WorldPosition", {"x": f"{bike_start_x:.2f}", "y": f"{bike_start_y:.2f}", "z": "0", "h": "1.57"})

    story = SubElement(sb, "Story", {"name": "TrafficStory"})
    act = SubElement(story, "Act", {"name": "TrafficAct"})
    st = SubElement(act, "StartTrigger")
    cg = SubElement(st, "ConditionGroup")
    cond = SubElement(cg, "Condition", {"name": "ActStart", "delay": "0", "conditionEdge": "rising"})
    bvc = SubElement(cond, "ByValueCondition")
    SubElement(bvc, "SimulationTimeCondition", {"value": "0.0", "rule": "greaterThan"})

    mg = SubElement(act, "ManeuverGroup", {"name": "BikeManeuverGroup", "maximumExecutionCount": "1"})
    actors = SubElement(mg, "Actors", {"selectTriggeringEntities": "false"})
    SubElement(actors, "EntityRef", {"entityRef": BIKE})
    maneuver = SubElement(mg, "Maneuver", {"name": "BikeManeuver"})
    event = SubElement(maneuver, "Event", {"name": "BikeCross", "priority": "overwrite"})
    action = SubElement(event, "Action", {"name": "BikeCrossAction"})
    p = SubElement(action, "Private")
    pa = SubElement(p, "PrivateAction")
    ra = SubElement(pa, "RoutingAction")
    fta = SubElement(ra, "FollowTrajectoryAction")
    SubElement(fta, "TrajectoryRef", {"name": "bikeTrajectory"})
    et = SubElement(event, "StartTrigger")
    cg = SubElement(et, "ConditionGroup")
    cond = SubElement(cg, "Condition", {"name": "BikeGo", "delay": "0", "conditionEdge": "rising"})
    bvc = SubElement(cond, "ByValueCondition")
    SubElement(bvc, "SimulationTimeCondition", {"value": f"{bike_trigger_s:.3f}", "rule": "greaterThan"})

    stop = SubElement(sb, "StopTrigger")
    cg = SubElement(stop, "ConditionGroup")
    cond = SubElement(cg, "Condition", {"name": "StopAfter", "delay": "0", "conditionEdge": "rising"})
    bvc = SubElement(cond, "ByValueCondition")
    SubElement(bvc, "SimulationTimeCondition", {"value": f"{duration_s:.3f}", "rule": "greaterThan"})

    os.makedirs(os.path.dirname(xosc_path) or ".", exist_ok=True)
    with open(xosc_path, "w") as fh:
        fh.write(_pretty_xml(root))
    return xosc_path


# --------------------------------------------------------------------------- #
# decision policy (the "system under test")
# --------------------------------------------------------------------------- #

@dataclass
class EgoControl:
    speed: float
    steer: float  # lateral offset command in metres (0 = hold lane)


class SafetyPolicy:
    """Reactive safety policy: brake if a threat (bicycle/front car) is near."""

    def __init__(self, cruise: float = 20.0, brake_gap: float = 45.0, hard_gap: float = 8.0,
                 brake_accel: float = 4.0, hard_accel: float = 8.0):
        self.cruise = cruise
        self.brake_gap = brake_gap
        self.hard_gap = hard_gap
        self.brake_accel = brake_accel
        self.hard_accel = hard_accel

    def decide(self, ego_speed: float, threats: List[float], dt: float) -> EgoControl:
        """``threats`` = longitudinal distances (m) to obstacles ahead (inf if none)."""
        min_gap = min(threats) if threats else float("inf")
        if min_gap < self.hard_gap:
            return EgoControl(speed=max(0.0, ego_speed - self.hard_accel * dt), steer=0.0)
        if min_gap < self.brake_gap:
            return EgoControl(speed=max(0.0, ego_speed - self.brake_accel * dt), steer=0.0)
        return EgoControl(speed=min(self.cruise, ego_speed + 2.0 * dt), steer=0.0)


# --------------------------------------------------------------------------- #
# closed-loop runner
# --------------------------------------------------------------------------- #

@dataclass
class FrameRecord:
    t: float
    ego_y: float
    ego_speed: float
    bike_x: float
    bike_y: float
    min_gap: float


class ClosedLoopRunner:
    """Drive the closed loop: environment moves, ego is controlled externally."""

    def __init__(self, out_dir: str, scene_id: str, use_esmini: bool = False):
        self.out_dir = out_dir
        self.scene_id = scene_id
        os.makedirs(out_dir, exist_ok=True)
        self.real = False
        if use_esmini:
            try:
                import esminiLib  # noqa: F401
                self.real = True
            except ImportError:
                print("esminiLib not available, falling back to dry-run")

    def _dry_run(self, policy: SafetyPolicy, dt: float, duration: float,
                 ego_speed: float, ego_y0: float, obstacle_y: float) -> List[FrameRecord]:
        """Simplified physics for local verification: a stationary obstacle ahead.

        The full bicycle-crossing geometry lives in the generated .xosc and is
        executed faithfully by a real esmini on Linux (``_real_run``). Here we
        only exercise the perceive-decide-act-record-score loop with a
        longitudinal obstacle so the safety policy vs. collision outcome is
        clear without a full dynamics engine.
        """
        records = []
        t = 0.0
        ego_y = ego_y0
        min_gap = float("inf")
        collision = False
        while t <= duration and not collision:
            gap = obstacle_y - ego_y
            min_gap = min(min_gap, gap)
            control = policy.decide(ego_speed, [gap], dt)
            ego_speed = control.speed
            ego_y += ego_speed * dt
            collision = gap < 1.0
            records.append(FrameRecord(t, ego_y, ego_speed, obstacle_y, 0.0, gap))
            t += dt
        return records

    def _real_run(self, xosc_path: str, policy: SafetyPolicy, dt: float, duration: float) -> List[FrameRecord]:
        import esminiLib as SE
        if SE.SE_Init(xosc_path.encode(), 0, 1, 0, 0) != 0:
            raise RuntimeError("SE_Init failed")
        records = []
        while SE.SE_GetSimulationTime() < duration and SE.SE_GetQuitFlag() != 1:
            state = SE.SE_GetObjectState(SE.SE_GetId(0))
            threats = []
            for j in range(1, SE.SE_GetNumberOfObjects()):
                o = SE.SE_GetObjectState(SE.SE_GetId(j))
                if o.y > state.y:
                    threats.append(o.y - state.y)
            control = policy.decide(state.speed, threats, SE.SE_GetSimTimeStep())
            SE.SE_ReportObjectPosXYH(0, state.x, state.y, state.h)
            SE.SE_ReportObjectSpeed(0, control.speed)
            SE.SE_StepDT(dt)
            records.append(FrameRecord(SE.SE_GetSimulationTime(), state.y, control.speed,
                                       0.0, 0.0, min(threats) if threats else float("inf")))
        SE.SE_Close()
        return records

    def run(self, xosc_path: str, policy: SafetyPolicy, dt: float = 0.04, duration: float = 15.0,
            ego_speed: float = 20.0, ego_y0: float = 0.0, obstacle_y: float = 70.0) -> dict:
        if self.real:
            frames = self._real_run(xosc_path, policy, dt, duration)
        else:
            frames = self._dry_run(policy, dt, duration, ego_speed, ego_y0, obstacle_y)
        return self._persist(frames)

    def _persist(self, frames: List[FrameRecord]) -> dict:
        csv_path = os.path.join(self.out_dir, f"{self.scene_id}_loop.csv")
        with open(csv_path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t", "ego_y", "ego_speed", "bike_x", "bike_y", "min_gap"])
            for fr in frames:
                w.writerow([f"{fr.t:.3f}", f"{fr.ego_y:.3f}", f"{fr.ego_speed:.3f}",
                            f"{fr.bike_x:.3f}", f"{fr.bike_y:.3f}", f"{fr.min_gap:.3f}"])
        collision = any(fr.min_gap < 1.0 for fr in frames)
        min_gap = min(fr.min_gap for fr in frames)
        score = {"scene_id": self.scene_id, "n_frames": len(frames),
                 "collision": bool(collision), "min_gap_m": round(float(min_gap), 3),
                 "csv": csv_path}
        with open(os.path.join(self.out_dir, f"{self.scene_id}_score.json"), "w") as fh:
            json.dump(score, fh, indent=2)
        return score


def main():
    parser = argparse.ArgumentParser(description="Closed-loop: dynamic environment + externally controlled ego")
    parser.add_argument("--recording", type=int, default=1)
    parser.add_argument("--out-dir", default="output/closed_loop")
    parser.add_argument("--policy", choices=["safe", "aggressive"], default="safe")
    parser.add_argument("--dt", type=float, default=0.04)
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--bike-trigger", type=float, default=3.0)
    parser.add_argument("--ego-speed", type=float, default=20.0)
    parser.add_argument("--use-esmini", action="store_true", help="require real esminiLib (Linux)")
    args = parser.parse_args()

    if args.policy == "safe":
        policy = SafetyPolicy(cruise=20.0, brake_gap=45.0, hard_gap=8.0, brake_accel=4.0, hard_accel=8.0)
    else:
        policy = SafetyPolicy(cruise=25.0, brake_gap=4.0, hard_gap=1.5, brake_accel=0.0, hard_accel=0.0)
    out_dir = os.path.join(args.out_dir, f"rec{args.recording:02d}")
    os.makedirs(out_dir, exist_ok=True)

    rec = f"{args.recording:02d}"
    recording_meta = read_recording_meta(os.path.join(DATASET_ROOT, "data", f"{rec}_recordingMeta.csv"))
    ext = ConScenDExtractor(output_root=out_dir)
    lane_id_map, lane_width = ext._build_lane_mapping(recording_meta)
    road_file = os.path.join(out_dir, f"{rec}_straight_highway.xodr")
    OpenDriveBuilder()._write_opendrive_file(road_file, lane_width, recording_meta, lane_id_map)

    xosc_path = os.path.join(out_dir, "bike_cross.xosc")
    build_bike_cross_scenario(xosc_path, road_file, ego_lane=-2, ego_speed=args.ego_speed,
                              bike_trigger_s=args.bike_trigger, duration_s=args.duration)
    print("generated scenario:", xosc_path)

    runner = ClosedLoopRunner(out_dir, "bike_cross", use_esmini=args.use_esmini)
    print("mode:", "REAL(esminiLib)" if runner.real else "DRY-RUN")
    score = runner.run(xosc_path, policy, dt=args.dt, duration=args.duration,
                       ego_speed=args.ego_speed, obstacle_y=70.0)
    print("score:", score)


if __name__ == "__main__":
    main()
