"""Stage-C: automatic fine-grained labelling of time-series scenes.

Turns each :class:`TimeSeriesScene`'s coarse label (lane-keep / lane-change)
into a richer set of scenario tags derived from the Feature-A sequence:

* ``scene_type``      — interaction subtype (cut-in, simple lane-change,
  free-flow, car-following, emergency-braking …),
* ``min_ttc_s`` / ``has_critical_ttc`` — risk indicators,
* ``emergency_brake`` — hard deceleration flag,
* ``mean_speed_mps`` / ``leader_presence_ratio`` — traffic-flow summary.

These tags live in the scene's ``tags`` dict and are persisted by
``metadata/apply_labels.py``.  The rules are transparent heuristics over the
Feature-A columns (see ``IDX_*`` below) so they can be audited and tuned.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from features.scene import TimeSeriesScene

# Feature-A column indices (must match features/utils/feature.py construct_feature_A)
IDX_LEFT_LANE = 0
IDX_RIGHT_LANE = 1
IDX_DELTA_Y = 2
IDX_Y_VEL = 3
IDX_Y_ACC = 4
IDX_X_VEL = 5
IDX_X_ACC = 6
IDX_CAR_TYPE = 7
IDX_TTC_PRECEDING = 8
IDX_TTC_FOLLOWING = 9
IDX_TTC_LEFT_PREC = 10
IDX_TTC_LEFT_ALONG = 11
IDX_TTC_LEFT_FOLLOW = 12
IDX_TTC_RIGHT_PREC = 13
IDX_TTC_RIGHT_ALONG = 14
IDX_TTC_RIGHT_FOLLOW = 15

_TTC_IDX = [
    IDX_TTC_PRECEDING, IDX_TTC_FOLLOWING,
    IDX_TTC_LEFT_PREC, IDX_TTC_LEFT_ALONG, IDX_TTC_LEFT_FOLLOW,
    IDX_TTC_RIGHT_PREC, IDX_TTC_RIGHT_ALONG, IDX_TTC_RIGHT_FOLLOW,
]

# highD feature extraction uses 999 as the "no vehicle" sentinel.
NO_VEHICLE_TTC = 999.0
CRITICAL_TTC_S = 2.0
EMERGENCY_BRAKE_ACC_MPS2 = -4.0
FREE_FLOW_LEADER_RATIO = 0.2


def _min_effective_ttc(fa: np.ndarray) -> float:
    """Smallest valid (non-sentinel) TTC across the whole sequence."""
    valid = fa[:, _TTC_IDX] < NO_VEHICLE_TTC
    if not valid.any():
        return float("inf")
    return float(np.min(fa[:, _TTC_IDX][valid]))


def _target_lane_ttc(fa: np.ndarray, direction: int) -> np.ndarray:
    """TTC columns of the target lane for a lane change (left=1, right=2)."""
    if direction == 1:  # left
        return fa[:, [IDX_TTC_LEFT_PREC, IDX_TTC_LEFT_ALONG, IDX_TTC_LEFT_FOLLOW]]
    return fa[:, [IDX_TTC_RIGHT_PREC, IDX_TTC_RIGHT_ALONG, IDX_TTC_RIGHT_FOLLOW]]


def _scene_type(scene: TimeSeriesScene, fa: np.ndarray) -> str:
    """Classify the interaction subtype from the Feature-A sequence."""
    if scene.kind == "lane_change":
        target_ttc = _target_lane_ttc(fa, scene.direction)
        has_neighbor_in_target = bool(np.any(target_ttc < NO_VEHICLE_TTC))
        return "cut_in" if has_neighbor_in_target else "simple_lane_change"

    # lane_keep
    leader_ratio = float(np.mean(fa[:, IDX_TTC_PRECEDING] < NO_VEHICLE_TTC))
    min_x_acc = float(np.min(fa[:, IDX_X_ACC]))
    if min_x_acc <= EMERGENCY_BRAKE_ACC_MPS2:
        return "car_following_emergency" if leader_ratio > 0.5 else "emergency_braking"
    if leader_ratio < FREE_FLOW_LEADER_RATIO:
        return "free_flow"
    return "car_following"


def label_scene(scene: TimeSeriesScene) -> Dict[str, Any]:
    """Derive fine-grained scenario tags from a scene's Feature-A sequence.

    Scenes without ``feature_a`` (DOP-only exports) receive a minimal tag set.
    """
    fa = scene.feature_a
    if fa is None:
        return {"has_features": False, "scene_type": "unknown"}

    mean_speed = float(np.mean(np.abs(fa[:, IDX_X_VEL])))
    leader_ratio = float(np.mean(fa[:, IDX_TTC_PRECEDING] < NO_VEHICLE_TTC))
    min_x_acc = float(np.min(fa[:, IDX_X_ACC]))
    min_ttc = _min_effective_ttc(fa)

    return {
        "has_features": True,
        "scene_type": _scene_type(scene, fa),
        "mean_speed_mps": round(mean_speed, 2),
        "leader_presence_ratio": round(leader_ratio, 2),
        "min_x_acc_mps2": round(min_x_acc, 2),
        "emergency_brake": min_x_acc <= EMERGENCY_BRAKE_ACC_MPS2,
        "min_ttc_s": round(min_ttc, 2) if min_ttc < float("inf") else None,
        "has_critical_ttc": min_ttc < CRITICAL_TTC_S,
    }
