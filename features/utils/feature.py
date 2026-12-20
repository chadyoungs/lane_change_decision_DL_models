"""Per-frame feature construction for highD tracks.

Two feature families live here:

* **Feature A** (16 dims, used by the RNN and the RL agents)::
      left_lane_exist, right_lane_exist, delta_y, y_velocity, y_acceleration,
      x_velocity, x_acceleration, car_type,
      preceding_ttc, following_ttc,
      left_preceding_ttc, left_alongside_ttc, left_following_ttc,
      right_preceding_ttc, right_alongside_ttc, right_following_ttc

* **DOP** (driving operational picture, used by the DOP CNN):
  ``ego_dop``   — 8 ego kinematics per frame: rel_x, rel_y, lateral/longi
                  velocity & acceleration, space_headway, time_headway;
  ``sur_dop``   — the same 8 fields for 7 surrounding positions;
  ``ego_vector``— 10 relative speed / distance summary values.

``time_series_process`` aggregates a per-frame DOP series into
``(vehicles, 7 stats, 8 fields)`` matrices for the CNN.

Derived from https://github.com/chitianhao/lane-change-prediction-lstm.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from configs.settings import load_settings
from features.raw_data_reading import (
    CLASS,
    FOLLOWING_ID,
    INITIAL_FRAME,
    LEFT_ALONGSIDE_ID,
    LEFT_FOLLOWING_ID,
    LEFT_PRECEDING_ID,
    PRECEDING_ID,
    RIGHT_ALONGSIDE_ID,
    RIGHT_FOLLOWING_ID,
    RIGHT_PRECEDING_ID,
    X,
    X_ACCELERATION,
    X_VELOCITY,
    Y,
    Y_ACCELERATION,
    Y_VELOCITY,
)
from features.utils.lane import LaneInfo

FEATURE_A_DIM = 16
DOP_FIELDS = 8
STATS = 7  # mean, std, median, p25, p75, min, max

SURROUNDING_VEHICLES = (
    "preceding_vehicle",
    "leftpreceding_vehicle",
    "rightpreceding_vehicle",
    "leftfollowing_vehicle",
    "rightfollowing_vehicle",
    "leftalongside_vehicle",
    "rightalongside_vehicle",
)

# (track column, vehicle-name) for the 7 surrounding positions
_SUR_IDS = (
    (PRECEDING_ID, "preceding_vehicle"),
    (LEFT_PRECEDING_ID, "leftpreceding_vehicle"),
    (RIGHT_PRECEDING_ID, "rightpreceding_vehicle"),
    (LEFT_FOLLOWING_ID, "leftfollowing_vehicle"),
    (RIGHT_FOLLOWING_ID, "rightfollowing_vehicle"),
    (LEFT_ALONGSIDE_ID, "leftalongside_vehicle"),
    (RIGHT_ALONGSIDE_ID, "rightalongside_vehicle"),
)

# Sentinel for "no vehicle in this position".
NO_NEIGHBOUR_TTC = 999.0
NO_NEIGHBOUR_DISTANCE = 999.0


def time_series_process(input_series: list, option: str) -> np.ndarray:
    """Aggregate a per-frame DOP series into ``(vehicles, 7, 8)`` statistics.

    ``option`` is ``"ego_dop"`` (1 vehicle) or ``"sur_dop"`` (7 vehicles).
    Statistics per field: mean, std, median, 25th, 75th percentile, min, max.
    """
    if option not in ("ego_dop", "sur_dop"):
        raise ValueError(f"Unknown option {option!r} (expected 'ego_dop' or 'sur_dop')")
    vehicle_count = 1 if option == "ego_dop" else len(SURROUNDING_VEHICLES)
    output_matrix = np.zeros((vehicle_count, STATS, DOP_FIELDS), dtype=np.float64)

    def _stats(block: np.ndarray) -> np.ndarray:
        return np.array([
            block.mean(), block.std(), np.median(block),
            np.percentile(block, 25), np.percentile(block, 75),
            block.min(), block.max(),
        ])

    if option == "ego_dop":
        ego_series = np.asarray(input_series, dtype=np.float64)
        for i in range(ego_series.shape[1]):
            output_matrix[0, :, i] = _stats(ego_series[:, i])
    else:
        for idx, name in enumerate(SURROUNDING_VEHICLES):
            block = np.asarray([tuple(item[name].values()) for item in input_series], dtype=np.float64)
            for i in range(block.shape[1]):
                output_matrix[idx, :, i] = _stats(block[:, i])

    return output_matrix


class Feature:
    """Build the per-frame feature dict for one vehicle at one frame.

    ``ret`` is the public output: a tuple for Feature A / ego_dop / ego_vector,
    or a nested dict for ``sur_dop``.
    """

    def __init__(self, lane_info: LaneInfo, tracks_meta: dict, tracks: dict,
                 vehicle_id: int, frame_num: int, original_lane: int) -> None:
        self.lanes_info = lane_info.lanes_info
        self.track_metadata_csv = tracks_meta
        self.tracks_csv = tracks
        self.vehicle_id = vehicle_id
        self.frame_num = frame_num
        self.original_lane = original_lane
        self.lane_num = lane_info.lane_num
        self._values: dict[str, Any] = {}
        self.ret: Any = None

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _calculate_ttc(ego_meta: dict, target_meta: dict, ego_track: dict, target_track: dict,
                       going: int, frame_num: int) -> float:
        """Time to collision between the ego and a target vehicle (``99999`` if none)."""
        target_frame = ego_meta[INITIAL_FRAME] + frame_num - target_meta[INITIAL_FRAME]
        if target_frame < 0 or target_frame >= len(target_track[X]):
            return 99999
        target_x = target_track[X][target_frame]
        cur_x = ego_track[X][frame_num]
        target_v = target_track[X_VELOCITY][target_frame]
        cur_v = ego_track[X_VELOCITY][frame_num]

        if target_v == cur_v:
            return 99999

        if going == 1:
            numerator, denominator = (cur_x - target_x, cur_v - target_v) if cur_x > target_x \
                else (target_x - cur_x, target_v - cur_v)
        else:
            numerator, denominator = (cur_x - target_x, target_v - cur_v) if cur_x > target_x \
                else (target_x - cur_x, cur_v - target_v)

        if denominator == 0:
            return 99999
        ttc = numerator / denominator
        return 99999 if ttc < 0 else ttc

    def _going_direction(self) -> int:
        """1 for left-going (upper) lanes, 2 for right-going (lower) lanes."""
        if self.lane_num == 4:
            return 1 if self.original_lane in (2, 3) else 2
        return 1 if self.original_lane in (2, 3, 4, 5) else 2

    def _neighbour_id(self, column: str) -> int:
        return int(self.tracks_csv[self.vehicle_id][column][self.frame_num])

    # ------------------------------------------------------------------ #
    # Feature A
    # ------------------------------------------------------------------ #

    def construct_feature_A(self) -> None:
        """Build the 16-dim Feature-A tuple (RNN / RL input)."""
        left_exist, right_exist = LaneInfo._determine_lane_exist(self.lane_num, self.original_lane)
        going = self._going_direction()
        ego = self.tracks_csv[self.vehicle_id]
        frame = self.frame_num

        delta_y = ego[Y][frame] - self.lanes_info[self.original_lane]
        y_velocity = ego[Y_VELOCITY][frame]
        y_acceleration = ego[Y_ACCELERATION][frame]
        if going == 1:
            # upper (left-going) carriageway: y axis points in driving direction
            y_velocity, y_acceleration = -y_velocity, -y_acceleration
        else:
            delta_y = -delta_y

        values: dict[str, float] = {
            "left_lane_exist": left_exist,
            "right_lane_exist": right_exist,
            "delta_y": delta_y,
            "y_velocity": y_velocity,
            "y_acceleration": y_acceleration,
            "x_velocity": ego[X_VELOCITY][frame],
            "x_acceleration": ego[X_ACCELERATION][frame],
            "car_type": 1.0 if self.track_metadata_csv[self.vehicle_id][CLASS] == "Car" else -1.0,
        }

        ego_meta = self.track_metadata_csv[self.vehicle_id]
        for column, key in (
            (PRECEDING_ID, "preceding_ttc"),
            (FOLLOWING_ID, "following_ttc"),
            (LEFT_PRECEDING_ID, "left_preceding_ttc"),
            (LEFT_ALONGSIDE_ID, "left_alongside_ttc"),
            (LEFT_FOLLOWING_ID, "left_following_ttc"),
            (RIGHT_PRECEDING_ID, "right_preceding_ttc"),
            (RIGHT_ALONGSIDE_ID, "right_alongside_ttc"),
            (RIGHT_FOLLOWING_ID, "right_following_ttc"),
        ):
            neighbour = self._neighbour_id(column)
            values[key] = (
                self._calculate_ttc(ego_meta, self.track_metadata_csv[neighbour], ego,
                                    self.tracks_csv[neighbour], going, frame)
                if neighbour != 0 else NO_NEIGHBOUR_TTC
            )

        self._values = values
        self.ret = tuple(values.values())

    # ------------------------------------------------------------------ #
    # DOP features (CNN)
    # ------------------------------------------------------------------ #

    @staticmethod
    def _dop_fields(tracks: dict, vid: int, frame: int) -> dict[str, float]:
        """The 8 DOP fields for one vehicle at one frame."""
        track = tracks[vid]
        preceding = int(track[PRECEDING_ID][frame])
        space_headway = tracks[preceding][X][frame] - track[X][frame] if preceding != 0 else NO_NEIGHBOUR_DISTANCE
        ego_speed = track[X_VELOCITY][frame]
        time_headway = space_headway / ego_speed if preceding != 0 and ego_speed > 0 else NO_NEIGHBOUR_DISTANCE
        return {
            # NOTE: rel_y uses the vehicle's own initial Y (the reference code
            # subtracted X[0] here, which mixed axes).
            "rel_x": track[X][frame] - track[X][0],
            "rel_y": track[Y][frame] - track[Y][0],
            "lateral_Vel": track[X_VELOCITY][frame],
            "longi_Vel": track[Y_VELOCITY][frame],
            "lateral_Acc": track[X_ACCELERATION][frame],
            "longi_Acc": track[Y_ACCELERATION][frame],
            "space_headway": float(space_headway),
            "time_headway": float(time_headway),
        }

    def construct_feature_B(self, option: str) -> None:
        """Build DOP features: ``option`` is ``"ego_dop"`` or ``"sur_dop"``."""
        frame = self.frame_num
        if option == "ego_dop":
            self._values = self._dop_fields(self.tracks_csv, self.vehicle_id, frame)
            self.ret = tuple(self._values.values())
            return
        if option != "sur_dop":
            raise ValueError(f"Unknown DOP option {option!r}")

        sur: dict[str, dict[str, float]] = {}
        for column, name in _SUR_IDS:
            neighbour = self._neighbour_id(column)
            if neighbour != 0:
                sur[name] = self._dop_fields(self.tracks_csv, neighbour, frame)
            else:
                sur[name] = {
                    "rel_x": 0.0, "rel_y": 0.0, "lateral_Vel": 0.0, "longi_Vel": 0.0,
                    "lateral_Acc": 0.0, "longi_Acc": 0.0,
                    "space_headway": NO_NEIGHBOUR_DISTANCE, "time_headway": NO_NEIGHBOUR_DISTANCE,
                }
        self._values = sur
        self.ret = sur

    def construct_feature_B_vector(self) -> None:
        """Build the 10-dim ego relative-speed / relative-distance vector."""
        frame = self.frame_num
        ego = self.tracks_csv[self.vehicle_id]
        ego_x, ego_v = ego[X][frame], ego[X_VELOCITY][frame]

        def neighbour_dx(column: str, ahead: bool) -> float:
            vid = self._neighbour_id(column)
            if vid == 0:
                return NO_NEIGHBOUR_DISTANCE
            other_x = self.tracks_csv[vid][X][frame]
            return other_x - ego_x if ahead else ego_x - other_x

        def neighbour_vdiff(column: str) -> float:
            vid = self._neighbour_id(column)
            return ego_v - self.tracks_csv[vid][X_VELOCITY][frame] if vid != 0 else 0.0

        pos = {column: self._neighbour_id(column) for column, _ in _SUR_IDS}
        dis_preceding = neighbour_dx(PRECEDING_ID, ahead=True)
        dis_leftpreceding = neighbour_dx(LEFT_PRECEDING_ID, ahead=True)
        dis_rightpreceding = neighbour_dx(RIGHT_PRECEDING_ID, ahead=True)
        dis_leftfollowing = neighbour_dx(LEFT_FOLLOWING_ID, ahead=False)
        dis_rightfollowing = neighbour_dx(RIGHT_FOLLOWING_ID, ahead=False)

        safe_headway = load_settings().features.safety_time_headway
        values = {
            "ego_preceding_vel_diff": ego_v - self.tracks_csv[pos[PRECEDING_ID]][X_VELOCITY][frame]
            if pos[PRECEDING_ID] != 0 else 0.0,
            "precedingleft_vel_diff": self.tracks_csv[pos[LEFT_PRECEDING_ID]][X_VELOCITY][frame]
            - self.tracks_csv[pos[PRECEDING_ID]][X_VELOCITY][frame]
            if (pos[PRECEDING_ID] != 0 and pos[LEFT_PRECEDING_ID] != 0) else 0.0,
            "precedingright_vel_diff": self.tracks_csv[pos[RIGHT_PRECEDING_ID]][X_VELOCITY][frame]
            - self.tracks_csv[pos[PRECEDING_ID]][X_VELOCITY][frame]
            if (pos[PRECEDING_ID] != 0 and pos[RIGHT_PRECEDING_ID] != 0) else 0.0,
            "dis_precedingleft_preceding": dis_leftpreceding - dis_preceding,
            "dis_precedingright_preceding": dis_rightpreceding - dis_preceding,
            "followingleft_vel_diff": neighbour_vdiff(LEFT_FOLLOWING_ID),
            "followingright_vel_diff": neighbour_vdiff(RIGHT_FOLLOWING_ID),
            "dis_followingleft": dis_leftfollowing,
            "dis_followingright": dis_rightfollowing,
            "safe": dis_preceding - ego_v * safe_headway,
        }
        self._values = values
        self.ret = tuple(values.values())