"""Lane-geometry helpers for one highD recording.

highD lane ids are fixed: the upper (left-going) lanes carry ids 2..5 and the
lower (right-going) lanes carry ids 6..9.  Which ids actually exist depends on
whether the recording has 4, 6 or 7 lanes, so the lookup tables below encode
that mapping explicitly (ported from the original lane-change-prediction-lstm
reference implementation).
"""

from __future__ import annotations

from typing import Literal

from configs.settings import load_settings
from features.raw_data_reading import (
    LOWER_LANE_MARKINGS,
    UPPER_LANE_MARKINGS,
    read_recording_meta,
)

Direction = Literal[1, 2]  # 1 = left, 2 = right

# lane ids present in each recording geometry, keyed by lane count
_LANE_LAYOUTS: dict[int, tuple[int, ...]] = {
    4: (2, 3, 5, 6),
    6: (2, 3, 4, 6, 7, 8),
    7: (2, 3, 4, 5, 7, 8, 9),
}


class LaneInfo:
    """Lane markings and geometry for a single highD recording."""

    def __init__(self, hdd_file_number: str | int, dataset_root: str | None = None) -> None:
        self.hdd_file_number = f"{hdd_file_number}".zfill(2) if str(hdd_file_number).isdigit() else str(hdd_file_number)
        root = dataset_root or str(load_settings().dataset.root)
        self.recording_meta = read_recording_meta(f"{root}/data/{self.hdd_file_number}_recordingMeta.csv")
        self.lane_num = len(self.recording_meta[UPPER_LANE_MARKINGS]) + len(self.recording_meta[LOWER_LANE_MARKINGS]) - 2
        self.lanes_info: dict[int, float] = {}
        self.lane_width: float = 0.0
        self._lane_info()

    def _lane_info(self) -> None:
        upper, lower = self.recording_meta[UPPER_LANE_MARKINGS], self.recording_meta[LOWER_LANE_MARKINGS]
        if self.lane_num == 4:
            self.lanes_info = {2: upper[0], 3: upper[1], 5: lower[0], 6: lower[1]}
        elif self.lane_num == 6:
            self.lanes_info = {2: upper[0], 3: upper[1], 4: upper[2], 6: lower[0], 7: lower[1], 8: lower[2]}
        elif self.lane_num == 7:
            self.lanes_info = {
                2: upper[0], 3: upper[1], 4: upper[2], 5: upper[3],
                7: lower[0], 8: lower[1], 9: lower[2],
            }
        else:
            raise ValueError(f"Unsupported lane count {self.lane_num} (expected 4, 6 or 7)")

        # Lane width = mean gap between adjacent lane centres, reproducing the
        # reference highD-lstm formula per carriageway geometry.
        if self.lane_num == 4:
            gaps = (upper[1] - upper[0], lower[1] - lower[0])
            self.lane_width = sum(gaps) / len(gaps)
        elif self.lane_num == 6:
            gaps = (upper[1] - upper[0], upper[2] - upper[1], lower[1] - lower[0], lower[2] - lower[1])
            self.lane_width = sum(gaps) / len(gaps)
        else:  # 7 lanes: 4 upper (2..5), 3 lower (7..9)
            gaps = (upper[1] - upper[0], upper[2] - upper[1], upper[3] - upper[2],
                    lower[1] - lower[0], lower[2] - lower[1])
            self.lane_width = sum(gaps) / len(gaps)

    @staticmethod
    def _determine_lane_exist(lane_num: int, cur_lane: int) -> tuple[int, int]:
        """Return ``(left_lane_exists, right_lane_exists)`` as 0/1 flags."""
        if lane_num == 4:
            return (1, 0) if cur_lane in (2, 6) else (0, 1)
        if lane_num == 6:
            if cur_lane in (2, 8):
                return 1, 0
            if cur_lane in (3, 7):
                return 1, 1
            return 0, 1
        if lane_num == 7:
            if cur_lane in (2, 9):
                return 1, 0
            if cur_lane in (3, 4, 8):
                return 1, 1
            return 0, 1
        raise ValueError(f"Unsupported lane count {lane_num}")

    @staticmethod
    def _detect_lane_change(lane_center: float, cur_y: float, lane_width: float, car_height: float) -> bool:
        """True when the vehicle centre is within half a car height of the lane centre."""
        return abs(lane_center - cur_y) / max(car_height, 1e-6) < 0.5

    @staticmethod
    def _determine_change_direction(lane_num: int, ori_lane_id: int, new_lane_id: int) -> int:
        """Return 1 for a left lane change, 2 for a right lane change."""
        if lane_num == 4:
            return 1 if (ori_lane_id, new_lane_id) in ((2, 3), (6, 5)) else 2
        left_transitions = {(2, 3), (4, 5), (3, 4), (7, 6), (8, 7), (9, 8)}
        return 1 if (ori_lane_id, new_lane_id) in left_transitions else 2