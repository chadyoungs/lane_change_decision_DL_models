"""Classification metrics shared by the CNN, RNN and RL evaluators.

Label encoding is project-wide: 0 = lane keep, 1 = left lane change,
2 = right lane change.  ``miss`` is a real lane change predicted as keep;
``false alarm`` is a keep predicted as a lane change.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

KEEP, LEFT, RIGHT = 0, 1, 2
LABELS = ("keep", "left", "right")
N_CLASSES = 3


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    """Confusion matrix plus the project's three headline rates."""

    confusion: np.ndarray

    @property
    def n(self) -> int:
        return int(self.confusion.sum())

    @property
    def accuracy(self) -> float:
        return float(np.trace(self.confusion) / max(self.n, 1))

    @property
    def miss_rate(self) -> float:
        """P(pred = keep | true = lane change)."""
        miss = self.confusion[LEFT, KEEP] + self.confusion[RIGHT, KEEP]
        return float(miss / max(self.n, 1))

    @property
    def false_alarm_rate(self) -> float:
        """P(pred = lane change | true = keep)."""
        fa = self.confusion[KEEP, LEFT] + self.confusion[KEEP, RIGHT]
        return float(fa / max(self.n, 1))

    def report(self, header: str = "") -> str:
        cm = self.confusion
        lines = []
        if header:
            lines.append(header)
        lines += [
            "=" * 46,
            f"samples           : {self.n}",
            f"accuracy          : {self.accuracy:.4f}",
            f"miss rate         : {self.miss_rate:.4f}",
            f"false alarm rate  : {self.false_alarm_rate:.4f}",
            "confusion matrix (rows=label, cols=pred):",
            "                   keep   left   right",
        ]
        for row, name in enumerate(LABELS):
            lines.append(f"  {name:12s}  {cm[row, 0]:5d}  {cm[row, 1]:5d}  {cm[row, 2]:5d}")
        return "\n".join(lines)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> ClassificationMetrics:
    """Build a :class:`ClassificationMetrics` from flat label arrays."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"label/prediction length mismatch: {y_true.shape} vs {y_pred.shape}")
    confusion = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    np.add.at(confusion, (y_true, y_pred), 1)
    return ClassificationMetrics(confusion=confusion)