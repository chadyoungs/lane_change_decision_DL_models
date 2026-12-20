"""Shared training infrastructure: logging, devices, checkpoints, metrics, plots.

Every model package (CNN, RNN, RL) depends on this package instead of
re-implementing device resolution, seeding, evaluation bookkeeping or plots.
"""

from training.engine import ensure_parent, get_logger, resolve_device, seed_everything
from training.metrics import (
    KEEP,
    LABELS,
    LEFT,
    RIGHT,
    ClassificationMetrics,
    classification_metrics,
)
from training.plotting import plot_confusion_matrix, plot_history

__all__ = [
    "ClassificationMetrics",
    "KEEP",
    "LABELS",
    "LEFT",
    "RIGHT",
    "classification_metrics",
    "ensure_parent",
    "get_logger",
    "plot_confusion_matrix",
    "plot_history",
    "resolve_device",
    "seed_everything",
]