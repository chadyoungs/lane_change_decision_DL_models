"""Shared matplotlib figures: confusion matrices and training curves.

All figures are written head-less (Agg backend) so training runs on a rented
GPU box without a display never fail.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from training.engine import ensure_parent  # noqa: E402
from training.metrics import LABELS  # noqa: E402


def plot_confusion_matrix(confusion: np.ndarray, path: str | Path, title: str = "Confusion matrix") -> Path:
    """Render a normalised confusion-matrix heatmap with raw counts annotated."""
    out = ensure_parent(path)
    counts = np.asarray(confusion, dtype=float)
    row_sums = counts.sum(axis=1, keepdims=True)
    normalised = np.divide(counts, row_sums, out=np.zeros_like(counts), where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(5, 4.5), dpi=120)
    image = ax.imshow(normalised, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ticks = np.arange(len(LABELS))
    ax.set_xticks(ticks, labels=LABELS)
    ax.set_yticks(ticks, labels=LABELS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("ground truth")
    ax.set_title(title)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, f"{int(counts[i, j])}\n{normalised[i, j]:.0%}", ha="center", va="center",
                    color="white" if normalised[i, j] > 0.6 else "black", fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_history(history: Mapping[str, Sequence[float]], path: str | Path, title: str = "Training history") -> Path:
    """Plot every series in ``history`` (one subplot per metric key)."""
    out = ensure_parent(path)
    metrics = list(history)
    if not metrics:
        raise ValueError("history is empty; nothing to plot")
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.5 * len(metrics), 3.5), dpi=120, squeeze=False)
    for ax, name in zip(axes[0], metrics):
        values = list(history[name])
        ax.plot(range(1, len(values) + 1), values, marker="o", markersize=3)
        ax.set_title(name)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out