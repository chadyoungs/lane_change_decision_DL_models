"""Model-agnostic evaluation loop shared by the CNN and RNN trainers."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader

from training.metrics import ClassificationMetrics, classification_metrics


@torch.no_grad()
def evaluate_classifier(model: torch.nn.Module, loader: DataLoader, device: torch.device,
                        forward_fn: Callable[[object], tuple[torch.Tensor, torch.Tensor]]) -> ClassificationMetrics:
    """Run ``model`` over ``loader`` and collect classification metrics.

    ``forward_fn(batch)`` must return ``(logits, labels)`` as tensors; it is the
    only model-specific part, so CNN (multi-input) and RNN (single tensor) share
    this loop.
    """
    model.eval()
    y_true, y_pred = [], []
    for batch in loader:
        logits, labels = forward_fn(batch)
        preds = logits.argmax(dim=1)
        y_true.append(labels.detach().cpu().numpy())
        y_pred.append(preds.detach().cpu().numpy())
    if not y_true:
        raise RuntimeError("Evaluation loader produced no batches")
    return classification_metrics(np.concatenate(y_true), np.concatenate(y_pred))