"""Runtime helpers shared by every train/test entry point.

* ``get_logger``       — one configured ``logging.Logger`` per module.
* ``seed_everything``  — python / numpy / torch seeds in one call.
* ``resolve_device``   — ``auto`` resolves to CUDA when available else CPU.
* ``ensure_parent``    — create the parent directory of an output file.
* ``save_state_dict`` / ``load_state_dict`` — checkpoint IO with clear errors.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATE_FORMAT = "%H:%M:%S"


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a process-wide logger with a one-line human readable format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger


def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch so that runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(spec: str | torch.device) -> torch.device:
    """Resolve ``"auto"`` to CUDA (if available) or CPU; validate explicit devices."""
    if isinstance(spec, torch.device):
        return spec
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(spec)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Device {spec!r} requested but CUDA is not available on this machine. "
            "Use --device cpu or install a CUDA build of torch."
        )
    return device


def ensure_parent(path: str | Path) -> Path:
    """Create the parent directory of ``path`` and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_state_dict(state: dict[str, Any], path: str | Path) -> None:
    """Save a ``state_dict`` (DataParallel wrappers stripped by the caller)."""
    path = ensure_parent(path)
    torch.save(state, path)


def load_state_dict(path: str | Path, device: torch.device | str = "cpu") -> dict[str, Any]:
    """Load a checkpoint, raising a helpful error when the file is missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location=device, weights_only=True)