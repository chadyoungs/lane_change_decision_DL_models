"""Engineering-grade configuration for the lane-change decision project.

Loads ``configs/base.yaml`` into a fully type-checked :class:`Settings` tree
(pydantic), with environment-variable overrides.

Precedence (highest first):
    1. ``LC_*`` environment variables (nested fields joined with ``__``),
       e.g. ``LC_DATASET__ROOT=/path/to/highd``
    2. values in ``configs/base.yaml`` (or the file given by ``LC_CONFIG``)
    3. pydantic field defaults

Usage
-----
    from configs.settings import load_settings
    s = load_settings()          # reads ./configs/base.yaml (or $LC_CONFIG)
    s.dataset.root               # highD dataset root (Path)
    s.features.choice            # "CNN_FC" | "Normal"
    s.output.dir                 # output directory (Path)

All runtime code reads from the validated :class:`Settings` tree — there are no
legacy module-level constants anymore.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional, Union

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

CONFIG_DIR = Path(__file__).resolve().parent
DEFAULT_YAML = CONFIG_DIR / "base.yaml"

_ENV_PREFIX = "LC_"
_ENV_DELIM = "__"


class DatasetConfig(BaseModel):
    """Raw highD dataset location and recording metadata."""

    root: Path = Field(..., description="highD dataset root directory")
    frame_rate: int = Field(25, description="highD recording frame rate (Hz)")

    @field_validator("root", mode="after")
    @classmethod
    def _expand_user(cls, value: Path) -> Path:
        """Expand a leading ``~`` into an absolute path (e.g. ~/Documents/...)."""
        return value.expanduser()


class FeatureConfig(BaseModel):
    """Parameters controlling how raw tracks are turned into features."""

    choice: Literal["CNN_FC", "Normal"] = Field(
        "CNN_FC",
        description="Feature family: CNN_FC for the DOP model, Normal for the RNN model",
    )
    lane_change_keep_ratio: int = Field(
        1, ge=0, description="ratio of lane-keep samples to lane-change samples"
    )
    frame_taken: int = Field(50, gt=0, description="frames used per feature (50 = 2 s)")
    frame_before: int = Field(25, gt=0, description="frames before the lane change (1 s)")
    frame_consist: int = Field(300, gt=0, description="frames required to treat a track as lane-keep (12 s)")
    frame_before_flag: bool = Field(False, description="whether to use the FRAME_BEFORE window")
    safety_time_headway: float = Field(1.5, ge=0.0, description="safety time headway (s), used in Feature A")


class OutputConfig(BaseModel):
    """Where processed data, checkpoints and reports are written."""

    dir: Path = Field(Path("output"), description="output directory for pickles / checkpoints")


class Settings(BaseSettings):
    """Root configuration; fields mirror ``configs/base.yaml``."""

    model_config = SettingsConfigDict(
        env_prefix=_ENV_PREFIX,
        env_nested_delimiter=_ENV_DELIM,
        extra="ignore",
    )

    dataset: DatasetConfig
    features: FeatureConfig
    output: OutputConfig


# ---------------------------------------------------------------------------
# YAML + environment-variable loading
# ---------------------------------------------------------------------------

def _parse_env_value(value: str):
    """Best-effort coercion of string env values into bool / passthrough.

    pydantic will still validate/coerce ints, Paths and Literal values from the
    returned string; only booleans need explicit handling.
    """
    low = value.strip().lower()
    if low in {"true", "1", "yes", "on"}:
        return True
    if low in {"false", "0", "no", "off"}:
        return False
    return value


def _env_overrides(prefix: str = _ENV_PREFIX, delimiter: str = _ENV_DELIM) -> dict:
    """Collect ``LC_`` environment variables into a nested override dict.

    ``LC_DATASET__ROOT=...`` -> ``{"dataset": {"root": ...}}``.
    """
    overrides: dict = {}
    for key, raw in os.environ.items():
        if not key.startswith(prefix):
            continue
        parts = key[len(prefix):].split(delimiter)
        node = overrides
        for part in parts[:-1]:
            node = node.setdefault(part.lower(), {})
        node[parts[-1].lower()] = _parse_env_value(raw)
    return overrides


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively overlay ``override`` onto ``base`` (mutates and returns base)."""
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def load_settings(yaml_path: Optional[Union[str, Path]] = None) -> Settings:
    """Load settings from a YAML file, then overlay ``LC_*`` env variables.

    The YAML path defaults to ``configs/base.yaml`` and can be overridden via
    the ``LC_CONFIG`` environment variable or the ``yaml_path`` argument.
    """
    path = Path(yaml_path) if yaml_path is not None else Path(os.environ.get("LC_CONFIG", DEFAULT_YAML))
    data: dict = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    merged = _deep_merge(data, _env_overrides())
    return Settings(**merged)
