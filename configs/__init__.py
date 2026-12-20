"""Typed configuration package (pydantic Settings backed by configs/base.yaml)."""

from configs.settings import Settings, load_settings

__all__ = ["Settings", "load_settings"]