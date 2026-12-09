"""Small, explicit YAML configuration helpers.

The project deliberately avoids framework-level configuration systems. These
helpers load mappings, merge tracked defaults with experiment overrides, and
write immutable run snapshots.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml


class ConfigError(ValueError):
    """Raised when a configuration file violates the mapping contract."""


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping without modifying or resolving its values."""

    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    try:
        with config_path.open("r", encoding="utf-8") as stream:
            loaded = yaml.safe_load(stream)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc

    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ConfigError(
            f"Top-level YAML value must be a mapping: {config_path}"
        )
    return loaded


def deep_merge(
    base: Mapping[str, Any], override: Mapping[str, Any]
) -> dict[str, Any]:
    """Recursively merge mappings while replacing lists and scalar values."""

    merged: dict[str, Any] = deepcopy(dict(base))
    for key, value in override.items():
        previous = merged.get(key)
        if isinstance(previous, Mapping) and isinstance(value, Mapping):
            merged[key] = deep_merge(previous, value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_config_files(paths: Sequence[str | Path]) -> dict[str, Any]:
    """Load and merge YAML files from left to right."""

    if not paths:
        raise ConfigError("At least one configuration path is required")

    merged: dict[str, Any] = {}
    for path in paths:
        merged = deep_merge(merged, load_yaml_config(path))
    return merged


def save_config_snapshot(config: Mapping[str, Any], path: str | Path) -> Path:
    """Atomically write a resolved YAML configuration snapshot."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(
            dict(config),
            stream,
            sort_keys=True,
            allow_unicode=True,
        )
    temporary.replace(destination)
    return destination
