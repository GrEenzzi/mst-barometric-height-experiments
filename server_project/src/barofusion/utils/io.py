"""Read-only path inspection for raw and derived data roots."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from barofusion.utils.config import ConfigError, load_yaml_config

RAW_PATH_KEYS = ("advio_root", "perfloc_root")
DERIVED_PATH_KEYS = (
    "interim_root",
    "processed_root",
    "annotations_root",
    "output_root",
)
REQUIRED_PATH_KEYS = RAW_PATH_KEYS + DERIVED_PATH_KEYS


@dataclass(frozen=True)
class PathStatus:
    """Observed state for one configured path without creating it."""

    key: str
    path: str
    intended_access: str
    placeholder: bool
    exists: bool
    is_directory: bool
    readable: bool
    writable: bool
    nearest_existing_parent: str
    parent_writable: bool
    ready: bool


def validate_path_config(config: Mapping[str, Any]) -> None:
    """Validate required keys and scalar path values."""

    missing = [key for key in REQUIRED_PATH_KEYS if key not in config]
    if missing:
        raise ConfigError(f"Missing required path keys: {', '.join(missing)}")

    for key in REQUIRED_PATH_KEYS:
        value = config[key]
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"Path value must be a non-empty string: {key}")


def _nearest_existing_parent(path: Path) -> Path:
    candidate = path
    while not candidate.exists() and candidate.parent != candidate:
        candidate = candidate.parent
    return candidate


def _resolve_path(value: str, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve(strict=False)


def inspect_configured_paths(
    config: Mapping[str, Any], *, base_dir: str | Path | None = None
) -> list[PathStatus]:
    """Inspect configured paths without writing, creating, or deleting files."""

    validate_path_config(config)
    base = Path.cwd() if base_dir is None else Path(base_dir)
    statuses: list[PathStatus] = []

    for key in REQUIRED_PATH_KEYS:
        raw_value = config[key]
        path = _resolve_path(raw_value, base)
        placeholder = raw_value.startswith("/path/to/")
        exists = path.exists()
        is_directory = path.is_dir()
        readable = exists and os.access(path, os.R_OK)
        writable = exists and os.access(path, os.W_OK)
        parent = _nearest_existing_parent(path)
        parent_writable = parent.is_dir() and os.access(parent, os.W_OK)
        intended_access = "read_only" if key in RAW_PATH_KEYS else "write"

        if intended_access == "read_only":
            ready = not placeholder and exists and is_directory and readable
        else:
            ready = not placeholder and (
                (exists and is_directory and writable)
                or (not exists and parent_writable)
            )

        statuses.append(
            PathStatus(
                key=key,
                path=str(path),
                intended_access=intended_access,
                placeholder=placeholder,
                exists=exists,
                is_directory=is_directory,
                readable=readable,
                writable=writable,
                nearest_existing_parent=str(parent),
                parent_writable=parent_writable,
                ready=ready,
            )
        )

    return statuses


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect configured dataset and output paths without writing"
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path.cwd(),
        help="Base directory for relative paths (default: current directory)",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Report missing/placeholder paths but return exit status zero",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for read-only path checks."""

    args = _parser().parse_args(argv)
    try:
        config = load_yaml_config(args.config)
        statuses = inspect_configured_paths(config, base_dir=args.base_dir)
    except (ConfigError, FileNotFoundError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2))
        return 2

    print(
        json.dumps(
            {"config": str(args.config), "paths": [asdict(s) for s in statuses]},
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    if args.allow_missing or all(status.ready for status in statuses):
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
