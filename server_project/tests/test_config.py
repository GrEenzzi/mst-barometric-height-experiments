"""Tests for Phase 0 configuration, path, and seed utilities."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest

from barofusion.utils.config import (
    ConfigError,
    deep_merge,
    load_config_files,
    load_yaml_config,
    save_config_snapshot,
)
from barofusion.utils.io import (
    DERIVED_PATH_KEYS,
    RAW_PATH_KEYS,
    inspect_configured_paths,
    validate_path_config,
)
from barofusion.utils.reproducibility import seed_everything


def test_load_yaml_mapping_and_empty_file(tmp_path: Path) -> None:
    mapping_path = tmp_path / "mapping.yaml"
    mapping_path.write_text("name: phase-0\ncount: 1\n", encoding="utf-8")
    empty_path = tmp_path / "empty.yaml"
    empty_path.write_text("", encoding="utf-8")

    assert load_yaml_config(mapping_path) == {"name": "phase-0", "count": 1}
    assert load_yaml_config(empty_path) == {}


def test_load_yaml_rejects_non_mapping(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- not\n- a\n- mapping\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="Top-level YAML"):
        load_yaml_config(path)


def test_deep_merge_is_recursive_and_does_not_mutate_inputs() -> None:
    base = {"nested": {"kept": 1, "changed": 2}, "items": [1, 2]}
    override = {"nested": {"changed": 3}, "items": [9]}

    merged = deep_merge(base, override)

    assert merged == {"nested": {"kept": 1, "changed": 3}, "items": [9]}
    assert base == {"nested": {"kept": 1, "changed": 2}, "items": [1, 2]}


def test_load_config_files_merges_left_to_right(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    override = tmp_path / "override.yaml"
    base.write_text("model:\n  width: 32\n  depth: 2\n", encoding="utf-8")
    override.write_text("model:\n  depth: 4\nseed: 0\n", encoding="utf-8")

    assert load_config_files([base, override]) == {
        "model": {"width": 32, "depth": 4},
        "seed": 0,
    }


def test_snapshot_round_trip(tmp_path: Path) -> None:
    destination = tmp_path / "run" / "config.yaml"
    expected = {"seed": 0, "coordinate": {"vertical_axis": "up"}}

    returned = save_config_snapshot(expected, destination)

    assert returned == destination
    assert load_yaml_config(destination) == expected
    assert not (destination.parent / ".config.yaml.tmp").exists()


def test_path_config_requires_all_keys() -> None:
    with pytest.raises(ConfigError, match="Missing required path keys"):
        validate_path_config({"advio_root": "/data/advio"})


def test_example_paths_are_detected_as_placeholders() -> None:
    project_root = Path(__file__).resolve().parents[1]
    config_path = project_root / "configs" / "paths.example.yaml"

    statuses = inspect_configured_paths(load_yaml_config(config_path))

    assert len(statuses) == len(RAW_PATH_KEYS) + len(DERIVED_PATH_KEYS)
    assert all(status.placeholder for status in statuses)
    assert all(not status.ready for status in statuses)


def test_path_inspection_distinguishes_raw_and_derived(tmp_path: Path) -> None:
    raw_advio = tmp_path / "raw" / "ADVIO"
    raw_perfloc = tmp_path / "raw" / "PerfLoc"
    raw_advio.mkdir(parents=True)
    raw_perfloc.mkdir(parents=True)
    derived_parent = tmp_path / "derived"
    derived_parent.mkdir()
    config = {
        "advio_root": str(raw_advio),
        "perfloc_root": str(raw_perfloc),
        "interim_root": str(derived_parent / "interim"),
        "processed_root": str(derived_parent / "processed"),
        "annotations_root": str(derived_parent / "annotations"),
        "output_root": str(derived_parent / "outputs"),
    }

    statuses = inspect_configured_paths(config)
    by_key = {status.key: status for status in statuses}

    assert all(by_key[key].intended_access == "read_only" for key in RAW_PATH_KEYS)
    assert all(by_key[key].intended_access == "write" for key in DERIVED_PATH_KEYS)
    assert all(status.ready for status in statuses)
    assert all(not (derived_parent / name).exists() for name in (
        "interim", "processed", "annotations", "outputs"
    ))


def test_seed_everything_repeats_python_and_numpy_streams() -> None:
    first_metadata = seed_everything(17)
    first = (random.random(), np.random.random())
    second_metadata = seed_everything(17)
    second = (random.random(), np.random.random())

    assert first == second
    assert first_metadata["seed"] == second_metadata["seed"] == 17


@pytest.mark.parametrize("invalid", [-1, 1.5, True])
def test_seed_everything_rejects_invalid_values(invalid: object) -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        seed_everything(invalid)  # type: ignore[arg-type]
