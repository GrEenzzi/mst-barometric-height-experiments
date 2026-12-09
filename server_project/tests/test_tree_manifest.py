"""Tests for deterministic dataset-copy verification."""

from __future__ import annotations

from pathlib import Path

from barofusion.utils.tree_manifest import (
    compare_inventories,
    inventory_tree,
    write_manifest,
)


def _make_tree(root: Path) -> None:
    (root / "nested" / "empty").mkdir(parents=True)
    (root / "alpha.txt").write_text("alpha\n", encoding="utf-8")
    (root / "nested" / "data.bin").write_bytes(b"\x00\x01\x02")


def test_identical_tree_inventory_and_manifest(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    destination_root = tmp_path / "destination"
    _make_tree(source_root)
    _make_tree(destination_root)

    source = inventory_tree(source_root)
    destination = inventory_tree(destination_root)
    manifest = write_manifest(source.entries, tmp_path / "manifest.tsv")

    assert source.file_count == 2
    assert source.total_file_bytes == 9
    assert len(source.directories) == 3
    assert compare_inventories(source, destination) == []
    assert manifest.read_text(encoding="utf-8").splitlines()[0] == (
        "type\tsha256\tsize_bytes\trelative_path"
    )


def test_content_change_is_reported(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    destination_root = tmp_path / "destination"
    _make_tree(source_root)
    _make_tree(destination_root)
    (destination_root / "alpha.txt").write_text("changed\n", encoding="utf-8")

    mismatches = compare_inventories(
        inventory_tree(source_root), inventory_tree(destination_root)
    )

    assert "total_file_bytes:9!=11" in mismatches
    assert "entry:alpha.txt" in mismatches


def test_empty_directory_change_is_reported(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    destination_root = tmp_path / "destination"
    _make_tree(source_root)
    _make_tree(destination_root)
    (destination_root / "nested" / "extra-empty").mkdir()

    mismatches = compare_inventories(
        inventory_tree(source_root), inventory_tree(destination_root)
    )

    assert mismatches == ["directory_set"]
