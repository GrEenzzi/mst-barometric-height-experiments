"""Deterministic tree inventories for persisted dataset verification."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True, order=True)
class ManifestEntry:
    """One hashed regular file or symbolic link."""

    relative_path: str
    entry_type: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class TreeInventory:
    """Hashed entries plus directory and logical-size totals."""

    root: str
    directories: tuple[str, ...]
    entries: tuple[ManifestEntry, ...]
    file_count: int
    symlink_count: int
    total_file_bytes: int


def _safe_relative(path: Path, root: Path) -> str:
    relative = path.relative_to(root).as_posix()
    if "\t" in relative or "\n" in relative or "\r" in relative:
        raise ValueError(f"Manifest paths may not contain tabs or newlines: {path}")
    return relative


def _sha256_file(path: Path) -> str:
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    stable_fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
    if any(getattr(before, field) != getattr(after, field) for field in stable_fields):
        raise RuntimeError(f"File changed while hashing: {path}")
    return digest.hexdigest()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def inventory_tree(root: str | Path) -> TreeInventory:
    """Hash a tree without following links or mutating any source entry."""

    resolved = Path(root).expanduser().resolve(strict=True)
    if not resolved.is_dir():
        raise NotADirectoryError(resolved)

    directories = ["."]
    entries: list[ManifestEntry] = []
    for current, directory_names, file_names in os.walk(
        resolved, topdown=True, followlinks=False
    ):
        current_path = Path(current)
        directory_names.sort()
        file_names.sort()

        retained_directories: list[str] = []
        for name in directory_names:
            path = current_path / name
            relative = _safe_relative(path, resolved)
            if path.is_symlink():
                target = os.readlink(path)
                entries.append(
                    ManifestEntry(
                        relative_path=relative,
                        entry_type="symlink",
                        size_bytes=len(os.fsencode(target)),
                        sha256=_sha256_text(target),
                    )
                )
            elif path.is_dir():
                directories.append(relative)
                retained_directories.append(name)
            else:
                raise ValueError(f"Unsupported directory entry type: {path}")
        directory_names[:] = retained_directories

        for name in file_names:
            path = current_path / name
            relative = _safe_relative(path, resolved)
            if path.is_symlink():
                target = os.readlink(path)
                entries.append(
                    ManifestEntry(
                        relative_path=relative,
                        entry_type="symlink",
                        size_bytes=len(os.fsencode(target)),
                        sha256=_sha256_text(target),
                    )
                )
            elif path.is_file():
                size = path.stat().st_size
                entries.append(
                    ManifestEntry(
                        relative_path=relative,
                        entry_type="file",
                        size_bytes=size,
                        sha256=_sha256_file(path),
                    )
                )
            else:
                raise ValueError(f"Unsupported file entry type: {path}")

    sorted_entries = tuple(sorted(entries))
    return TreeInventory(
        root=str(resolved),
        directories=tuple(sorted(directories)),
        entries=sorted_entries,
        file_count=sum(entry.entry_type == "file" for entry in sorted_entries),
        symlink_count=sum(
            entry.entry_type == "symlink" for entry in sorted_entries
        ),
        total_file_bytes=sum(
            entry.size_bytes
            for entry in sorted_entries
            if entry.entry_type == "file"
        ),
    )


def write_manifest(entries: Iterable[ManifestEntry], path: str | Path) -> Path:
    """Write a stable TSV SHA-256 manifest atomically."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("type\tsha256\tsize_bytes\trelative_path\n")
        for entry in sorted(entries):
            stream.write(
                f"{entry.entry_type}\t{entry.sha256}\t"
                f"{entry.size_bytes}\t{entry.relative_path}\n"
            )
    temporary.replace(destination)
    return destination


def compare_inventories(
    source: TreeInventory, destination: TreeInventory
) -> list[str]:
    """Return deterministic mismatch descriptions; empty means exact match."""

    mismatches: list[str] = []
    if source.file_count != destination.file_count:
        mismatches.append(
            f"file_count:{source.file_count}!={destination.file_count}"
        )
    if source.symlink_count != destination.symlink_count:
        mismatches.append(
            f"symlink_count:{source.symlink_count}!={destination.symlink_count}"
        )
    if source.total_file_bytes != destination.total_file_bytes:
        mismatches.append(
            "total_file_bytes:"
            f"{source.total_file_bytes}!={destination.total_file_bytes}"
        )
    if source.directories != destination.directories:
        mismatches.append("directory_set")
    if source.entries != destination.entries:
        source_by_path = {entry.relative_path: entry for entry in source.entries}
        destination_by_path = {
            entry.relative_path: entry for entry in destination.entries
        }
        for relative in sorted(source_by_path.keys() | destination_by_path.keys()):
            if source_by_path.get(relative) != destination_by_path.get(relative):
                mismatches.append(f"entry:{relative}")
                if len(mismatches) >= 1024:
                    mismatches.append("entry_mismatch_list_truncated")
                    break
    return mismatches
