"""Official-record download and archive-integrity enforcement."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from zipfile import ZipFile


@dataclass(frozen=True)
class OfficialFile:
    record_id: str
    key: str
    size_bytes: int
    checksum_algorithm: str
    checksum: str
    content_url: str
    doi: str
    license_id: str
    version: str


def file_hash(path: str | Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_record(record_id: str, destination: str | Path | None = None) -> dict[str, Any]:
    url = f"https://zenodo.org/api/records/{record_id}"
    with urllib.request.urlopen(url, timeout=120) as response:
        if response.status < 200 or response.status >= 300:
            raise RuntimeError(f"Zenodo HTTP status {response.status}")
        payload = json.load(response)
    if str(payload.get("id")) != str(record_id):
        raise ValueError("Zenodo record identity mismatch")
    if destination is not None:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def official_file(record: dict[str, Any], expected_key: str) -> OfficialFile:
    matches = [item for item in record.get("files", []) if item.get("key") == expected_key]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one official file {expected_key!r}")
    item = matches[0]
    checksum_text = item["checksum"]
    algorithm, checksum = checksum_text.split(":", 1)
    links = item.get("links", {})
    content_url = links.get("content") or links.get("self")
    if not content_url:
        raise ValueError("Official file has no API content link")
    metadata = record.get("metadata", {})
    license_value = metadata.get("license", {})
    if isinstance(license_value, dict):
        license_id = str(license_value.get("id", "unknown"))
    else:
        license_id = str(license_value or "unknown")
    return OfficialFile(
        record_id=str(record["id"]),
        key=expected_key,
        size_bytes=int(item["size"]),
        checksum_algorithm=algorithm,
        checksum=checksum,
        content_url=content_url,
        doi=str(record.get("doi") or metadata.get("doi") or ""),
        license_id=license_id,
        version=str(metadata.get("version") or record.get("revision") or "unknown"),
    )


def required_free_space(size_bytes: int, estimated_uncompressed: int | None = None) -> int:
    if estimated_uncompressed is None:
        return 3 * size_bytes
    return int(1.2 * (size_bytes + estimated_uncompressed))


def download_allowed(
    policy: str,
    *,
    full_eligible_found: bool,
    ipin_download_count: int,
    maximum_ipin_downloads: int,
    metadata_promising: bool = False,
    large_archive_pregate_passed: bool = False,
) -> bool:
    """Apply the bounded Phase 11.6 sequential-download policy."""

    if full_eligible_found:
        return False
    if policy in {"metadata_only", "discovery_only"}:
        return False
    if policy == "metadata_pregate_only":
        return large_archive_pregate_passed
    if ipin_download_count >= maximum_ipin_downloads:
        return False
    if policy == "first_archive":
        return ipin_download_count == 0
    if policy == "if_no_full":
        return True
    if policy == "if_no_full_and_metadata_promising":
        return metadata_promising
    raise ValueError(f"Unknown download policy: {policy}")


def assert_disk_space(
    destination: str | Path,
    size_bytes: int,
    estimated_uncompressed: int | None = None,
    extra_safety_bytes: int = 0,
) -> None:
    free = shutil.disk_usage(Path(destination).resolve()).free
    required = required_free_space(size_bytes, estimated_uncompressed) + extra_safety_bytes
    if free < required:
        raise OSError(f"Insufficient disk space: free={free} required={required}")


def validate_zip_members(path: str | Path, extraction_root: str | Path) -> list[dict[str, Any]]:
    root = Path(extraction_root).resolve(strict=False)
    rows: list[dict[str, Any]] = []
    with ZipFile(path) as archive:
        bad_crc = archive.testzip()
        if bad_crc is not None:
            raise ValueError(f"ZIP CRC failure: {bad_crc}")
        for member in archive.infolist():
            name = PurePosixPath(member.filename)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(f"Unsafe ZIP member path: {member.filename}")
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"ZIP symlink forbidden: {member.filename}")
            target = (root / Path(*name.parts)).resolve(strict=False)
            if target != root and root not in target.parents:
                raise ValueError(f"ZIP member escapes extraction root: {member.filename}")
            rows.append(
                {
                    "relative_path": member.filename,
                    "compressed_bytes": member.compress_size,
                    "uncompressed_bytes": member.file_size,
                    "is_directory": member.is_dir(),
                }
            )
    return rows


def verify_file(path: str | Path, expected: OfficialFile) -> dict[str, Any]:
    source = Path(path)
    observed_size = source.stat().st_size
    observed_checksum = file_hash(source, expected.checksum_algorithm)
    sha256 = file_hash(source)
    signature = source.read_bytes()[:4].hex(" ")
    detected_mime_type = (
        "application/zip"
        if source.suffix.lower() == ".zip"
        and signature in {"50 4b 03 04", "50 4b 05 06", "50 4b 07 08"}
        else "application/octet-stream"
    )
    if observed_size != expected.size_bytes:
        raise ValueError(f"Archive size mismatch: {observed_size}/{expected.size_bytes}")
    if observed_checksum != expected.checksum:
        raise ValueError("Archive API checksum mismatch")
    if source.suffix.lower() == ".zip" and signature not in {
        "50 4b 03 04",
        "50 4b 05 06",
        "50 4b 07 08",
    }:
        raise ValueError(f"Invalid ZIP signature: {signature}")
    mime_type_valid = source.suffix.lower() != ".zip" or detected_mime_type == "application/zip"
    if not mime_type_valid:
        raise ValueError(f"Archive MIME/signature mismatch: {detected_mime_type}")
    return {
        **asdict(expected),
        "path": str(source),
        "observed_size_bytes": observed_size,
        "observed_checksum": observed_checksum,
        "sha256": sha256,
        "signature_hex": signature,
        "detected_mime_type": detected_mime_type,
        "mime_type_valid": mime_type_valid,
        "integrity_valid": True,
    }


def download_official_file(
    expected: OfficialFile,
    archive_dir: str | Path,
    headers_path: str | Path,
) -> tuple[Path, dict[str, Any]]:
    """Perform one non-resumed API-content download with atomic promotion."""

    directory = Path(archive_dir)
    directory.mkdir(parents=True, exist_ok=True)
    assert_disk_space(directory, expected.size_bytes)
    final = directory / expected.key
    part = directory / f"{expected.key}.part"
    if part.exists():
        raise FileExistsError(f"Refusing to resume existing partial download: {part}")
    request = urllib.request.Request(expected.content_url, headers={"User-Agent": "barofusion-phase11.6/1"})
    try:
        with urllib.request.urlopen(request, timeout=180) as response, part.open("xb") as sink:
            if response.status < 200 or response.status >= 300:
                raise RuntimeError(f"Download HTTP status {response.status}")
            headers = {
                "status": response.status,
                "url": response.geturl(),
                "headers": dict(response.headers.items()),
            }
            shutil.copyfileobj(response, sink, length=4 * 1024 * 1024)
            sink.flush()
            os.fsync(sink.fileno())
        manifest = verify_file(part, expected)
        Path(headers_path).parent.mkdir(parents=True, exist_ok=True)
        Path(headers_path).write_text(json.dumps(headers, indent=2, sort_keys=True))
        part.replace(final)
        manifest["path"] = str(final)
        manifest["http_status"] = headers["status"]
        manifest["content_type"] = headers["headers"].get("Content-Type", "")
        return final, manifest
    except Exception:
        if part.exists():
            retained = directory / f"{expected.key}.invalid-retained"
            part.replace(retained)
        raise


def extract_read_only(path: str | Path, destination: str | Path) -> Path:
    root = Path(destination)
    members = validate_zip_members(path, root)
    root.mkdir(parents=True, exist_ok=False)
    with ZipFile(path) as archive:
        archive.extractall(root)
    for item in sorted(root.rglob("*"), reverse=True):
        item.chmod(0o555 if item.is_dir() else 0o444)
    root.chmod(0o555)
    if not members:
        raise ValueError("Empty official archive")
    return root
