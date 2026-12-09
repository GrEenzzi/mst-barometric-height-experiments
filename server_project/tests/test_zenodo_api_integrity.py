import io
import zipfile

import pytest

from barofusion.datasets.audit.archive_integrity import OfficialFile, official_file, verify_file


def test_api_content_link_and_checksum_are_required():
    record = {
        "id": 7,
        "doi": "10/example",
        "metadata": {"license": {"id": "cc-by-4.0"}, "version": "1"},
        "files": [
            {
                "key": "archive.zip",
                "size": 5,
                "checksum": "md5:abc",
                "links": {"self": "https://example/archive/content"},
            }
        ],
    }
    result = official_file(record, "archive.zip")
    assert result.content_url.endswith("/content")
    assert result.checksum_algorithm == "md5"


def test_wrong_size_is_rejected(tmp_path):
    path = tmp_path / "archive.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("ok.txt", "ok")
    expected = OfficialFile("1", path.name, 1, "md5", "bad", "url", "doi", "cc", "1")
    with pytest.raises(ValueError, match="size mismatch"):
        verify_file(path, expected)


def test_zip_mime_is_confirmed_from_signature(tmp_path):
    path = tmp_path / "archive.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("ok.txt", "ok")
    import hashlib

    expected = OfficialFile(
        "1",
        path.name,
        path.stat().st_size,
        "md5",
        hashlib.md5(path.read_bytes()).hexdigest(),
        "url",
        "doi",
        "cc",
        "1",
    )
    result = verify_file(path, expected)
    assert result["detected_mime_type"] == "application/zip"
    assert result["mime_type_valid"]
