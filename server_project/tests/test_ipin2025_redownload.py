from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import verify_ipin2025_redownload as verify


def test_api_content_link_uses_observed_self_fallback():
    item, url, field = verify._content_item(
        {
            "files": [
                {
                    "key": verify.ARCHIVE_NAME,
                    "links": {"self": "https://zenodo.org/example/content"},
                }
            ]
        }
    )
    assert item["key"] == verify.ARCHIVE_NAME
    assert url.endswith("/content")
    assert field == "self"


def test_response_header_uses_final_successful_block(tmp_path):
    path = tmp_path / "headers.txt"
    path.write_text(
        "HTTP/1.1 302 Found\nLocation: /content\n\n"
        "HTTP/1.1 200 OK\nContent-Type: application/octet-stream\n"
        "Content-Length: 10\n\n"
    )
    result = verify._response_headers(path)
    assert result["http_status_line"] == "HTTP/1.1 200 OK"
    assert result["content-length"] == "10"


def test_missing_official_file_is_rejected():
    with pytest.raises(ValueError, match="exactly one"):
        verify._content_item({"files": []})

