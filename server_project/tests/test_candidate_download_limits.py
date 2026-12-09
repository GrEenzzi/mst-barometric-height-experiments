import pytest

from barofusion.datasets.audit.archive_integrity import download_allowed, required_free_space


def test_unknown_uncompressed_size_requires_three_times_archive():
    assert required_free_space(100) == 300


def test_known_uncompressed_size_has_twenty_percent_margin():
    assert required_free_space(100, 400) == 600


def test_metadata_only_and_failed_large_pregate_suppress_downloads():
    common = dict(
        full_eligible_found=False,
        ipin_download_count=1,
        maximum_ipin_downloads=3,
    )
    assert not download_allowed("metadata_only", **common)
    assert not download_allowed("metadata_pregate_only", **common)


def test_full_eligible_stops_further_downloads():
    assert not download_allowed(
        "if_no_full",
        full_eligible_found=True,
        ipin_download_count=1,
        maximum_ipin_downloads=3,
    )


def test_third_ipin_requires_promising_metadata_and_limit():
    assert download_allowed(
        "if_no_full_and_metadata_promising",
        full_eligible_found=False,
        ipin_download_count=2,
        maximum_ipin_downloads=3,
        metadata_promising=True,
    )
    assert not download_allowed(
        "if_no_full_and_metadata_promising",
        full_eligible_found=False,
        ipin_download_count=3,
        maximum_ipin_downloads=3,
        metadata_promising=True,
    )
