"""Verify metadata extraction and search validation with generated inputs."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from focal.core import metadata
from focal.core.search import SearchFilters


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ('[{"Make": "Synthetic", "ISO": 200}]', {"Make": "Synthetic", "ISO": "200"}),
        ("[]", {}),
        ("invalid", {}),
    ],
)
def test_exiftool_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output: str, expected: dict[str, str]
) -> None:
    """Exercise numeric metadata conversion and invalid output without running ExifTool."""
    # Arrange
    photo = tmp_path / "test photo.jpg"
    calls: list[tuple[list[str], bool, bool, int, bool]] = []

    def fake_exiftool(
        arguments: list[str], *, capture_output: bool, text: bool, timeout: int, check: bool
    ) -> subprocess.CompletedProcess[str]:
        """Capture the read-only argument list and return the supplied synthetic response."""
        calls.append((arguments, capture_output, text, timeout, check))
        return subprocess.CompletedProcess(arguments, 0, output)

    monkeypatch.setattr(metadata, "EXIFTOOL", "/synthetic/exiftool")
    monkeypatch.setattr(metadata.subprocess, "run", fake_exiftool)

    # Act
    observed = metadata.extra_metadata(photo)

    # Assert
    assert observed == expected
    assert calls == [(["/synthetic/exiftool", "-json", "-n", str(photo)], True, True, 20, True)]


def test_exiftool_is_optional(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Return no supplemental metadata on a system without ExifTool."""
    # Arrange
    monkeypatch.setattr(metadata, "EXIFTOOL", None)
    photo = tmp_path / "test.jpg"

    # Act
    observed = metadata.extra_metadata(photo)

    # Assert
    assert observed == {}


@pytest.mark.parametrize(
    ("latitude", "longitude", "expected"),
    [
        ("-90", "180", (-90.0, 180.0)),
        ("90", "-180", (90.0, -180.0)),
        ("90.01", "0", (None, None)),
        ("-90.01", "0", (None, None)),
        ("0", "180.01", (None, None)),
        ("0", "-180.01", (None, None)),
        ("0", "nan", (None, None)),
    ],
)
def test_gps_coordinate_boundaries(
    latitude: str, longitude: str, expected: tuple[float | None, float | None]
) -> None:
    """Accept the exact coordinate limits and reject out-of-range or non-finite values."""
    # Arrange
    exif = {"GPSLatitude": latitude, "GPSLongitude": longitude}

    # Act
    coordinates = metadata.gps_coordinates({}, exif)

    # Assert
    assert coordinates == expected


@pytest.mark.parametrize(
    ("filters", "message"),
    [
        (SearchFilters(geo_bounds=(-91, 0, 90, 10)), "Invalid geographic bounds"),
        (SearchFilters(geo_bounds=(-90, 0, 91, 10)), "Invalid geographic bounds"),
        (SearchFilters(geo_bounds=(1, 0, 0, 10)), "Invalid geographic bounds"),
        (SearchFilters(geo_bounds=(0, -181, 1, 10)), "Invalid geographic bounds"),
        (SearchFilters(geo_bounds=(0, 0, 1, 181)), "Invalid geographic bounds"),
        (SearchFilters(geo_bounds=(0, float("inf"), 1, 10)), "Invalid geographic bounds"),
        (SearchFilters(tags=("tag",) * 31), "Use at most 30 tag filters"),
    ],
)
def test_search_rejects_invalid_structured_filters(filters: SearchFilters, message: str) -> None:
    """Reject invalid geographic bounds or excessive tag filters before a catalog query."""
    # Arrange
    validate = filters.validate

    # Act / Assert
    with pytest.raises(ValueError, match=message):
        validate()


def test_search_accepts_inclusive_limits_and_dateline() -> None:
    """Allow inclusive date/latitude limits and west-to-east dateline wrapping."""
    # Arrange
    filters = SearchFilters(
        after="2026-01-01",
        before="2026-01-01",
        tags=("tag",) * 30,
        geo_bounds=(-90, 180, 90, -180),
    )

    # Act / Assert
    filters.validate()
