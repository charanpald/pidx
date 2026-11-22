"""Optional richer metadata; ExifTool is never required for basic indexing."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

log = logging.getLogger(__name__)
EXIFTOOL = shutil.which("exiftool")


def extra_metadata(path: Path) -> dict[str, str]:
    """Read optional ExifTool metadata with a bounded subprocess timeout."""
    if EXIFTOOL is None:
        return {}
    try:
        result = subprocess.run(
            [EXIFTOOL, "-json", "-n", str(path)],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        return {key: str(value) for key, value in json.loads(result.stdout)[0].items()}
    except (subprocess.SubprocessError, OSError, ValueError, IndexError, TypeError):
        log.warning("ExifTool metadata unavailable for %s", path, exc_info=True)
        return {}


def gps_coordinates(gps: dict, metadata: dict[str, str]) -> tuple[float | None, float | None]:
    """Prefer ExifTool's numeric values, falling back to Pillow's DMS rationals."""
    import math

    try:
        latitude = float(metadata["GPSLatitude"])
        longitude = float(metadata["GPSLongitude"])
    except (KeyError, ValueError, TypeError):
        try:

            def dms(value: Sequence[float]) -> float:
                """Convert EXIF degrees, minutes, and seconds into decimal degrees."""
                return float(value[0]) + float(value[1]) / 60 + float(value[2]) / 3600

            latitude, longitude = dms(gps[2]), dms(gps[4])
        except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError):
            return None, None
    lat_ref = str(metadata.get("GPSLatitudeRef", gps.get(1, ""))).upper()
    lon_ref = str(metadata.get("GPSLongitudeRef", gps.get(3, ""))).upper()
    if lat_ref.startswith("S"):
        latitude = -abs(latitude)
    if lon_ref.startswith("W"):
        longitude = -abs(longitude)
    if (
        not math.isfinite(latitude)
        or not math.isfinite(longitude)
        or not -90 <= latitude <= 90
        or not -180 <= longitude <= 180
    ):
        return None, None
    return latitude, longitude
