"""Read metadata and still previews of local videos using installed FFmpeg tools."""

import json
import subprocess
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

from focal.core.media_tools import media_executable

VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mpg", ".mpeg"})
LOCAL_VIDEO_INPUT_OPTIONS = (
    "-protocol_whitelist",
    "file",
    "-format_whitelist",
    "mov,matroska,webm,avi,mpeg,mpegvideo",
)


def _read_video(tool: str, arguments: tuple[str, ...]) -> bytes:
    """Run a local decoder with a deadline and return its metadata or single frame."""
    try:
        command = media_executable(tool)
        if command is None:
            raise FileNotFoundError(tool)
        return subprocess.run(
            (command, "-v", "error", *arguments),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=20,
            check=True,
        ).stdout
    except FileNotFoundError as error:
        raise OSError("Video indexing requires ffmpeg and ffprobe on PATH") from error
    except (subprocess.SubprocessError, OSError) as error:
        raise OSError(f"{tool} could not read the video") from error


def video_metadata(path: Path) -> tuple[int, int, dict[str, str]]:
    """Get video dimensions, rotation, duration, codec, and optional creation time."""
    data: Any = json.loads(
        _read_video(
            "ffprobe",
            (
                *LOCAL_VIDEO_INPUT_OPTIONS,
                "-select_streams",
                "V:0",
                "-show_entries",
                "stream=width,height,codec_name:stream_side_data=rotation:"
                "format=duration:format_tags=creation_time",
                "-of",
                "json",
                str(path),
            ),
        )
    )
    if not data.get("streams"):
        raise ValueError("No video stream found")
    stream = data["streams"][0]
    width, height = int(stream.get("width", 0)), int(stream.get("height", 0))
    if width <= 0 or height <= 0:
        raise ValueError("Invalid video dimensions")
    if any(abs(item.get("rotation", 0)) % 180 == 90 for item in stream.get("side_data_list", [])):
        width, height = height, width
    container = data.get("format", {})
    metadata = {"VideoCodec": stream.get("codec_name", "Unknown")}
    if "duration" in container:
        metadata["DurationSeconds"] = container["duration"]
    created = container.get("tags", {}).get("creation_time")
    if created:
        metadata["CreateDate"] = created
    return width, height, metadata


def video_thumbnail(path: Path) -> Image.Image:
    """Decode one oriented frame at a bounded size for the private thumbnail cache."""
    frame = _read_video(
        "ffmpeg",
        (
            *LOCAL_VIDEO_INPUT_OPTIONS,
            "-threads",
            "2",
            "-i",
            str(path),
            "-map",
            "0:V:0",
            "-filter_threads",
            "1",
            "-vf",
            "scale=512:512:force_original_aspect_ratio=decrease",
            "-frames:v",
            "1",
            "-c:v",
            "mjpeg",
            "-threads",
            "1",
            "-f",
            "image2pipe",
            "pipe:1",
        ),
    )
    with Image.open(BytesIO(frame)) as source:
        return source.convert("RGB")
