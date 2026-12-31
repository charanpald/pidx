"""Transcribe a local video with a user-installed Whisper CLI and local weights."""

import json
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from focal.core.media_tools import media_executable
from focal.core.videos import LOCAL_VIDEO_INPUT_OPTIONS


@dataclass(frozen=True)
class SpeechSegment:
    """A line of recognized speech and its position in the source video."""

    start_ms: int
    end_ms: int
    text: str


def read_whisper_segments(path: Path) -> list[SpeechSegment]:
    """Read Whisper CLI segment offsets in milliseconds, rejecting invalid output."""
    try:
        if path.stat().st_size > 32 * 1024 * 1024:
            raise ValueError("Transcript output exceeds 32 MiB")
        output = json.loads(path.read_text(encoding="utf-8"))
        entries = output["transcription"]
        if not isinstance(entries, list):
            raise ValueError("Expected a list of segments")
        segments = []
        for entry in entries:
            offsets = entry["offsets"]
            start_ms, end_ms, text = offsets["from"], offsets["to"], entry["text"]
            if (
                type(start_ms) is not int
                or type(end_ms) is not int
                or not 0 <= start_ms <= end_ms < 2**63
                or not isinstance(text, str)
            ):
                raise ValueError("Invalid speech segment")
            if text.strip():
                segments.append(SpeechSegment(start_ms, end_ms, text.strip()))
        return sorted(segments, key=lambda segment: segment.start_ms)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise OSError("Whisper did not produce a readable transcript.") from error


def run_local_tool(command: tuple[str, ...], cancel: threading.Event, failure: str) -> bool:
    """Wait for a local process, terminating it promptly when cancellation is requested."""
    if cancel.is_set():
        return False
    try:
        with subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        ) as process:
            while process.poll() is None:
                if cancel.wait(0.1):
                    process.terminate()
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        process.kill()
                    return False
            if process.returncode:
                raise OSError(failure)
    except FileNotFoundError as error:
        raise OSError("Install ffmpeg and whisper-cli and make them available on PATH.") from error
    return not cancel.is_set()


def transcribe_video(
    video: Path, model: Path, cancel: threading.Event, progress: Callable[[str], None]
) -> list[SpeechSegment] | None:
    """Extract the first local audio track and run multilingual Whisper without downloads."""
    ffmpeg, whisper = media_executable("ffmpeg"), media_executable("whisper-cli")
    if ffmpeg is None or whisper is None:
        raise OSError("Use Download Whisper setup, or install ffmpeg and whisper-cli on PATH.")
    with TemporaryDirectory(prefix="pidx-transcript-") as directory:
        audio = Path(directory) / "audio.wav"
        output = Path(directory) / "transcript"
        progress("Extracting audio…")
        if not run_local_tool(
            (
                ffmpeg,
                "-v",
                "error",
                "-copyts",
                "-start_at_zero",
                *LOCAL_VIDEO_INPUT_OPTIONS,
                "-i",
                str(video),
                "-map",
                "0:a:0",
                "-af",
                "aresample=async=1:first_pts=0",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(audio),
            ),
            cancel,
            "Could not extract audio. The video may have no audio track.",
        ):
            return None
        progress("Transcribing with Whisper…")
        if not run_local_tool(
            (whisper, "-m", str(model), "-f", str(audio), "-l", "auto", "-oj", "-of", str(output)),
            cancel,
            "Whisper could not transcribe this clip. Check that the model is a whisper.cpp model.",
        ):
            return None
        return read_whisper_segments(output.with_suffix(".json"))
