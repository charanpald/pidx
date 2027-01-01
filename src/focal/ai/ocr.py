"""Recognize English text using the locally installed Tesseract executable and data."""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryFile

from PIL import Image, ImageOps

from focal.ai.model_catalog import file_digest
from focal.core.images import MAX_DECODE_BYTES

OCR_INSTALL_HINT = (
    "Install Tesseract and its English language data to recognize text on this device."
)
OCR_TEXT_LIMIT = 128 * 1024
FLATPAK_INFO = Path("/.flatpak-info")
HOST_ROOT = Path("/run/host")
HOST_TESSERACT = Path("/usr/bin/tesseract")


@dataclass(frozen=True)
class TesseractCommand:
    """Pair a runnable command with the paths used to verify its executable and data."""

    args: tuple[str, ...]
    executable: Path
    host_root: Path | None = None

    def visible_path(self, path: Path) -> Path:
        """Locate the engine's absolute path within the current process's filesystem."""
        return path if self.host_root is None else self.host_root / path.relative_to("/")


def tesseract_command() -> TesseractCommand | None:
    """Prefer a local executable, then look for host Tesseract in a Flatpak environment."""
    if executable := shutil.which("tesseract"):
        path = Path(executable).absolute()
        return TesseractCommand((str(path),), path)
    if not FLATPAK_INFO.is_file() or not (spawn := shutil.which("flatpak-spawn")):
        return None
    host_executable = HOST_ROOT / HOST_TESSERACT.relative_to("/")
    if not host_executable.is_file():
        return None
    return TesseractCommand(
        (spawn, "--host", "--watch-bus", "--clear-env", "--directory=/", str(HOST_TESSERACT)),
        host_executable,
        HOST_ROOT,
    )


def tesseract_available() -> bool:
    """Report whether a local or host Tesseract executable is visible."""
    return tesseract_command() is not None


class TesseractOCR:
    """Run one bounded OCR process per oriented still image, with no network access."""

    def __init__(self, cancel: threading.Event) -> None:
        """Resolve local English data and fingerprint it together with the executable."""
        engine = tesseract_command()
        if engine is None:
            raise OSError(OCR_INSTALL_HINT)
        self.engine = engine
        if cancel.is_set():
            raise CancelledError
        try:
            result = subprocess.run(
                (*engine.args, "--list-langs"),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError) as error:
            if engine.host_root is not None:
                raise OSError(
                    "This Flatpak could not run the host Tesseract. Open pidx outside Flatpak "
                    "or use Tesseract installed in its runtime."
                ) from error
            raise OSError(f"Could not start Tesseract. {OCR_INSTALL_HINT}") from error
        header, _, languages = result.stdout.partition("\n")
        directory = re.search(r'"([^"\n]+)"', header)
        if "eng" not in languages.splitlines() or directory is None:
            raise OSError(OCR_INSTALL_HINT)
        self.data_directory = Path(directory[1])
        if not self.data_directory.is_absolute():
            raise OSError("Tesseract reported an invalid language data directory.")
        data = engine.visible_path(self.data_directory / "eng.traineddata")
        if not data.is_file():
            raise OSError(OCR_INSTALL_HINT)
        versions = f"{file_digest(engine.executable, cancel)}:{file_digest(data, cancel)}"
        self.model_fingerprint = "tesseract-eng-v1:" + hashlib.sha256(versions.encode()).hexdigest()

    def recognize(self, path: Path, cancel: threading.Event) -> str:
        """Return plain text from page-layout OCR, terminating early on cancellation."""
        if cancel.is_set():
            raise CancelledError
        with TemporaryFile() as page_file, TemporaryFile() as text_file:
            with Image.open(path) as source:
                if source.width * source.height * 4 > MAX_DECODE_BYTES:
                    raise OSError("Image exceeds the 512 MiB OCR decode limit.")
                source.draft("RGB", (4096, 4096))
                with ImageOps.exif_transpose(source) as image:
                    image.thumbnail((4096, 4096))
                    with (
                        image.convert("RGBA") as rgba,
                        Image.new("RGB", image.size, "white") as page,
                    ):
                        page.paste(rgba, mask=rgba.getchannel("A"))
                        page.save(page_file, format="PNG")
            if cancel.is_set():
                raise CancelledError
            # Stream through descriptors that Flatpak can forward without sharing sandbox paths.
            page_file.seek(0)
            command = (
                *self.engine.args,
                "stdin",
                "stdout",
                "--tessdata-dir",
                str(self.data_directory),
                "-l",
                "eng",
                "--psm",
                "3",
            )
            with subprocess.Popen(
                command,
                stdin=page_file,
                stdout=text_file,
                stderr=subprocess.DEVNULL,
            ) as process:
                deadline = time.monotonic() + 90
                try:
                    while process.poll() is None:
                        if cancel.wait(0.1):
                            raise CancelledError
                        if time.monotonic() >= deadline:
                            raise OSError("Text recognition exceeded 90 seconds for this image.")
                finally:
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            process.kill()
                if process.returncode != 0:
                    raise OSError("Tesseract could not recognize text in this image.")
            text_file.seek(0)
            return text_file.read(OCR_TEXT_LIMIT).decode("utf-8", errors="replace").strip()
