"""Install pinned local Whisper tools and weights after an explicit download action."""

import fcntl
import platform
import shutil
import tarfile
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.request import build_opener
from uuid import uuid4

from focal.ai.model_catalog import DownloadProgress, HTTPSRedirects, download_payload, file_digest
from focal.ai.whisper import run_local_tool
from focal.core.media_tools import MEDIA_EXECUTABLES, WHISPER_MODEL, whisper_setup_root


@dataclass(frozen=True)
class SetupArtifact:
    """Identify a fixed upstream payload by artifact name, exact size, and SHA-256."""

    url: str
    size: int
    sha256: str


WHISPER_RELEASE = "https://github.com/ggml-org/whisper.cpp/releases/download/b5907"
FFMPEG_RELEASE = (
    "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/autobuild-2026-11-30-12-45"
)
# The upstream project retains month-end builds longer than daily builds.
FFMPEG_BUILD = "ffmpeg-n8.1.3-1018-g945159fc5b"
MODEL = SetupArtifact(
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/"
    "0b364b566045a405be7225ee1e415a073e04da77/ggml-base.bin",
    147951465,
    "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe",
)
PACKAGES = {
    "x86_64": (
        SetupArtifact(
            f"{WHISPER_RELEASE}/whisper-bin-ubuntu-x64.tar.gz",
            10413708,
            "a6199027fe5b4239c84171d2bca4c0ff44ec86a515494d5a39b237b212d429bd",
        ),
        SetupArtifact(
            f"{FFMPEG_RELEASE}/{FFMPEG_BUILD}-linux64-lgpl-8.1.tar.xz",
            56481012,
            "254dbd9798cfd2248168239121a3385f06c6d41919051ebe11a5317c2ac2af5e",
        ),
    ),
    "aarch64": (
        SetupArtifact(
            f"{WHISPER_RELEASE}/whisper-bin-ubuntu-arm64.tar.gz",
            4623550,
            "da2e86ac058e1db0281167355428665b82c0d92e4506d186a3894bec55ceefef",
        ),
        SetupArtifact(
            f"{FFMPEG_RELEASE}/{FFMPEG_BUILD}-linuxarm64-lgpl-8.1.tar.xz",
            48715608,
            "7bb6b61d7b6883f65ad77a674872e2884cbac6de4537bea9d7c99c99642c207c",
        ),
    ),
}


def setup_download_size() -> int | None:
    """Return the full download size on supported desktop Linux platforms."""
    packages = PACKAGES.get(platform.machine())
    if platform.system() != "Linux" or packages is None:
        return None
    return MODEL.size + sum(package.size for package in packages)


def extract_setup_archive(
    archive_path: Path, destination: Path, package: str, cancel: threading.Event
) -> None:
    """Extract only selected tools, internal runtime libraries, and upstream notices."""
    suffix = ".tar.gz" if package == "whisper" else ".tar.xz"
    folder = archive_path.name.removesuffix(suffix)
    filenames = (
        {"whisper-cli", "LICENSE"}
        if package == "whisper"
        else {"bin/ffmpeg", "bin/ffprobe", "LICENSE.txt", "README.txt"}
    )
    seen: set[PurePosixPath] = set()
    selected: list[tarfile.TarInfo] = []
    size = 0
    with tarfile.open(archive_path) as archive:
        for member in archive:
            if cancel.is_set():
                raise CancelledError("Whisper setup cancelled")
            member_path = PurePosixPath(member.name)
            size += member.size
            if (
                len(seen) >= 2048
                or size > 512 * 1024**2
                or member_path.is_absolute()
                or ".." in member_path.parts
                or member_path in seen
                or not member_path.parts
                or member_path.parts[0] != folder
                or not (member.isfile() or member.isdir() or member.issym())
            ):
                raise ValueError("Unsafe file in the Whisper setup archive.")
            seen.add(member_path)
            relative = member_path.relative_to(folder).as_posix()
            library = (
                package == "whisper"
                and "/" not in relative
                and relative.startswith("lib")
                and ".so" in relative
            )
            if member.issym() and (
                not library
                or not member.linkname
                or member.linkname in (".", "..")
                or PurePosixPath(member.linkname).name != member.linkname
                or not member.linkname.startswith("lib")
                or ".so" not in member.linkname
            ):
                raise ValueError("Unsafe library link in the Whisper setup archive.")
            if relative in filenames or library:
                selected.append(member)
        for member in selected:
            if cancel.is_set():
                raise CancelledError("Whisper setup cancelled")
            archive.extract(member, destination, filter="data")
    (destination / folder).rename(destination / package)


class WhisperSetup:
    """Stage and activate a per-user CPU Whisper setup without changing system tools."""

    def __init__(self, root: Path | None = None, opener: Callable | None = None) -> None:
        """Bind private storage and an optional injected HTTPS transport for tests."""
        self.root = root if root is not None else whisper_setup_root()
        self.opener = opener or build_opener(HTTPSRedirects()).open

    def install(self, cancel: threading.Event, progress: Callable[[str], None]) -> Path | None:
        """Reuse or activate a full setup, returning its default model path on success."""
        if setup_download_size() is None:
            raise OSError("Automatic setup is available on desktop Linux x86-64 and ARM64.")
        try:
            if cancel.is_set():
                return None
            self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.root.chmod(0o700)
            with (self.root / ".install.lock").open("a") as lock:
                while not cancel.is_set():
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        progress("Waiting for another Whisper setup…")
                        cancel.wait(0.1)
                        continue
                    current = self.root / "current"
                    model = current / WHISPER_MODEL
                    progress("Checking installed Whisper files…")
                    if (
                        model.is_file()
                        and model.stat().st_size == MODEL.size
                        and all((current / path).is_file() for path in MEDIA_EXECUTABLES.values())
                        and file_digest(model, cancel) == MODEL.sha256
                        and self._check_tools(current, cancel)
                    ):
                        return model.resolve()
                    return self._install(cancel, progress)
        except CancelledError:
            return None
        return None

    @staticmethod
    def _check_tools(directory: Path, cancel: threading.Event) -> bool:
        """Probe loaded executables and libraries with version flags, without opening media."""
        for name, path in MEDIA_EXECUTABLES.items():
            flag = "--version" if name == "whisper-cli" else "-version"
            try:
                if not run_local_tool(
                    (str(directory / path), flag), cancel, f"{name} failed its version check."
                ):
                    return False
            except OSError:
                return False
        return True

    def _install(self, cancel: threading.Event, progress: Callable[[str], None]) -> Path | None:
        """Verify release payloads and publish a complete generation with one pointer swap."""
        whisper, ffmpeg = PACKAGES[platform.machine()]
        with tempfile.TemporaryDirectory(prefix=".whisper-", dir=self.root) as work:
            staging = Path(work)
            ready = staging / "ready"
            ready.mkdir(mode=0o700)
            for artifact, title, package in (
                (MODEL, "Whisper Base model", ""),
                (whisper, "Whisper tools", "whisper"),
                (ffmpeg, "FFmpeg tools", "ffmpeg"),
            ):
                if cancel.is_set():
                    return None
                destination = (
                    staging / artifact.url.rsplit("/", 1)[1] if package else ready / WHISPER_MODEL
                )

                def report(update: DownloadProgress, label: str = title) -> None:
                    """Forward byte progress for the current synchronous release download."""
                    progress(
                        f"Downloading {label} · {update.received / 1024**2:.0f} of {update.total / 1024**2:.0f} MiB"
                    )

                download_payload(
                    artifact.url,
                    destination,
                    artifact.size,
                    artifact.sha256,
                    cancel,
                    report,
                    self.opener,
                )
                if package and not cancel.is_set():
                    progress(f"Preparing {title}…")
                    extract_setup_archive(destination, ready, package, cancel)
                    destination.unlink()
            if cancel.is_set():
                return None
            progress("Checking local Whisper and FFmpeg tools…")
            runnable = self._check_tools(ready, cancel)
            if cancel.is_set():
                return None
            if not runnable:
                raise OSError(
                    "The downloaded tools could not run on this system. Use system-installed tools if available."
                )
            (ready / "SOURCES.txt").write_text(
                f"Whisper Base (MIT): {MODEL.url}\nWhisper.cpp (MIT): {whisper.url}\n"
                f"FFmpeg (LGPL build): {ffmpeg.url}\n"
                "Upstream source: https://github.com/FFmpeg/FFmpeg/tree/945159fc5b\n",
                encoding="utf-8",
            )
            generation = self.root / f"setup-{uuid4().hex}"
            pending = staging / "current"
            pending.symlink_to(generation.name, target_is_directory=True)
            if cancel.is_set():
                return None
            ready.rename(generation)
            try:
                pending.replace(self.root / "current")
            except OSError:
                shutil.rmtree(generation)
                raise
            return generation / WHISPER_MODEL
