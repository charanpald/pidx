"""Curated, pinned face-model packs and explicit, cancellable local installation."""

from __future__ import annotations

import fcntl
import hashlib
import http.client
import json
import stat
import tempfile
import threading
import time
import urllib.request
import zipfile
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

MODEL_GUIDE = (
    "https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md"
)
RELEASE = "https://github.com/deepinsight/insightface/releases/download/model-zoo"
LICENSE_NOTICE = (
    "InsightFace pretrained weights are for non-commercial research only. "
    "Other uses require appropriate separate permission. The weights are not covered by pidx's "
    "MIT license. Review the upstream terms and confirm your intended use is permitted."
)
BLOCK = 256 * 1024
MAX_MODEL_BYTES = 512 * 1024 * 1024
ADAFACE_PRESET_ID = "adaface_ir101"


@dataclass(frozen=True)
class ModelFile:
    """Describe one independently pinned ONNX download for a face preset."""

    filename: str
    url: str
    size: int
    sha256: str


@dataclass(frozen=True)
class ModelPreset:
    """Describe pinned downloads, expected assets, and weight-license information."""

    id: str
    title: str
    description: str
    archive_size: int
    sha256: str
    detector: str
    recognizer: str
    files: tuple[ModelFile, ...] = ()
    license_notice: str = LICENSE_NOTICE
    license_url: str = MODEL_GUIDE
    detector_license_url: str = ""

    @property
    def url(self) -> str:
        """Return the pinned HTTPS release location for this model artifact."""
        return f"{RELEASE}/{self.id}.zip"

    @property
    def size_label(self) -> str:
        """Format the total pinned download size for the license acknowledgement UI."""
        size = sum(file.size for file in self.files) if self.files else self.archive_size
        return f"{size / 1024**2:.0f} MiB"


UNIFACE_RELEASE = (
    "https://huggingface.co/yakhyo/uniface-weights/resolve/ec6221554255eb07731c5428e599b7f21dc169ec"
)


# Official model-zoo release digests/sizes checked on 2026-11-21. No ranking claim is made.
PRESETS = (
    ModelPreset(
        "buffalo_l",
        "Buffalo L · Recommended",
        "SCRFD-10GF detector + ResNet50 recognizer. "
        "The standard starting point; more recognition capacity than the small option.",
        288621354,
        "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f",
        "det_10g.onnx",
        "w600k_r50.onnx",
    ),
    ModelPreset(
        "buffalo_sc",
        "Buffalo SC · Small",
        "SCRFD-500MF detector + MobileFaceNet recognizer. "
        "Compact choice for limited storage and lighter CPU workloads.",
        14969382,
        "57d31b56b6ffa911c8a73cfc1707c73cab76efe7f13b675a05223bf42de47c72",
        "det_500m.onnx",
        "w600k_mbf.onnx",
    ),
    ModelPreset(
        "antelopev2",
        "Antelope v2 · Large",
        "SCRFD-10GF detector + ResNet100 recognizer. "
        "Larger recognition network; requires more storage and compute. Accuracy depends on your photos.",
        360662982,
        "8e182f14fc6e80b3bfa375b33eb6cff7ee05d8ef7633e738d1c89021dcf0c5c5",
        "scrfd_10g_bnkps.onnx",
        "glintr100.onnx",
    ),
    ModelPreset(
        ADAFACE_PRESET_ID,
        "AdaFace IR-101 · XL",
        "SCRFD-10G detector + AdaFace IR-101 recognizer trained on WebFace12M. "
        "AdaFace is designed for recognition across different image qualities.",
        0,
        "",
        "scrfd_10g_kps.onnx",
        "adaface_ir_101.onnx",
        files=(
            ModelFile(
                "scrfd_10g_kps.onnx",
                f"{UNIFACE_RELEASE}/scrfd_10g_kps.onnx",
                16944947,
                "479027021e80ac9d99ec8dd55ad0acf474d019a5550a9aef40d433e22a269e9b",
            ),
            ModelFile(
                "adaface_ir_101.onnx",
                f"{UNIFACE_RELEASE}/adaface_ir_101.onnx",
                260704652,
                "f2eb07d03de0af560a82e1214df799fec5e09375d43521e2868f9dc387e5a43e",
            ),
        ),
        license_notice=(
            "The AdaFace and SCRFD weights are available for non-commercial research. "
            "Commercial use of AdaFace requires a license from Michigan State University. "
            "Review both sets of terms and confirm your intended use is permitted."
        ),
        license_url="https://github.com/mk-minchul/AdaFace#license",
        detector_license_url="https://huggingface.co/yakhyo/uniface-weights",
    ),
)
CATALOG = {preset.id: preset for preset in PRESETS}


@dataclass(frozen=True)
class InstalledModel:
    """Reference an acknowledged preset and its verified explicit local ONNX files."""

    preset: str
    detector: Path
    recognizer: Path


@dataclass(frozen=True)
class DownloadProgress:
    """Report the stage and byte counts of an explicitly requested installation."""

    stage: str
    received: int = 0
    total: int = 0


class HTTPSRedirects(HTTPRedirectHandler):
    """Restrict model-download redirects to HTTPS transport."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        """Permit only HTTPS redirects for explicitly initiated model downloads."""
        if urlparse(newurl).scheme != "https":
            raise ValueError("Model downloads require HTTPS redirects")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _check_cancel(cancel: threading.Event) -> None:
    """Raise cancellation before continuing an explicit model installation."""
    if cancel.is_set():
        raise CancelledError("Model installation cancelled")


def file_digest(path: Path, cancel: threading.Event) -> str:
    """Stream and hash an asset while honoring cancellation between blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK), b""):
            _check_cancel(cancel)
            digest.update(block)
    _check_cancel(cancel)
    return digest.hexdigest()


def download_payload(
    url: str,
    destination: Path,
    size: int,
    expected_sha256: str,
    cancel: threading.Event,
    report: Callable[[DownloadProgress], None],
    opener: Callable,
) -> int:
    """Fetch an explicitly requested HTTPS payload with pinned size and digest validation."""
    report(DownloadProgress("Downloading", 0, size))
    request = Request(url, headers={"User-Agent": "pidx/0.1 model installer"})
    received = 0
    digest = hashlib.sha256()
    last_report = time.monotonic()
    with opener(request, timeout=15) as response, destination.open("wb") as stream:
        if urlparse(response.geturl()).scheme != "https":
            raise ValueError("Model downloads require HTTPS")
        declared = response.headers.get("Content-Length")
        if declared is not None and int(declared) != size:
            raise ValueError("Model download size differs from the pinned release")
        while True:
            _check_cancel(cancel)
            block = response.read(BLOCK)
            if not block:
                break
            received += len(block)
            if received > size:
                raise ValueError("Model download exceeds the expected archive size")
            stream.write(block)
            digest.update(block)
            if time.monotonic() - last_report >= 0.1:
                report(DownloadProgress("Downloading", received, size))
                last_report = time.monotonic()
    if received != size or digest.hexdigest() != expected_sha256:
        raise ValueError("Model archive checksum/size mismatch; no files were installed")
    return received


def download_model_files(
    files: tuple[ModelFile, ...],
    destination: Path,
    cancel: threading.Event,
    report: Callable[[DownloadProgress], None],
    opener: Callable,
) -> None:
    """Stage pinned model files and report cumulative progress in bytes."""
    total = sum(file.size for file in files)
    completed = 0
    for file in files:

        def progress(update: DownloadProgress, offset: int = completed) -> None:
            """Report the absolute byte position for the active download."""
            report(DownloadProgress(update.stage, offset + update.received, total))

        _check_cancel(cancel)
        path = destination / file.filename
        completed += download_payload(
            file.url, path, file.size, file.sha256, cancel, progress, opener
        )
        path.chmod(0o600)


class ModelManager:
    """Network is accessed only by install() following a user download action."""

    def __init__(self, root: Path, opener: Callable | None = None) -> None:
        """Bind private preset storage and the injected urllib-compatible HTTPS opener."""
        self.root = root
        self.opener = opener or build_opener(HTTPSRedirects()).open

    def inspect(self, preset_id: str, cancel: threading.Event) -> InstalledModel | None:
        """Verify an existing local installation without fetching missing weights."""
        preset = CATALOG[preset_id]
        directory = self.root / preset.id
        if directory.is_symlink():
            return None
        try:
            manifest_path = directory / "installation.json"
            if manifest_path.is_symlink() or manifest_path.stat().st_size > 65536:
                return None
            manifest = json.loads(manifest_path.read_text())
            if manifest["preset"] != preset.id:
                return None
            hashes = manifest["files"]
            pinned_files = {file.filename: file for file in preset.files}
            if preset.files:
                if hashes != {name: file.sha256 for name, file in pinned_files.items()}:
                    return None
            elif manifest["archive_sha256"] != preset.sha256:
                return None
            for filename in (preset.detector, preset.recognizer):
                path = directory / filename
                pinned = pinned_files.get(filename)
                if (
                    path.is_symlink()
                    or not stat.S_ISREG(path.stat().st_mode)
                    or not 0 < path.stat().st_size <= MAX_MODEL_BYTES
                    or (pinned is not None and path.stat().st_size != pinned.size)
                ):
                    return None
                if file_digest(path, cancel) != hashes[filename]:
                    return None
            return InstalledModel(
                preset.id, directory / preset.detector, directory / preset.recognizer
            )
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def install(
        self,
        preset_id: str,
        cancel: threading.Event,
        report: Callable[[DownloadProgress], None] = lambda _: None,
        *,
        license_accepted: bool = False,
    ) -> InstalledModel:
        """Install explicitly acknowledged weights using verified staging and exclusive locking."""
        if not license_accepted:
            raise ValueError("Acknowledge the model-weight license before downloading")
        preset = CATALOG[preset_id]
        _check_cancel(cancel)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.root.chmod(0o700)
        # Serialize installs across processes. Waiting/cancellation never blocks the GUI thread.
        with (self.root / f".{preset.id}.lock").open("a") as lock:
            while True:
                _check_cancel(cancel)
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    report(DownloadProgress("Waiting for another model installer"))
                    cancel.wait(0.1)
            try:
                report(DownloadProgress("Checking installed files"))
                existing = self.inspect(preset.id, cancel)
                if existing is not None:
                    return existing
                return self._install(preset, cancel, report)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _install(
        self,
        preset: ModelPreset,
        cancel: threading.Event,
        report: Callable[[DownloadProgress], None],
    ) -> InstalledModel:
        """Perform the locked preset installation and atomically activate verified assets."""
        with tempfile.TemporaryDirectory(prefix=f".{preset.id}-", dir=self.root) as temporary:
            staging = Path(temporary)
            package = staging / "package"
            package.mkdir(mode=0o700)
            provenance: dict[str, str | list[str]]
            if preset.files:
                received = sum(file.size for file in preset.files)
                download_model_files(preset.files, package, cancel, report, self.opener)
                hashes = {file.filename: file.sha256 for file in preset.files}
                provenance = {"sources": [file.url for file in preset.files]}
            else:
                archive = staging / "model.zip"
                received = download_payload(
                    preset.url,
                    archive,
                    preset.archive_size,
                    preset.sha256,
                    cancel,
                    report,
                    self.opener,
                )
                report(DownloadProgress("Verifying and unpacking", received, preset.archive_size))
                hashes = self._extract(preset, archive, package, cancel)
                provenance = {"archive_sha256": preset.sha256, "source": preset.url}
            (package / "LICENSE.txt").write_text(
                f"{preset.license_notice}\n\nSource: {preset.license_url}\n"
                + (
                    f"Detector terms: {preset.detector_license_url}\n"
                    if preset.detector_license_url
                    else ""
                )
            )
            (package / "installation.json").write_text(
                json.dumps(
                    dict(
                        preset=preset.id,
                        files=hashes,
                        license_notice=preset.license_notice,
                        **provenance,
                    ),
                    indent=2,
                )
            )
            _check_cancel(cancel)
            destination = self.root / preset.id
            if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
                raise ValueError("Model installation target is not a normal directory")
            previous = staging / "previous"
            if destination.exists():
                destination.rename(previous)
            try:
                package.rename(destination)
            except OSError:
                if previous.exists():
                    previous.rename(destination)
                raise
            report(DownloadProgress("Installed", received, received))
            return InstalledModel(
                preset.id, destination / preset.detector, destination / preset.recognizer
            )

    @staticmethod
    def _extract(
        preset: ModelPreset, archive_path: Path, destination: Path, cancel: threading.Event
    ) -> dict[str, str]:
        """Extract only permitted, bounded ONNX assets from the verified archive."""
        hashes = {}
        with zipfile.ZipFile(archive_path) as archive:
            members = archive.infolist()
            for member in members:
                path = PurePosixPath(member.filename)
                if (
                    path.is_absolute()
                    or ".." in path.parts
                    or "\\" in member.filename
                    or stat.S_ISLNK(member.external_attr >> 16)
                    or member.flag_bits & 1
                ):
                    raise ValueError("Unsafe member in model archive")
            for filename in (preset.detector, preset.recognizer):
                selected = [m for m in members if PurePosixPath(m.filename).name == filename]
                if len(selected) != 1 or not 0 < selected[0].file_size <= MAX_MODEL_BYTES:
                    raise ValueError(f"Expected one valid {filename} in the model archive")
                digest = hashlib.sha256()
                received = 0
                target = destination / filename
                with archive.open(selected[0]) as source, target.open("wb") as output:
                    while True:
                        _check_cancel(cancel)
                        block = source.read(BLOCK)
                        if not block:
                            break
                        received += len(block)
                        if received > MAX_MODEL_BYTES:
                            raise ValueError("Extracted model exceeds the size limit")
                        output.write(block)
                        digest.update(block)
                target.chmod(0o600)
                hashes[filename] = digest.hexdigest()
        return hashes


@dataclass(frozen=True)
class CheckpointArtifact:
    """Describe a pinned safetensors checkpoint, companion files, and its license."""

    id: str
    url: str
    size: int
    sha256: str
    architecture: str
    license_url: str
    label: str
    image_mean: tuple[float, float, float] | None = None
    image_std: tuple[float, float, float] | None = None
    companions: tuple[ModelFile, ...] = ()
    license_name: str = "MIT"

    @property
    def files(self) -> tuple[ModelFile, ...]:
        """Return all files required for an offline installation."""
        return (ModelFile("model.safetensors", self.url, self.size, self.sha256), *self.companions)

    @property
    def total_size(self) -> int:
        """Return the total pinned download size in bytes."""
        return sum(file.size for file in self.files)


# Official repository metadata, immutable revision and LFS SHA-256 checked 2026-11-21.
CLIP_CHECKPOINT = CheckpointArtifact(
    "clip-vitb32-laion2b",
    "https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K/resolve/"
    "1a25a446712ba5ee05982a381eed697ef9b435cf/open_clip_model.safetensors",
    605143316,
    "ac4f8c4b88af6d963118cbf40ad93176d092abbedfcb752601ae1866352656e6",
    "ViT-B-32",
    "https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
    "ViT-B/32 · Fast",
)

# Immutable native OpenCLIP artifacts from official LAION metadata, checked 2026-11-28.
CLIP_VIT_B16 = CheckpointArtifact(
    "clip-vitb16-laion2b",
    "https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K/resolve/"
    "7288da5a0d6f0b51c4a2b27c624837a9236d0112/open_clip_model.safetensors",
    598516980,
    "3f25d29d3cc74e1d25d47e0593b4dd0864ced1e9b4d8e486a247ca4502f227f1",
    "ViT-B-16",
    "https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K",
    "ViT-B/16 · Balanced (default)",
)
CLIP_VIT_L14 = CheckpointArtifact(
    "clip-vitl14-laion2b",
    "https://huggingface.co/laion/CLIP-ViT-L-14-laion2B-s32B-b82K/resolve/"
    "1627032197142fbe2a7cfec626f4ced3ae60d07a/open_clip_pytorch_model.safetensors",
    1710517748,
    "7d129ed747e0ed53e82dfcc140382b51be66b56e6a9bdc3258afd2846e3bb019",
    "ViT-L-14",
    "https://huggingface.co/laion/CLIP-ViT-L-14-laion2B-s32B-b82K",
    "ViT-L/14 · Large",
    image_mean=(0.5, 0.5, 0.5),
    image_std=(0.5, 0.5, 0.5),
)
CLIP_VIT_H14 = CheckpointArtifact(
    "clip-vith14-laion2b",
    "https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K/resolve/"
    "1c2b8495b28150b8a4922ee1c8edee224c284c0c/open_clip_model.safetensors",
    3944517836,
    "0084e75319a50ad85ef45377bad5bc38f2f58824459eb690048d51c9f8863be5",
    "ViT-H-14",
    "https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
    "ViT-H/14 · XL",
)
CLIP_CHECKPOINTS = (CLIP_VIT_B16, CLIP_CHECKPOINT, CLIP_VIT_L14, CLIP_VIT_H14)

BLIP_REPO = "https://huggingface.co/Salesforce/blip-image-captioning-base"
BLIP_RELEASE = f"{BLIP_REPO}/resolve/a0ad1e4f8184ed95d6f80053778ca5b33aa31f5f"
BLIP_CAPTION = CheckpointArtifact(
    "blip-caption-base",
    f"{BLIP_RELEASE}/model.safetensors",
    989721336,
    "90f4c493dfc6f4c2152c8bfcfd52ee141055feb835eea2dceb8b9231e5dbf17c",
    "blip",
    BLIP_REPO,
    "BLIP Base",
    companions=tuple(
        ModelFile(filename, f"{BLIP_RELEASE}/{filename}", size, digest)
        for filename, size, digest in (
            (
                "config.json",
                4563,
                "f7846f82f4e2c4a2ccbab9ae8b0e44873540a271a76a1288effd078180c13a82",
            ),
            (
                "preprocessor_config.json",
                287,
                "065c10ec97edc5081fbd9655b3d9d25e2647ea6d5dab873325e88eed12d80a7d",
            ),
            (
                "special_tokens_map.json",
                125,
                "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
            ),
            (
                "tokenizer.json",
                711396,
                "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
            ),
            (
                "tokenizer_config.json",
                506,
                "5c7f96096284c55e539eff95f4451c19efc34258ddb975a4400d052b77301e5e",
            ),
            (
                "vocab.txt",
                231508,
                "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
            ),
        )
    ),
    license_name="BSD-3-Clause",
)


class CheckpointManager:
    """Verify and explicitly install a pinned local safetensors checkpoint."""

    def __init__(
        self,
        root: Path,
        artifact: CheckpointArtifact = CLIP_CHECKPOINT,
        opener: Callable | None = None,
    ) -> None:
        """Bind a pinned checkpoint, private destination, and injected HTTPS opener."""
        self.root, self.artifact = root, artifact
        self.opener = opener or build_opener(HTTPSRedirects()).open

    @property
    def path(self) -> Path:
        """Return the private local destination for the pinned checkpoint artifact."""
        return self.root / self.artifact.id / "model.safetensors"

    def inspect(self, cancel: threading.Event) -> Path | None:
        """Verify an existing local installation without fetching missing weights."""
        if not self.available():
            return None
        try:
            return (
                self.path
                if all(
                    file_digest(self.path.parent / file.filename, cancel) == file.sha256
                    for file in self.artifact.files
                )
                else None
            )
        except OSError:
            return None

    def available(self) -> bool:
        """Check local filenames and sizes without reading or trusting their contents."""
        directory = self.path.parent
        if directory.is_symlink():
            return False
        try:
            for file in self.artifact.files:
                path = directory / file.filename
                if path.is_symlink() or not path.is_file() or path.stat().st_size != file.size:
                    return False
        except OSError:
            return False
        return True

    def install(
        self,
        cancel: threading.Event,
        report: Callable[[DownloadProgress], None],
        *,
        license_accepted: bool = False,
    ) -> Path:
        """Install explicitly acknowledged weights using verified staging and exclusive locking."""
        if not license_accepted:
            raise ValueError("Acknowledge the checkpoint license before downloading")
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.root.chmod(0o700)
        with (self.root / ("." + self.artifact.id + ".lock")).open("a") as lock:
            while True:
                _check_cancel(cancel)
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    cancel.wait(0.1)
            try:
                installed = self.inspect(cancel)
                if installed is not None:
                    return installed
                with tempfile.TemporaryDirectory(prefix=".clip-", dir=self.root) as temporary:
                    package = Path(temporary) / "package"
                    package.mkdir(mode=0o700)
                    artifact = self.artifact
                    download_model_files(artifact.files, package, cancel, report, self.opener)
                    (package / "LICENSE.txt").write_text(
                        f"Model card declares {artifact.license_name}. Review usage limitations: {artifact.license_url}\n"
                    )
                    (package / "installation.json").write_text(
                        json.dumps(
                            dict(
                                source=artifact.url,
                                sha256=artifact.sha256,
                                architecture=artifact.architecture,
                            )
                        )
                    )
                    _check_cancel(cancel)
                    destination = self.path.parent
                    if destination.is_symlink() or (
                        destination.exists() and not destination.is_dir()
                    ):
                        raise ValueError("Checkpoint installation target is not a normal directory")
                    previous = Path(temporary) / "previous"
                    if destination.exists():
                        destination.rename(previous)
                    try:
                        package.rename(destination)
                    except OSError:
                        if previous.exists():
                            previous.rename(destination)
                        raise
                    report(DownloadProgress("Installed", artifact.total_size, artifact.total_size))
                    return self.path
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
