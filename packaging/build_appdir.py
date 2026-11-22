"""Build a relocatable Linux AppDir; requires the release extra, never downloads weights."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_ID = "io.github.img_photos.img"
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]


def build(output: Path, with_ai: bool = False) -> Path:
    """Bundle the selected installed runtime profile into a new Linux AppDir, excluding model weights."""
    if sys.platform != "linux":
        raise RuntimeError("AppDir builds require Linux")
    if with_ai:
        missing = [
            name
            for name in (
                "torch",
                "open_clip",
                "insightface",
                "onnxruntime",
                "cv2",
                "faiss",
                "safetensors",
            )
            if importlib.util.find_spec(name) is None
        ]
        if missing:
            raise RuntimeError(
                "Install optional AI build dependencies first: " + ", ".join(missing)
            )
    output = output.resolve()
    if output.exists():
        raise ValueError("Output already exists; choose a new AppDir path")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".focal-build-", dir=output.parent) as directory:
        stage = Path(directory)
        command = [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--onedir",
            "--name",
            "img",
            "--paths",
            str(ROOT / "src"),
            "--distpath",
            str(stage / "frozen"),
            "--workpath",
            str(stage / "work"),
            "--specpath",
            str(stage),
            "--collect-data",
            "focal",
            "--copy-metadata",
            "img-photos",
            "--hidden-import",
            "sqlalchemy.dialects.sqlite",
        ]
        if with_ai:
            for package in (
                "insightface",
                "onnxruntime",
                "cv2",
                "open_clip",
                "safetensors",
                "faiss",
            ):
                command.extend(["--collect-all", package])
            command.extend(["--copy-metadata", "open_clip_torch"])
        else:
            for package in (
                "torch",
                "torchvision",
                "open_clip",
                "insightface",
                "onnx",
                "onnxruntime",
                "cv2",
                "faiss",
                "numpy",
                "scipy",
                "safetensors",
                "pillow_heif",
            ):
                command.extend(["--exclude-module", package])
        command.append(str(ROOT / "packaging/entrypoint.py"))
        subprocess.run(command, check=True, cwd=ROOT)
        appdir = stage / "img.AppDir"
        shutil.copytree(stage / "frozen/img", appdir / "usr/bin")
        shutil.copy2(ROOT / "packaging/appimage/AppRun", appdir / "AppRun")
        (appdir / "AppRun").chmod(0o755)
        shutil.copy2(ROOT / "resources/icons/img.svg", appdir / "img.svg")
        (appdir / ".DirIcon").symlink_to("img.svg")
        shutil.copy2(ROOT / "packaging/img.desktop", appdir / f"{APP_ID}.desktop")
        shutil.copy2(ROOT / "packaging/io.github.img_photos.img.metainfo.xml", appdir)
        metadata_dir = appdir / "usr/share/metainfo"
        metadata_dir.mkdir(parents=True)
        shutil.copy2(ROOT / "packaging/io.github.img_photos.img.metainfo.xml", metadata_dir)
        license_dir = appdir / "usr/share/licenses/img"
        license_dir.mkdir(parents=True)
        shutil.copy2(ROOT / "LICENSE", license_dir / "LICENSE")
        # Keep license notices alongside the shared libraries; AppDir remains unpackable/relinkable.
        for distribution in importlib.metadata.distributions():
            for entry in distribution.files or []:
                if any(
                    part.lower() in {"licenses", "license", "copying", "copyright"}
                    or part.lower().startswith(("license.", "copying."))
                    for part in entry.parts
                ):
                    source = Path(str(distribution.locate_file(entry)))
                    if source.is_file():
                        target = (
                            license_dir
                            / "third-party"
                            / distribution.metadata["Name"]
                            / Path(*(part for part in entry.parts[-3:] if part not in {"..", "."}))
                        )
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(source, target)
        python_license = Path(sysconfig.get_path("stdlib")) / "LICENSE.txt"
        if python_license.is_file():
            shutil.copy2(python_license, license_dir / "PYTHON-LICENSE.txt")
        with (stage / "requirements.txt").open("w") as requirements:
            subprocess.run(
                [sys.executable, "-m", "pip", "freeze", "--all"], stdout=requirements, check=True
            )
        shutil.copy2(stage / "requirements.txt", license_dir / "build-environment.txt")
        (appdir / "build-info.json").write_text(
            json.dumps(
                {
                    "python": platform.python_version(),
                    "machine": platform.machine(),
                    "libc": platform.libc_ver(),
                    "ai_dependencies": with_ai,
                    "weights_included": False,
                    "profile": "ai" if with_ai else "base",
                },
                indent=2,
            )
            + "\n"
        )
        appdir.replace(output)
    return output


def main() -> None:
    """Build a local AppDir and optionally generate an AppImage using explicitly supplied offline tools."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / f"dist/img-{VERSION}.AppDir")
    parser.add_argument(
        "--with-ai",
        action="store_true",
        help="Bundle installed optional AI libraries; requires faces,semantic,vector extras",
    )
    parser.add_argument("--appimagetool", type=Path, help="Explicit local appimagetool executable")
    parser.add_argument(
        "--runtime-file",
        type=Path,
        help="Explicit local type-2 runtime; required for offline AppImage generation",
    )
    args = parser.parse_args()
    if bool(args.appimagetool) != bool(args.runtime_file):
        parser.error(
            "Provide both --appimagetool and --runtime-file to build an AppImage without implicit downloads"
        )
    output = build(args.output, args.with_ai)
    print(output)
    if args.appimagetool:
        image = output.parent / f"img-{VERSION}-{platform.machine()}.AppImage"
        if image.exists():
            raise ValueError("AppImage output already exists")
        temporary_image = image.with_suffix(".AppImage.partial")
        subprocess.run(
            [
                str(args.appimagetool.resolve()),
                "--mksquashfs-opt=-processors",
                "--mksquashfs-opt=2",
                "--runtime-file",
                str(args.runtime_file.resolve()),
                str(output),
                str(temporary_image),
            ],
            check=True,
        )
        temporary_image.replace(image)
        value = hashlib.sha256()
        with image.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                value.update(block)
        image.with_suffix(image.suffix + ".sha256").write_text(
            f"{value.hexdigest()}  {image.name}\n"
        )
        print(image)


if __name__ == "__main__":
    main()
