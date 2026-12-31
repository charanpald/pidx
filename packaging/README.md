# Linux release builds

pidx provides wheel/source distributions and a relocatable **base AppDir/AppImage**. The base
standalone build includes Python, Qt, catalog features and offline place browsing. It intentionally omits optional
face/OpenCLIP/FAISS libraries; use a Python installation with the optional extras for AI, or build the
AI profile below. No distribution contains pretrained model weights. All downloads remain explicit.

## Python installation and desktop launcher

Use Python 3.12+ on Linux. See the root README for runtime system libraries and optional AI setup.

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[dev,release]'
.venv/bin/pidx --version
.venv/bin/pidx --install-desktop
.venv/bin/pidx
```

`--install-desktop` explicitly writes only the user's XDG applications entry and scalable icon.
The command uses the absolute interpreter path, so no graphical-session PATH edit is required.
Run it again after moving/recreating a venv. It does not register file associations or import folders.
To remove integration, remove `io.github.pidx.img.desktop` from your user applications
folder and `pidx.svg` from `icons/hicolor/scalable/apps`. Catalog and originals are unaffected.

## Upgrading the application name

`pidx` is the primary command; `focal` remains an alias. Existing Python/AppImage catalogs, caches,
model installations and preferences keep their legacy `focal` storage paths and format identifiers.
The Python distribution is now `pidx-photos`. If `img-photos` is already installed in the same
environment, uninstall it before installing `pidx-photos` so both distributions do not own the same
package files. Uninstalling the old distribution leaves your library in place.

After running `pidx --install-desktop`, any previous `io.github.img_photos.img.desktop` or
`io.github.focal_photos.Focal.desktop` entry may be removed from the user applications folder.

A self-built older Flatpak uses a different per-app sandbox directory. Export a catalog/asset backup
from that installation and restore it explicitly in the renamed sandbox, including selected models
if needed; retain old sandbox data until restoration is verified. Original photo paths still require
read-only grants. No automatic sandbox-data relocation or original-file changes are performed.

## Wheel and source distributions

```sh
.venv/bin/python packaging/release.py
```

This builds wheel/sdist with no isolated-build dependency downloads and writes `dist/SHA256SUMS`.
Install release build dependencies first. The sdist includes the build recipes, tests and docs;
the wheel includes the icon, map geometry, attribution and embedded migrations. An example of the
tested base build environment is pinned in `packaging/constraints-release.txt`:

```sh
python3 -m venv .release-venv
.release-venv/bin/pip install -c packaging/constraints-release.txt -e '.[release]'
```

Constraints pin the tested dependency versions, not operating-system libraries or bit-for-bit output.
For offline builds, supply previously downloaded wheels with `pip --no-index --find-links ...`.
No project build script downloads model weights, updates a remote release or publishes artifacts.

## AppDir and AppImage

Build on the **oldest Linux/glibc baseline you support**. A PyInstaller bundle does not make a newer
glibc compatible with older distributions. CI targets Ubuntu 24.04/Python 3.12; the local development
artifact was tested only on its build host. Use a clean base environment to avoid accidental optional
libraries. Wayland/X11 and graphics/font dependencies still require a functioning host desktop.
On Ubuntu 24.04, install `libpulse0` and `libva-drm2` alongside the Qt graphics packages before
building so PyInstaller can resolve the native Qt Multimedia dependencies.

```sh
.release-venv/bin/python packaging/build_appdir.py --output dist/pidx-0.1.0.AppDir
QT_QPA_PLATFORM=offscreen dist/pidx-0.1.0.AppDir/AppRun --smoke-test
```

The builder refuses to overwrite an existing AppDir. It includes shared Qt libraries, third-party
license notices, the Python license, installed-environment inventory and build platform/profile
information. The directory remains inspectable and its shared libraries replaceable. Preserve these
notices when redistributing. Check third-party licensing before distributing an AI-enabled build.

To produce a type-2 AppImage, obtain an official `appimagetool` and matching architecture runtime
on a connected build machine, verify upstream checksums and pass both local files explicitly:

```sh
APPIMAGE_EXTRACT_AND_RUN=1 .release-venv/bin/python packaging/build_appdir.py \
  --output dist/pidx-0.1.0.AppDir \
  --appimagetool /absolute/path/appimagetool.AppImage \
  --runtime-file /absolute/path/runtime-x86_64
```

This produces `dist/pidx-0.1.0-x86_64.AppImage` and its SHA-256 file, with compression limited to two
workers. Neither build-tool discovery nor runtime fetching happens implicitly. Use a fresh output
path if an AppDir already exists. See the [AppImage tool](https://github.com/AppImage/appimagetool)
and [AppDir specification](https://docs.appimage.org/reference/appdir.html) for tool/runtime details.

```sh
chmod +x dist/pidx-0.1.0-x86_64.AppImage
./dist/pidx-0.1.0-x86_64.AppImage --version
./dist/pidx-0.1.0-x86_64.AppImage --install-desktop
./dist/pidx-0.1.0-x86_64.AppImage
```

For hosts without working FUSE, prefix commands with `APPIMAGE_EXTRACT_AND_RUN=1`. For a manual
extraction, use `--appimage-extract`, keep the extracted directory in a permanent location and run
its `AppRun`. Installing the desktop entry from an AppImage records its persistent image path, rather
than its temporary mount. Moving the image requires rerunning desktop installation. Frozen restarts
relaunch the bundled executable without Python `-m` arguments.

An optional `--with-ai` build profile requires installed `.[faces,semantic,vector,release]` dependencies.
It collects optional runtime libraries and OpenCLIP data, including the local tokenizer. It can be
several GiB and is **not claimed as validated here**. Do not distribute it as tested without exercising
real provider startup, generated ONNX/OpenCLIP fixtures, license notices and target-host GPU/CPU paths.
Model weights remain user-selected and separately licensed.

## Flatpak recipe — not yet runtime-validated

`flatpak/io.github.pidx.img.json` packages the above versioned AppDir against the Freedesktop
25.08 runtime. Build the AppDir on Ubuntu 24.04 (or a compatible older baseline) first; an arbitrary
new-host AppDir is not guaranteed to run against that runtime. Install the matching SDK/runtime with
Flatpak on the build host before running:

```sh
flatpak-builder --user --force-clean build/flatpak packaging/flatpak/io.github.pidx.img.json
flatpak-builder --user --install --force-clean build/flatpak packaging/flatpak/io.github.pidx.img.json
flatpak run io.github.pidx.img
```

The PulseAudio socket provides video sound through PulseAudio or PipeWire's PulseAudio service.
No network permission or broad home-directory access is granted. Pictures is read-only; additional
photo/model locations require explicit user filesystem grants, for example a read-only override for
an absolute directory. User-initiated model downloading also requires an explicit network override;
use local weights for offline operation. Sandboxed XDG data/cache are separate from an unsandboxed
installation. The manifest and AppStream metadata are provided, but Flatpak tools are unavailable in
the current development environment, so no Flatpak bundle or Flathub acceptance is claimed.

## Validation and release checklist

```sh
QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q
.venv/bin/ruff check src tests packaging
.venv/bin/black --check src tests packaging
.venv/bin/mypy src/focal tests packaging
.venv/bin/python packaging/check_conventions.py
.venv/bin/actionlint
desktop-file-validate packaging/pidx.desktop
QT_QPA_PLATFORM=offscreen .venv/bin/pidx --smoke-test
.venv/bin/python tests/benchmark_catalog.py --count 100000
```

`--smoke-test` uses temporary XDG storage and closes after startup workers finish; it does not open
or migrate the user's existing library. `.github/workflows/checks.yml` runs base tests on Python
3.12/3.13/3.14 and builds/smoke-tests a base AppDir. CI configuration is present; remote CI execution
is not claimed unless a workflow run actually completes. Optional real-provider tests skip when
those libraries are absent and use generated weights when installed. No pretrained download is needed.

Before publishing, manually validate Wayland/X11 rendering, keyboard/screen-reader behavior, source
preservation, source/wheel installs, image decoding, permissions, folder watches and staged backup
restoration on Ubuntu/Debian, Fedora and Arch. Record the oldest glibc baseline, checksum/sign releases,
and verify any optional AI profile separately. These cross-distribution checks remain outstanding.
