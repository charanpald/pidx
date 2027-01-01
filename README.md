# pidx

pidx is a private photo and video library for Linux. Add the folders where you already keep your media,
then browse them by date or place, organize them into albums, and review duplicates side by side.
Your original files stay right where they are, untouched.

With optional AI features, you can find photos by describing what you remember, like “a dog
running on the beach.” pidx can also group photos of the same person so you can name them and
browse their pictures together. It can suggest tags, too, and you choose which ones to keep.

Search and face recognition run on your computer, and your photos stay there. pidx works
offline, requires no account, and collects no telemetry. If you choose to download an AI
model through pidx, it only starts when you ask.

[Read the pidx user guide](docs/index.md) for installation, everyday use, and optional AI setup.

## Screenshots

Both screenshots show pidx using a demo catalog of generated landscape illustrations.

### Photo library

![pidx All Photos with 12 sample images and Trash at the bottom of the library navigation](docs/screenshots/library.png)

### Photo viewer

![pidx photo viewer displaying a sample landscape with navigation, zoom, rotation, full-screen, and favorite controls](docs/screenshots/viewer.png)

## Install and run

Use Python 3.12 or newer with venv/pip. On Debian/Ubuntu the host packages typically include
`python3-venv libegl1 libgl1 libxkbcommon-x11-0 libxcb-cursor0 libpulse0 libva-drm2`.
Fedora and Arch provide equivalent Qt graphics and multimedia runtime libraries. Qt supports Wayland
and X11 when the corresponding platform plugins and host libraries are available. Install the `ffmpeg`
package for video indexing and ExifTool for richer image metadata.

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pidx
```

Install optional HEIF indexing with `.venv/bin/pip install -e '.[heif]'`. Viewer HEIF support also
uses the optional Pillow codec when the Qt image plugin is unavailable. JPEG, PNG, WebP and TIFF indexing use Pillow; RAW is not
implemented. Basic photo browsing requires no model weights. No account, root permission or runtime network connection is needed.
Install dependencies on a connected machine first; use pip wheel bundles for offline installation.

Choose **File → Add folder…** or drop a directory into the window. Use **File → Rescan folders**
to reconcile new, modified and missing files. **Search** in the sidebar provides semantic and
structured search. Double-click or press Enter to open a photo in the main window. Click **Back**
to return to the gallery. The wheel zooms, dragging pans,
and arrow keys navigate all matching photos, including unloaded pages. Click **Full screen** or press
F11 to toggle full screen. Escape returns to the windowed viewer. Right-click an open photo to
toggle its favorite status, copy its file path, view its file properties and EXIF, open it in an
external editor or reveal it in the file manager. Rotation affects the view only.
Right-click a gallery thumbnail for favorites, album membership and catalog Trash actions.
Choose **System**, **Light** or **Dark** in **File → Settings → Appearance**. Folders are monitored by
default, with periodic reconciliation. Discovery and indexing run in the background with a progress
bar. Cancel indexing stops after the current file; completed records remain usable.

## Desktop and release builds

Run `.venv/bin/pidx --install-desktop` to add a per-user application-menu launcher with the bundled
icon and an absolute executable path. `--version` prints the version; `--smoke-test` checks startup in
temporary storage. **File**, **View** and **Help** menus expose keyboard shortcuts and About information.
Use Ctrl+O to add folders, Ctrl+F to open Search, Ctrl+, for settings and F1 for keyboard help. The
Places view supports keyboard navigation and searching by city, town or region. Use **View → Show
sidebar** or F9 to toggle library navigation. pidx remembers your choice.

Wheel/source and Linux AppDir/AppImage build scripts, tested base dependency constraints, an offline
Flatpak recipe and CI are included. The base standalone build omits optional AI libraries; use the
Python installation for the tested face/semantic integrations. See [release instructions](packaging/README.md)
for artifacts, desktop installation, optional AI bundling and outstanding distribution validation.
See [performance measurements](docs/PERFORMANCE.md) for the synthetic 100,000-row catalog benchmark.

## Face recognition

Optional face-inference dependencies are installed with `.venv/bin/pip install -e '.[faces]'`.
Open **Settings → AI Models → Face settings**, choose **Buffalo L**, **Buffalo SC**, **Antelope v2**,
or **AdaFace IR-101 · XL** for matching across image qualities,
acknowledge the weight license, and click **Download & use**, then **Save** to start indexing.
A custom ONNX-file option remains available. No weights are
bundled or downloaded automatically. Naming, merge/split, confirm/reject, ignore/restore and person
photo filtering are available. **Minimum faces per person** defaults to
three; smaller automatic groups can be reviewed using **Settings → AI Models → Show ignored groups**.

Follow the [model setup, licensing and correction guide](docs/FACES.md) before enabling recognition.
Model licenses differ from the application's MIT license. Face matches can be wrong and require review.

## Semantic search and tags

Install CPU-only PyTorch first if desired, then `.venv/bin/pip install -e '.[semantic,vector]'`.
Open **Settings → AI Models → Search & tag settings**, review the model card, explicitly **Download & use** the
OpenCLIP checkpoint (or select a matching local safetensors checkpoint), save and choose **Index library**.
Search natural-language concepts and combine them with people, date, tag, favorite, camera and album
filters. Metadata-only search needs no ML model. Missing FAISS uses a slower streaming fallback.

Existing manual tags and accepted/rejected decisions survive reprocessing. Similarity scores
are relevance estimates, not proof of image contents. See [docs/SEARCH.md](docs/SEARCH.md) for setup,
licensing, filters, recovery and limitations.

## Local storage and safety

pidx retains the previous `focal` storage directories, settings keys, cache markers and internal
Python package so existing catalogs, model installations and preferences continue to work.
The `pidx` command is primary; `focal` remains a compatibility alias.


Catalog: `$XDG_DATA_HOME/focal/library.sqlite` (default `~/.local/share/focal`).
Thumbnails: `$XDG_CACHE_HOME/focal/thumbnails` (default `~/.cache/focal`).
Theme uses Qt settings under `$XDG_CONFIG_HOME/focal` (default `~/.config/focal`).
Photo files are never moved, rewritten or deleted. Missing originals are hidden but catalog rows
remain. Catalog Trash hides entries and allows restoring them without deleting originals. Settings
provides disk-cache controls, background concurrency, folder watches, job recovery/retry, and catalog/AI
asset backup and restore. Back up originals separately. The catalog contains sensitive paths, EXIF and
biometric data; protect your Linux account and backups. Backups are private files, not encrypted.
See [the library guide](docs/LIBRARY.md) for restoration and safety-snapshot recovery. No telemetry, cloud inference or network listener is included. Public model downloads require explicit user action.

## Development

```sh
QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q
.venv/bin/ruff check src tests packaging
.venv/bin/black --check src tests packaging
.venv/bin/mypy src/focal tests packaging
.venv/bin/python packaging/check_conventions.py
.venv/bin/actionlint
.venv/bin/python tests/benchmark_scan.py --count 1000
.venv/bin/python tests/benchmark_semantic.py --count 1000 --dimensions 512
```

All maintained Python definitions require meaningful docstrings and complete type annotations. Tests
use explicit Arrange–Act–Assert phases; workflow scenarios may repeat the cycle and expected-error
contexts may combine Act/Assert. Ruff, mypy and the convention checker enforce these standards.

Tests generate their own synthetic images and require no downloads. The benchmark reports first
scan, incremental scan, query time and peak traced Python memory; it is not evidence of 100k-photo
performance. Qt tests use the offscreen plugin; physical Wayland/X11 rendering needs manual testing.
See [AGENTS.md](AGENTS.md) for architecture and contribution rules and [packaging/README.md](packaging/README.md)
for desktop installation and distribution planning.

## AI model licenses and limitations

An optional InsightFace/ONNX face provider is implemented; no model weights ship. Its model selection,
licensing, privacy, correction persistence and limitations are documented in [docs/FACES.md](docs/FACES.md).
OpenCLIP setup and checkpoint limitations are documented in [docs/SEARCH.md](docs/SEARCH.md). User corrections survive repeated inference in the same
model/checksum version; changed models/photos preserve history without blindly transferring identities.

Licensed under MIT; third-party packages retain their own licenses.
