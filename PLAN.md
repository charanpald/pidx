# img implementation plan

## Phase 1 — functional foundation: complete

- [x] Native Qt main window and sidebar, with later-phase sections disabled.
- [x] Add folders and import directories by drag-and-drop; saved folders have an explicit Rescan action.
- [x] Recursive discovery and incremental rescans for new, modified, missing and reappearing files.
- [x] SQLite/SQLAlchemy catalog with WAL and restart-safe embedded Alembic revisions.
- [x] Orientation-corrected thumbnail generation, atomic disk cache and regeneration when missing.
- [x] Virtual grid with global row count, asynchronous 200-row queries, at most eight cached metadata
  pages, at most 256 decoded thumbnails, multiple selection, keyboard navigation and size control.
- [x] Background full-resolution viewer with zoom/pan, fit on resize, actual size, view rotation,
  and previous/next navigation across the entire filtered library, including unloaded pages.
- [x] Catalog EXIF metadata (including optional ExifTool) and normalized capture dates with a
  filesystem-time fallback.
- [x] Background discovery/indexing with progress bar, checked/total/indexed/error counts, cancellation,
  graceful shutdown and safe manual restart after interruption. Discovery paths are spooled to
  SQLite instead of accumulating a library-sized Python list.
- [x] Automatic desktop light/dark theming and a persistent thumbnail-size preference.

Additional working features include favorites and a Recently Added view. Startup migration and catalog
queries/actions run in workers. Viewer uses one background decode worker and falls back to Pillow
when Qt lacks a supported image plugin. Originals are never moved, rewritten or deleted.

## Foundation limits and later work

Cancellation stops between files; a single in-progress decode or hash is not interruptible.
Viewer has a 512 MiB decode limit; image format support depends on Pillow and installed optional codecs.
Unreadable directories suppress missing-file marking for safety. Symlink files are skipped.
Unambiguous moves within a scanned root preserve photo IDs and organization; ambiguous or cross-root
moves remain missing/new entries. RAW decoding and normalized camera database columns remain future
format/schema work; camera metadata stays in local JSON. GPS is normalized in Phase 4.
Physical Wayland/X11 rendering and 100k real-photo performance still need manual validation.

## Phase 2 — face recognition: implemented

- [x] Replaceable face-provider protocol and optional InsightFace/ONNX/OpenCV adapter.
- [x] Explicit local ONNX paths, model license record/acknowledgment, CPU default and optional CUDA selection.
- [x] Background detection/aligned embeddings; normalized boxes, private external embeddings and face crops.
- [x] Model fingerprinting, checksum-specific caching including zero-face results, corruption repair and retry.
- [x] Automatic normalized-cosine grouping into anonymous people; no automatic real-world naming.
- [x] Paginated People gallery with recent, preferably frontal portrait crops sorted by group face count and inline
  renaming. Double-click a group to open a dedicated review page with face thumbnails sorted by
  descending capture date and correction controls. Right-click a group for group actions.
- [x] Settings → AI Models contains face model setup, manual indexing and regrouping controls, and
  the saved preference for showing ignored groups.
- [x] Drag one People group onto another to merge after confirmation. When a name matches existing
  groups, choose the destination and confirm the merge inline.
- [x] Hover over a face in the photo viewer to see its outline and name, or right-click to rename its group inline.
- [x] Double-click a face thumbnail to open its original in the full photo viewer.
- [x] Persistent locks/rejections preserved during regrouping and same-version asset regeneration.
- [x] Person-filtered virtual photo browsing.
- [x] Reversible person-level hiding with a review path and preserved face assignments.
- [x] Optional enable/disable, similarity/detection thresholds, background progress and cancellation.
- [x] Optional small-face detection checks up to four overlapping regions in addition to the full image.
- [x] Automatic face processing after folder scans while enabled; reuse of the loaded provider.
- [x] Incremental grouping during detection and live updates in People, using the normal minimum group size.
- [x] `0003_faces` migration preserves existing photos/favorites; tests exercise a real phase-1-only schema.

Setup and licenses: [docs/FACES.md](docs/FACES.md). No pretrained weights were downloaded in this session.
Actual ONNX execution was tested with generated constant models and network connections blocked.
CUDA 12 ONNX Runtime ran synthetic convolution and matrix multiplication on an RTX 2060, and
both synthetic face sessions initialized with CUDA. Pretrained-model accuracy remains unverified.
The original face grouper kept the oldest eligible representative per person and model in incrementally
updated NumPy blocks. Capture day and nearby GPS can favor a close candidate after it passes the configured
cosine threshold. The worker checks for concurrent catalog writes and preserves user corrections. At 2,200 generated
faces, grouping took 3.295 s versus 5.982 s for distinct identities and 2.625 s versus 3.884 s
with five faces per identity. See [the benchmark](docs/PERFORMANCE.md#synthetic-face-grouping).
Matching still scales with unassigned faces × candidate people, and 100k-face validation remains
future work. Cancellation cannot interrupt one inference.
Changed checksums/model fingerprints archive prior corrections rather than mapping them blindly to
new detections. Process kills can leave orphan assets; automated biometric purge/garbage collection
is not implemented. Durable local AI job recovery is included in Phase 4.

## Face grouping and merge review

Face grouping uses up to four diverse examples per person and model, prioritizes confirmed faces
and keeps close calls as separate suggestions. People reviews possible duplicates of the selected
group in one cancellable dialog with example crops side by side. Merge review requires evidence
from two photos in each group and samples across capture dates to find splits when appearances change.
Batch People review shows up to twelve dated comparisons at once and applies the selected merge and
keep-separate decisions in one transaction. Keeping groups separate saves negative matches for regrouping.
Optional face refinement rechecks two independent photo pairs for shortlisted groups with an alternate
local model, then presents the results for batch review.

## Phase 3 — semantic search: implemented

- [x] Replaceable paired OpenCLIP encoders with strict local safetensors loading and normalized vectors.
- [x] Optional CPU/CUDA configuration, explicit license record and four pinned opt-in LAION checkpoint downloads, including ViT-H/14 XL. ViT-B/16 is the default for new setups.
- [x] Checksum/model-versioned external image embeddings, incremental indexing, cancellation and retry.
- [x] Persistent FAISS cosine search with generation manifests, staged publication and automatic recovery.
- [x] Exact streaming fallback when FAISS is absent; at most one resident vector model space.
- [x] Search view with natural-language concepts and independent SQL filters for named people, inclusive
  dates, GPS bounds, accepted/manual tags, favorites, camera make/model and album membership.
- [x] Optional local ViT-L/14 reranking of the first 50 hits from a smaller model's concept search.
- [x] Ranked paginated grid/viewer navigation, bounded result limit and explicit relevance-estimate labeling.
- [x] Explore gallery filters likely text-heavy images and ranks indexed photos for estimated visual
  appeal and variety using paired OpenCLIP prompts and similarity reranking. Semantic indexing,
  search, rebuilds and Explore use CPU when CUDA is unavailable.
- [x] Configurable vocabulary, cosine cutoff and maximum AI-tag suggestions per image.
- [x] Catalog tag review service, manual tags and protected decisions across reprocessing.
- [x] Autotags sidebar with paginated photo browsing for AI labels as soon as they match a visible photo.
  Group counts and photos update while object indexing saves suggestions.
- [x] Basic album create/assign/remove-membership controls to make album filters usable; full management is later.
- [x] `0004_semantic` migration preserves the existing catalog, people/corrections and organization data.
- [x] Enabled background semantic processing after scans; explicit force-rebuild from saved vectors.
- [x] Concept queries show results from committed embeddings during indexing and refresh as work completes.

Setup and limits: [docs/SEARCH.md](docs/SEARCH.md). No pretrained weights were downloaded in development.
A generated tiny OpenCLIP checkpoint exercises the actual adapter with socket connections blocked.
Full checkpoint download, pretrained retrieval accuracy and CUDA remain unverified. Search defaults to
200 results, up to 1000; metadata filter IDs are materialized, and one FAISS model space resides in RAM.
Forced-kill orphan cleanup and the 100k real-photo benchmark remain outstanding; local durable jobs are included in Phase 4.

## Phase 4 — advanced features: implemented

- [x] Full album create/rename/delete and batch membership management, including empty albums.
- [x] File → Library Statistics shows a catalog snapshot of available photos, videos, favorites and
  indexed file size, plus folder, album, missing original and recoverable Trash counts.
- [x] Timeline with an expandable year/month tree, paginated day sections and full-scope viewer navigation.
- [x] Exact SHA-256 groups and cached 64-bit dHash similarity groups, conservative leader-based
  matching, cancellable atomic publication and two-photo comparison with fitted previews.
- [x] Batch favorites. Catalog ratings and their sort and filter were later retired.
- [x] Recoverable catalog Trash, including records whose originals are missing; restore preserves
  tags, albums, favorites and face corrections. Settings can move all indexed photos to Trash after
  confirmation. Empty Trash permanently removes entries from the Trash view while retaining
  originals and catalog edits. Explicitly adding their folder again re-imports emptied photos
  found on disk. Routine rescans preserve Trash status.
- [x] GPS normalization and a searchable offline Places tree grouped by country, with galleries for
  each city or town, all geotagged photos, and outlying locations. Bundled GeoNames population and
  distance estimates fold smaller nearby localities into larger urban groups.
- [x] Debounced filesystem watches with bounded directory discovery, periodic reconciliation,
  startup reconciliation and unambiguous within-root move preservation.
- [x] Advanced settings: library watches, CPU/GPU model setup links, worker counts, disk cache path
  and size, explicit clearing, similarity threshold, privacy information and durable job history/retry.
- [x] Durable local scan/face/semantic/duplicate jobs, interrupted-job recovery and graceful shutdown.
  Model downloads are never automatically resumed. One serialized worker per AI provider is retained.
- [x] Verified ZIP backups of catalog and referenced AI assets, optional model weights, original/cache
  exclusion, staged restore on restart, retained pre-restore safety database and single-app writer lock.
- [x] `0005_library` migration preserves earlier catalog and identity data.

Usage and limits: [docs/LIBRARY.md](docs/LIBRARY.md). Similarity is a review suggestion; dHash can miss
cropped/rotated edits and match unrelated low-detail photos. Directory watches are capped at 2,048;
periodic scans cover missed changes and unavailable watches. A single image decode/inference cannot
be interrupted. Disk cache limits are reconciled after scans/settings changes and every minute;
active reads may temporarily exceed them. Backup restore is capped at 20 GiB of uncompressed content.
Backups contain sensitive paths, metadata and biometric data; they are private files, not encrypted.
Original photos must remain at their catalog paths; external asset garbage collection remains future work.

## Phase 5 — packaging/polish: implemented; distribution validation remains

- [x] Bundled application/window icon, desktop identity, explicit per-user desktop installation,
  About/help menus, version CLI and isolated automated startup checks.
- [x] Keyboard shortcuts, named controls and photo views, focus affordances, and a keyboard-accessible
  place picker.
- [x] Wheel/source release builder with SHA-256 inventory; packaged resources, licenses, docs and tests.
- [x] Standalone Linux AppDir/AppImage builder, tested base artifact, pinned base build constraints,
  platform/profile inventory and third-party/Python license notices. Pretrained weights are excluded.
- [x] Frozen/AppImage restore-restart and desktop commands use persistent executables correctly.
- [x] Offline Flatpak manifest and AppStream metadata, with restricted read-only Pictures permission.
- [x] CI configuration for base tests on Python 3.12/3.13/3.14 plus AppDir build/startup validation.
- [x] Synthetic 100,000-row query benchmark and a measured rating-sort optimization via `0006_browse`.
- [x] Release, installation, keyboard/accessibility and profiling documentation; expanded regressions.
- [ ] Flatpak runtime build/test (tools unavailable here), remote CI execution and release publication.
- [ ] Multiple-distribution/glibc-baseline validation, physical Wayland/X11 and assistive-technology review.
- [ ] AI-enabled standalone build and GPU/100k real-photo performance validation.

The base standalone artifact supports non-AI library features. Optional inference remains available
in the Python installation; the optional larger AI bundle recipe has not been runtime-validated.
No model weights, telemetry, auto-publication or automatic runtime downloads are added. Source/wheel
AI features retain their existing explicit model setup. See [packaging/README.md](packaging/README.md)
and [docs/PERFORMANCE.md](docs/PERFORMANCE.md) for reproducible commands and measured limits.

## Phase 1 validation (previous session)

- Python 3.14.9, PySide6 6.12.0, SQLAlchemy 2.1.9, Pillow 13.0.0.
- `QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q`: 18 passed.
- Ruff and formatting checks passed; mypy checked 15 source files successfully.
- Tests cover imports/rescans, metadata/orientation, unchanged files, cancellation during discovery
  and indexing, interruption recovery, cache regeneration, malformed files, source preservation,
  favorites/search/sort pagination, virtual cache eviction over 2,200 rows, cross-page viewer
  navigation, image decoders/fallback, worker errors and migration data preservation.
- Synthetic 1,000-JPEG scan benchmark and installed launcher smoke test are run separately.
  The benchmark excludes native Qt/Pillow allocations and does not establish real 100k-photo performance.
- Final 1,000 tiny JPEG benchmark: first scan 2.382 s; unchanged rescan 0.613 s;
  first 200-row page 0.0053 s; peak traced Python allocations 2.26 MiB.
- Installed `.venv/bin/img` started successfully with isolated XDG data/cache/config and the
  offscreen Qt platform; its catalog was created with the current schema.

## Phase 2 validation

- Optional dependencies installed successfully: InsightFace 2.1, ONNX Runtime 1.32.0 and OpenCV 5.1.
- Base and face tests include normalized embeddings, grouping, same-photo constraints, zero-face cache,
  errors/retry, cancellation, corruption repair, model-version isolation, correction persistence,
  real phase-1 schema upgrade, worker reuse, People UI, photo filters and face overlays.
- Actual provider integration uses synthetic ONNX constants with network connections blocked, not real weights.
- Final validation: `QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q`: **38 passed**.
- Ruff checks, formatting verification and mypy (21 source files) passed; `pip check` found no broken requirements.
- One upstream scikit-image deprecation warning originates in InsightFace's alignment routine; no test failed.
- Offscreen People layout inspected with synthetic fixtures; installed launcher remained running and created
  an isolated XDG catalog at revision `0003_faces`.
- Sensitive catalog/face-data permissions verified: private img directories and user-only catalog/embedding files.

## Face-model preset picker

- [x] Four compatible choices: Buffalo L, Buffalo SC, Antelope v2, and AdaFace IR-101 XL.
- [x] AdaFace XL uses a pinned SCRFD ONNX detector and a local BGR AdaFace ONNX recognizer.
- [x] Preset descriptions, archive sizes, upstream terms and per-selection license acknowledgement.
- [x] Explicit background HTTPS download, progress/cancel, SHA-256 pinning, bounded selective ZIP
  extraction, cross-process installation lock and verified replacement of corrupt installations.
- [x] Verified offline reuse, persistent selection and custom ONNX fallback; advanced controls collapsed.
- [x] Closing setup waits asynchronously for cancellation; inference still receives local filenames only.
- [x] Synthetic archive and Qt tests cover user consent, install/save/reopen, offline reuse, repair,
  checksums, invalid archive paths, cancellation, network errors and GUI responsiveness.

Catalog source: official InsightFace model-zoo release metadata checked 2026-11-21. All supplied weights
remain non-commercial-research-only under upstream terms. No real weights downloaded during development.
A full live weights download is not claimed as tested; deterministic downloader tests inject archive bytes.
- Preset-picker validation: **51 tests passed**, Ruff and formatting checks passed, and mypy checked
  22 source files successfully. One existing upstream alignment deprecation warning remains.
- Installed launcher smoke test passed with isolated XDG storage; no model installation was initiated
  at startup. The preset dialog layout was inspected offscreen. Full live weight downloads remain untested.

## Minimum face-group size

- [x] Persisted Minimum faces per person setting, default 3 (including legacy settings); 1 disables
  automatic size suppression. Saving applies immediately without re-running inference.
- [x] Small anonymous/unconfirmed groups are ignored in People, person-photo filters and viewer boxes.
  Group support counts only current, available, non-manually-ignored detections.
- [x] Suppression is derived from group support, not stored as a permanent manual ignore. Groups can
  accumulate new matches and reappear. No schema change or embedding reindex is required.
- [x] Named/confirmed/corrected identities are protected; Show ignored groups allows review and override.
- [x] Tests cover the default boundary, reversibility, new matches, manual corrections, legacy defaults,
  settings persistence and review UI. Earlier clustering tests explicitly opt into a minimum of one.
- Validation: **63 tests passed**; Ruff checks, formatting verification and mypy (22 source files)
  passed. The existing upstream alignment deprecation warning remains; no test failed.

## Phase 3 validation

- CPU Torch 2.15.0, OpenCLIP 3.3.0, safetensors 0.8.0 and FAISS 1.16.0 installed; dependency check passed.
- Deterministic tests cover normalized ranking, both index backends, persistence/corruption repair,
  cancelled snapshot publication, failed-image retry, source preservation, model isolation, structured
  filter composition, protected tag decisions, album membership, explicit checkpoint setup and UI flows.
- Actual OpenCLIP integration uses generated tiny local weights and blocked sockets; no pretrained downloads.
- Synthetic 1,000 × 512 benchmark: FAISS build 1.725 s; search including catalog revision check 0.032 s;
  peak traced Python allocations 15.08 MiB (excludes native memory). This is not a 100k-photo result.
- Final validation: **84 tests passed**; Ruff checks, formatting verification and mypy (31 source files)
  passed. `pip check` reported no broken requirements. The existing upstream face-alignment deprecation
  warning remains; no test failed.
- Installed launcher smoke passed with an isolated XDG catalog at `0004_semantic`; no model or semantic
  index directory was created at startup. Search/settings layouts were inspected offscreen.
- The upgrade regression starts from a phase-2-only schema and preserves favorites, face assignments,
  locks and rejections. Corrupt FAISS bytes are rejected by checksum before native deserialization.

## Startup thumbnail clipping fix

Qt's uniform-item size cache measured the first photo before its asynchronous icon existed and
kept a text-only height (14 pixels), clipping loaded thumbnails. The shared PhotoGrid now uses a
stable delegate size hint that reserves the thumbnail and caption area before images arrive.
Thumbnail-size changes explicitly schedule layout with space based on the current font metrics.
Regression tests render square/portrait/landscape photos with colored bottom stripes at startup
sizes 80, 160 and 256, verify the bottom is visible, and check subsequent thumbnail resizing.
Validation: reproduced all three startup-size failures before the fix; **87 tests passed** afterward.
Ruff, formatting and mypy (31 source files) passed. Offscreen before/after rendering confirmed that
complete thumbnails replace the clipped strips. Physical Wayland/X11 validation remains outstanding.

## Phase 4 validation

- Full regression suite: **113 tests passed**, including 26 new library/duplicate/backup/job/Qt tests.
  The existing upstream InsightFace/scikit-image deprecation warning remains; no test failed.
- Ruff checks and formatting passed; mypy checked 44 source files; `pip check` found no broken requirements.
- Synthetic tests cover album management, batch selection beyond cached pages, rating filters, Trash
  recovery, face-correction preservation, move identity, GPS/map queries, managed cache eviction and
  regeneration, exact/perceptual duplicate groups, cancelled generations, schema-v4 migration, durable
  jobs/retry, filesystem debounce, real new-file events, settings and worker-safe dialogs.
- Backup tests cover AI-asset remapping, optional generated model files, private permissions, tampered
  archives, traversal/alias rejection, cancellation, size limits, safety snapshots and interrupted apply.
- Real application startup with isolated XDG storage applied a staged restore, retained the saved rating,
  browsed every new section and shut down gracefully. Albums, offline map and settings screenshots
  were inspected offscreen; thumbnails fit completely. No pretrained model installation was initiated.
- The installed `focal` launcher remained running with an isolated `0005_library` catalog and no installed
  weights. A wheel built without dependency downloads and included map geometry and attribution.
- Physical Wayland/X11 behavior and 100k real-photo/GPU performance remain manual validation work.

## Phase 5 validation

- Full suite: **120 tests passed**; the existing upstream face-alignment deprecation warning remains.
- Ruff and formatting checks passed for source/tests/build scripts; mypy checked 46 source files;
  `pip check` found no broken requirements.
- New regressions exercise isolated CLI startup, desktop quoting/resources, persistent AppImage restart
  commands, keyboard navigation, accessible controls/location browsing and preserving rating-index migration.
- Wheel and sdist built successfully. A real base AppDir/AppImage was built using PyInstaller and
  SHA-256-verified official AppImage tooling, with an explicit local runtime and no implicit runtime fetch.
- Base AppImage version/startup checks passed using extract-and-run on this host; FUSE, cross-host/glibc
  compatibility, Flatpak, optional AI bundle and remote CI results are not claimed.
- Synthetic 100,000-row rating pagination improved from 618.8 ms to 6.4 ms at the last page; traced
  Python peak was 2.71 MiB. This is catalog-only evidence, not a real-photo/GPU performance guarantee.

- Clean wheel/base environment: **117 tests passed, 3 optional-provider/FAISS tests skipped**.
  The final versioned AppImage passed isolated startup, version and desktop-launcher checks;
  desktop-file validation confirmed that installation points at the persistent image.
- The 1,000 generated-JPEG scanner check took 2.907 s initially and 0.666 s unchanged, with
  a 0.0063 s first metadata page and 2.80 MiB traced Python peak.

## Contributor conventions maintenance

- Every maintained Python module, class, function, method and named nested callback now has a
  docstring and fully annotated parameters/returns, including tests, fixtures and release utilities.
- Tests expose Arrange–Act–Assert cycles; state-changing calls are evaluated before assertions.
  Expected exceptions use explicit combined Act/Assert contexts and teardown is labeled Cleanup.
- Worker payloads and Qt events have concrete types; local jobs retain their generic result types.
  Mypy now checks application, tests and packaging with untyped definitions disallowed.
- Ruff enforces docstring/annotation presence. A repository checker also covers private/nested
  definitions, AAA ordering and nonempty Act sections; CI runs the complete checks.
- Convention regressions cover missing documentation/annotations, empty Act sections, exception
  contexts and nested-helper markers. See AGENTS.md for the mandatory contributor rules.

Validation: **129 tests passed** (including convention-checker regression scenarios); Ruff and
formatting checks passed, mypy checked 72 source/test/release files with untyped definitions
disallowed, and the convention audit verified all maintained definitions and test phases.
`pip check` found no broken requirements. The existing upstream alignment deprecation warning remains.

## img rename

The visible application, primary launcher, desktop/AppStream identity and release artifacts are
renamed to `img`. Existing catalogs, settings, private model storage, fingerprints and thumbnail
markers retain their established identifiers. Python imports and the `focal` command stay compatible.

Rename validation: **133 tests passed**. Ruff, formatting, mypy (73 maintained Python files),
convention checks and dependency checks passed. Regression coverage verifies legacy catalog IDs,
favorites, ratings, tags, cache markers and theme/thumbnail preferences, plus both console names.
Renamed wheel/source distributions and a base `img-0.1.0-x86_64.AppImage` were built; the AppImage
passed version, isolated startup and desktop-entry checks, and its SHA-256 was verified.

## Desktop visual refresh

- [x] Theme-aware icons for library navigation, folder actions and viewer controls.
- [x] Refined sidebar, clearer Add folder action, and a centered empty-library state.
- [x] Caption-free photo tiles with compact row spacing, with filenames in tooltips and accessible names.
- [x] File menu contains folder actions. Library browsing uses capture order, with import order
  in Recently Added. The dedicated Search view remains available.

## Gallery visual polish

- [x] Gallery headings and photo counts, with a contextual empty state and a direct folder-import action.
- [x] Warm light and dark palettes, framed uncropped thumbnails, and visible selection and keyboard focus.
- [x] A dark viewing canvas with separate navigation, image controls, and favorite action.

## pidx rename

The display name and primary launcher are `pidx`. The distribution is `pidx-photos` and the
desktop and Flatpak ID is `io.github.pidx.img`. The `focal` command alias, internal package,
legacy storage paths, catalog and persisted format identifiers remain compatible.

## Folder indexing performance

Adding a folder opens All Photos so imported photos are visible immediately as they are indexed.
During a folder scan, committed photos refresh the active sidebar view periodically. Switching
sections queries the current catalog, and scan completion refreshes the final results.

JPEG thumbnails use reduced-size decoding while retaining original oriented dimensions. The scanner
reads existing catalog state in bounded batches and keeps per-file writes and cancellation.
On this host, 80 generated 12-megapixel JPEGs imported in 1.08 s, down from 5.81 s. For 1,000
generated tiny JPEGs, an unchanged rescan took 0.046 s, down from 0.292 s. These runs excluded
optional ExifTool, face recognition and semantic indexing.

## Photo viewer controls

The photo viewer opens inside the main window and its Back button returns to the same gallery.
It shows the image and Previous, Next, Fit, 1:1, Rotate view and Favorite.
Favorites and album assignment are available from the library grid. The viewer's right-click menu
shows indexed file properties and EXIF, opens the photo in a chosen editor, or reveals it in the
desktop file manager. Tag review remains in the library views.

## Catalog rating removal

The gallery menu, photo tooltips, Search filters and catalog sort no longer expose ratings.
Migration `0009_remove_ratings` drops the unused rating index and keeps existing rating values
in older catalogs. New catalogs omit the rating column. Older backups remain restorable.

## Background AI indexing

Enabled face and object models index automatically on startup, after successful scans and after
saving model settings. The File menu's Pause AI indexing action stops both pipelines at their next
cancellation checkpoint and retains completed work. The pause persists across restarts. Resume AI
indexing recovers queued local jobs and runs incremental indexing for enabled models.
Both passes process photos in descending capture order using bounded catalog pages. Face and
semantic inference run on independent workers. Explore can start the shared semantic indexer and
periodically reranks committed embeddings during indexing using the shared OpenCLIP model.

The main window shows separate AI progress bars for face and object indexing, including cached
photo checks. Model preparation, face grouping and vector-index builds show activity indicators.

## Viewer and navigation controls

- [x] Full-screen photo viewer with F11 and Escape support.
- [x] Compact library section picker, with an optional sidebar and a saved layout preference.
- [x] Settings dialog in the File menu with grouped controls and palette-aware styling.
- [x] AI Models tab shows configured face, OpenCLIP and Whisper models and puts their setup controls
  in one table.
- [x] Settings → Appearance offers persistent System, Light and Dark themes.
- [x] Right-click the open photo for favorite, file path and view controls, plus person renaming on a face.

## Catalog Trash recovery

Rescanning preserves catalog Trash status. The Trash view can restore selected photos or all
trashed photos after confirmation, preserving catalog edits and leaving original files in place.

## Library folder removal

Removing a library folder cancels its scans and discards queued watch work. Removing the last
folder also pauses AI indexing. Previously indexed photos remain available in the catalog, and
Resume AI indexing can process them on demand.

## Videos and document images

- [x] Scan local MP4, MOV, M4V, MKV, WebM, AVI, and MPEG files, store video metadata and
  bounded thumbnails, and browse them in the Videos sidebar section.
- [x] Play videos on click, with pause, seek, mute, and saved volume controls in the Qt Multimedia viewer.
- [x] Use the current system audio output during playback and grant the Flatpak audio socket.
- [x] Explicit local Whisper transcription with managed Base and Large v3 presets, timestamped transcripts,
  and spoken phrase search across saved video transcripts.
- [x] Explicit, cancellable downloads of pinned Whisper weights, whisper-cli, FFmpeg, and ffprobe
  for desktop Linux x86-64 and ARM64, with private staging and atomic activation.
- [x] Browse document images in Documents. Manual inclusion and exclusion are catalog
  tag decisions. Optional local semantic indexing classifies likely documents against
  the current image checksum and retains manual decisions.
- [x] Migration `0011_media_documents` defaults older catalog records to still images
  and backfills document estimates on the next semantic index pass from cached vectors.
- [x] Migration `0012_video_transcripts` adds checksum-bound video transcripts to existing catalogs.

Video indexing requires local FFmpeg and ffprobe binaries. Playback codec availability
depends on the Qt Multimedia backend. Still-image AI and perceptual duplicate matching
skip videos. Exact checksum matching applies to both media types.

## Image captions

- [x] On-demand local English caption drafts using the optional BLIP Base runtime and pinned
  safetensors, processor, and tokenizer files. Downloads require an explicit setup action.
- [x] Photo caption editor with user review, AI provenance for unchanged drafts, and catalog-only storage.
- [x] Literal caption filtering alongside metadata and optional concept search. Migration
  `0013_photo_captions` preserves existing catalog records and includes caption text in backups.

## Document and screenshot OCR

- [x] Cancellable, explicit indexing of Documents and common screenshot names and folders using
  local Tesseract with English data. Individual still images support the same OCR and a text reader.
- [x] Migration `0014_photo_ocr` adds checksum- and model-versioned text with literal search.
  Unchanged and empty results are reused, and cancelled batches keep completed results.
