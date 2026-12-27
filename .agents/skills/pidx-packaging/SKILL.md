---
name: pidx-packaging
description: Build pidx-photos wheels, AppDir/AppImage, and releases while respecting base/AI bundle separation. Use when changing packaging/release scripts or desktop metadata.
---

# pidx-photos packaging and release

Read `packaging/README.md` and `AGENTS.md` § Release invariants before changing packaging.

## Artifact boundaries

- `packaging/release.py` builds local artifacts only; publishing is separate and never automatic.
- Base bundles omit optional AI libraries and must say so. Do not claim AI bundle, Flatpak, CI, FUSE or cross-distribution success without running those checks.
- Preserve Python/third-party notices.

## AppImage

- AppImage builds require explicit local `appimagetool` and runtime paths; never fetch a runtime implicitly or bundle model weights.
- Frozen AppImage restarts and desktop installation use the persistent `APPIMAGE` path, not its temporary mount.
- `--smoke-test` must isolate XDG paths and leave the user's library untouched.

## Branding in artifacts

- New UI, launchers, artifacts and documentation must use `pidx`; the distribution is `pidx-photos` and the desktop/Flatpak ID is `io.github.pidx.img`.
- Keep internal `focal` package names, XDG directories, QSettings keys, cache sentinel, model fingerprints and catalog schema identities compatible.
- The `focal` console command remains a backwards-compatible alias.

## Validation

- Build wheels and source distributions locally.
- Build the base AppDir/AppImage with PyInstaller and the official AppImage tooling when available.
- Run `--smoke-test` with isolated XDG data/cache/config and verify version, desktop entry and persistent restart commands.
- Keep keyboard navigation and accessible location selection usable.
