---
name: pidx-face-recognition
description: Implement or modify pidx-photos face detection, grouping, People UI, and preset downloads. Use when touching src/focal/ai, face-related services, or face UI.
---

# pidx-photos face recognition

Read `docs/FACES.md` and `AGENTS.md` § Face recognition invariants and Preset downloads before changing face behavior.

## Provider and weights

- Never use model-name initializers that download weights. Load explicit local ONNX files only.
- Disable ONNX Runtime telemetry and record model licenses.
- Face inference/edit operations share one serialized worker.
- Preset downloads happen only through `ai/model_catalog.py` after explicit user acknowledgement of the weight license.
- Use HTTPS, pinned SHA-256 digests, archive validation, staged installation and verified replacement of corrupt installations.

## Embeddings, crops and fingerprints

- Store embeddings and crops outside SQLite under private data storage.
- Cache results keyed by photo checksum and model fingerprint; include zero-face results.
- Do not compare incompatible model fingerprints or transfer identities blindly across changed photo checksums.
- Preserve locked assignments, ignores and negative matches during regrouping; new auto assignments remain suggestions.

## Grouping and people

- Minimum faces per person defaults to 3; setting it to 1 disables automatic small-group suppression.
- Derive suppression from current, non-manually-ignored face support; do not permanently ignore small groups or exclude them from future clustering candidates.
- Preserve named/confirmed user identities and manual ignores.
- Use the shared supported-people query consistently for People, photo filters and face overlays.
- Retain an explicit review path for hidden groups.

## UI behavior

- People gallery shows representative crops sorted by group face count; face thumbnails sort by descending capture date.
- Inline renaming confirms a merge when the name matches an existing person group.
- Hover in the photo viewer shows face outline and name; right-click renames its group.
- Double-click a face thumbnail to open its original in the full photo viewer.
