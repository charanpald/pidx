---
name: pidx-library-backup
description: Implement or modify pidx-photos albums, trash, ratings, duplicates, watches, durable jobs, backup and restore. Use when touching library services, settings, or catalog lifecycle code.
---

# pidx-photos library, backup and restore

Read `docs/LIBRARY.md` and `AGENTS.md` § Library and restore invariants before changing library behavior.

## Trash and originals

- Catalog Trash never deletes originals or clears ratings, tags, albums memberships or biometric corrections.
- Normal browsing, People, semantic search and map queries exclude trashed/missing photos.
- Trash includes missing records for review and can restore selected or all trashed photos, preserving catalog edits.
- Empty Trash permanently removes entries from the Trash view while retaining originals and catalog edits.

## Identity and moves

- Preserve photo IDs only for unambiguous checksum-matched moves within one root.
- Ambiguous or cross-root moves remain missing/new entries.
- Rescanning preserves catalog Trash status.

## Similarity and duplicates

- Exact SHA-256 groups and cached 64-bit dHash similarity groups are conservative, leader-based suggestions.
- Similarity generations publish atomically; cancelled work retains prior groups and reusable hashes.
- dHash can miss cropped/rotated edits and match unrelated low-detail photos; keep this a review suggestion.

## Filesystem watches

- Debounce filesystem watches with bounded directory discovery, periodic reconciliation and startup reconciliation.
- Directory watches are capped at 2,048; periodic scans cover missed changes and unavailable watches.

## Durable jobs

- Persist only local jobs; never automatically resume model downloads.
- Keep explicit cancellations terminal and graceful-shutdown interruptions resumable.
- Face and object indexing process photos in descending capture order using bounded catalog pages and run on independent workers.

## Backup and restore

- Backups omit originals and rebuildable caches and use private permissions.
- Verify archive entries/assets and SQLite before staging restore; keep a safety snapshot and old assets.
- Apply restored databases only before Store opens, under the catalog process lock.
- Restore is capped at 20 GiB of uncompressed content. Backups contain sensitive paths, metadata and biometric data; they are private files, not encrypted.
