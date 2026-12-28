---
title: Albums, timeline, duplicates and library care
---
# Albums, timeline, duplicates and library care

[User guide](index.md)

All organization lives in pidx's local catalog. Original files are read-only: favorites, ratings,
albums, Trash, rotation and duplicate review never rewrite, rename or delete them.

## Organize and browse

- **Albums** lists saved albums, including empty ones. Create, rename and delete albums here.
  Deleting an album removes its memberships only. Select photos and use **Remove selected membership**
  to remove them from the current album.
- In **All Photos**, select multiple photos and right-click to toggle favorites, set a rating,
  add them to an existing/new album, or move them to catalog Trash. The **Favorites** sidebar remains available.
- **Timeline** has an expandable year and month tree. Select a year, month or **All dates** to
  browse paginated photos under daily headings. Photos without valid capture EXIF use their file
  modification time.
- **Search → Structured filters** includes minimum rating, album, favorite, tags, person, camera and
  inclusive date filters. These SQL constraints work without a semantic model. The main toolbar can
  sort by rating; zero means unrated.
- **Trash** is a recoverable catalog filter. Select photos and choose **Restore selected photos**.
  Missing originals remain listed in Trash; restoring their records does not recreate missing files.
  A rescan never automatically undoes Trash. Favorites, ratings, tags, albums and identity corrections
  are retained. **Empty Trash…** permanently removes all entries from the Trash view after
  confirmation. Routine rescans keep emptied entries hidden. Use **Add folder** and choose the
  original folder again to bring back photos that are still on disk, with their catalog edits.

## Duplicate review

**Duplicates → Exact copies** uses the indexed SHA-256 of file bytes, so identical copies appear
without another decoding pass. Rescan after externally changing files to refresh their checksums.

Choose **Find similar images** to compute cached 64-bit difference hashes from oriented previews.
The default Hamming distance is 5; change it in **Settings → Background & privacy** and rerun the scan.
Matching uses a BK tree of group representatives, avoiding transitive chains where distant images
would be grouped through intermediates. A cancelled scan retains the previous completed results;
completed per-photo hashes can be reused on retry. Groups exclude changed, missing and trashed photos.

Choose a group and **Compare two**, or select two photos within it, to see fitted previews,
resolution, file size, capture date and original paths. Inspect individual photos in the full viewer
when necessary. Select unwanted catalog entries and move them to catalog Trash. Nothing is removed
from disk. Similarity can match unrelated flat images and miss crops, rotations and significant edits;
it is a review suggestion, not proof that an original is redundant.

## Offline Places

Open **Places**, expand a country, and select a city, town or village to see its photos.
Search by country, region or locality to expand matching branches, or choose **All geotagged photos**
to see the full GPS-tagged gallery. Use the right and left arrow keys to expand and collapse branches.

Places first finds the nearest populated place within 30 km using bundled GeoNames data.
Smaller localities near a much larger city or town in the same country are grouped under that city
or town using population and distance estimates. These groups approximate urban areas. Photos with valid GPS farther from a known place appear
under **Outlying locations**. Photos without GPS are available in the main gallery. Rescan older
catalogs to populate normalized coordinates. Place lookups run locally.

Location data © [GeoNames](https://www.geonames.org/), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source details ship in
`src/focal/resources/GEONAMES.txt`.

## Monitoring, jobs and cache

**Settings → Background & privacy** controls monitoring, debounce delay, periodic reconciliation,
general worker count (1–8) and concurrent folder scans (1–4). Each face and semantic provider keeps
one serialized worker for model reuse and safe corrections; their existing setup dialogs control
CPU/GPU selection. All inference remains local and optional. No model download is initiated by
monitoring, startup or durable-job recovery.

Monitoring is enabled by default. Directory events are debounced, with up to 2,048 directory watches.
A periodic scan (default five minutes) and startup reconciliation cover missed events, changed file
contents and watch-limit failures. Scans prune pidx data/cache directories and symlinks. Use
**Rescan folders** for immediate reconciliation. Removing a folder in **Settings → Library folders**
stops its watch and future periodic rescans, retaining already cataloged photos and organization.

An unambiguous move within the same scanned root preserves the photo ID and its favorites, rating,
albums, tags and checksum-compatible face corrections. Cross-root moves or multiple indistinguishable
missing copies remain missing/new records instead of guessing which identity to transfer.

**Settings → Jobs** shows recent local scan, face, semantic and duplicate jobs, attempts and states.
Explicitly retry failed/cancelled work here. Interrupted/running jobs become queued at startup and
reuse completed work. Graceful shutdown also retains unfinished indexing for the next launch; an
explicit cancellation stays cancelled. Per-file errors leave a retryable failed job. Only local jobs
are recovered; downloads require a new explicit user action. If a required AI model is disabled or
unavailable at recovery, the job is cancelled with an explanation so it can be retried after setup.
Cancellation and shutdown wait for the current image decode/hash/inference; they cannot interrupt
that operation in the middle. Failed assets are retried on subsequent indexing.

**Settings → Cache** sets the thumbnail directory and disk limit, or clears managed thumbnails.
A new directory must be empty or already marked as pidx-managed. The default disk limit is 512 MiB;
least-recently-used files are evicted after scans/settings changes and every minute. Concurrent reads
can temporarily exceed this limit. The virtual grid separately bounds decoded icons and metadata.
Missing thumbnails regenerate in workers from unchanged originals. Changing the cache directory
reconciles saved library roots; old thumbnail directories are retained for manual cleanup. Face crops,
embeddings, model weights, unrelated files and catalog originals are excluded from cache eviction.

## Backup and restore

Use **Settings → Backup & restore → Create catalog and asset backup** to create a private `.zip`.
The backup takes a consistent SQLite snapshot and copies referenced face crops, face embeddings and
semantic embeddings, with SHA-256/size manifests. **Include selected model weights** is optional and
can substantially increase backup size. Preserve applicable weight licenses when sharing copies.

Backups exclude original photos, thumbnail caches and rebuildable vector snapshots. Back up originals
separately. The catalog retains absolute original paths; restore does not relocate originals. If AI
assets disappear during concurrent reprocessing, backup fails safely and can be retried after indexing.
An existing destination is replaced only after the archive is complete. Backups contain sensitive
metadata and biometric assets, are created with user-only permissions, and are **not encrypted**.

To restore, wait for other background work to finish and select **Restore backup and restart**.
pidx validates paths, archive entries, checksums, SQLite integrity and relationships; restores over
20 GiB uncompressed are refused. It extracts into a private staging directory, remaps external asset
paths and keeps the live database unchanged until restart. Missing model weights disable that model
rather than triggering a download. Vector snapshots rebuild from the restored authoritative embeddings
when indexing/searching is requested. Original files and previous external assets are retained.

A consistent `before-restore.sqlite` safety snapshot is retained beside the active database. On restart,
pidx acquires its single-application catalog lock and applies the verified replacement before opening
SQLite. If automatic relaunch fails, open pidx again to finish the staged restore. A second application
instance cannot open the same library while the first holds this lock.

For manual recovery from the safety snapshot, first close pidx and keep a copy of its entire data
folder. Remove any `pending-restore.json` marker to cancel an unapplied restore. Rename the current
`library.sqlite` and its `-wal`/`-shm` sidecars out of the way, copy `before-restore.sqlite` to
`library.sqlite`, then launch pidx. Prior assets have not been purged, so their existing paths remain
available. Retained restore directories/safety files are not automatically garbage collected.

## Remaining validation limits

Tests use synthetic photos, generated/fake AI providers and local archives; they never download real
weights. Physical Wayland/X11 rendering, large real libraries, model accuracy and GPU performance still
need manual validation. External asset garbage collection and a 100k-photo performance guarantee are
not implemented. See [the project plan](https://github.com/charanpald/img/blob/main/PLAN.md) for current status and later packaging work.
