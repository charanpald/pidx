---
name: pidx-conventions
description: Apply pidx-photos project architecture, naming, privacy, and code-quality rules. Use for any code change in src/, tests/, or packaging/.
---

# pidx-photos conventions

Read `AGENTS.md` and `PLAN.md` before changing behavior. This skill captures the rules most likely to be missed in a single prompt.

## Architecture boundaries

- `src/focal/core`: filesystem scanning, metadata, XDG paths, Qt job adapters, and `search.py` structured filters.
- `src/focal/database`: SQLAlchemy entities, paginated queries, embedded Alembic migrations.
- `src/focal/ai`: optional local face/OpenCLIP providers, fingerprinted inference, vector indexes, identity corrections.
- `src/focal/services`: authoritative tags, library organization, duplicate grouping, map queries, backup/restore.
- `src/focal/ui`: Qt widgets and models. Inject services; keep inference out of widgets.

Keep work inside the layer that owns the rule. Heavy decoding, hashing, thumbnail reads and queries run in `QThreadPool` workers.

## Data and privacy invariants

- Original photos are read-only. Catalog favorites, ratings and tags do not modify EXIF.
- No telemetry, uploads, network listeners, model downloads or photo deletion without explicit user initiation.
- SQLite uses WAL, short transactions, and one session per operation; never share sessions across threads.
- Persist thumbnails, embeddings, crops and indexes outside SQLite. Bound decoded thumbnail cache and metadata pages.

## Code quality

- Name values by domain and state: prefer `photo_id`, `catalog_revision`, `minimum_face_count` over `value`/`result`.
- Include units in names when they affect usage.
- Keep the main path in execution order; use guard clauses and early exits.
- Make side effects clear at call sites, especially across threads, transactions or filesystem boundaries.
- Every module, class, function, method and named callback must have a meaningful docstring.
- Annotate every parameter and return value. Use `-> None` for procedures. Reserve `Any` for genuinely dynamic interfaces.

## Branding and compatibility

- User-facing name and primary command: `pidx`. Distribution: `pidx-photos`. Desktop/Flatpak ID: `io.github.pidx.img`.
- Internal Python package remains `focal`; the `focal` console command is a backwards-compatible alias.
- Preserve existing XDG `focal` directories, QSettings keys, cache sentinel, model fingerprints, catalog schema identities and user corrections across renames or branding changes.
