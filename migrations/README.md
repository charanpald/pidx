# Database migrations

The installed app runs embedded Alembic revisions from `focal.database.migrate`:
- `0001_foundation`: initial photo and folder tables.
- `0002_catalog_indexes`: indexes for visible-photo sorts and favorites.
- `0003_faces`: people, faces, rejection constraints, completed face runs and settings.
- `0004_semantic`: image-embedding references, tag provenance/review and album membership.
- `0005_library`: catalog Trash/ratings/GPS, cached perceptual hashes, similarity generations and durable jobs.
- `0006_browse`: visibility/rating ordering index, preserving existing ratings and organization.
- `0007_hidden_people`: persistent person-level hiding.
- `0008_empty_trash`: retire entries from the Trash view while preserving catalog edits.
- `0009_remove_ratings`: remove the rating index, preserve any existing rating column, and omit it in new catalogs.
- `0010_face_cover_pose`: add an optional detector pose estimate for People covers.

The runner ships with the wheel. Unknown revisions are rejected. Each migration uses restart-safe
DDL because SQLite may commit DDL independently of the revision stamp. Existing records and
favorites are preserved during upgrades. Add explicit new revision branches before changing
models; never silently change existing table layouts through `create_all`.
