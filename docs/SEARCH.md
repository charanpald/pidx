# Local semantic search and tags

Phase 3 adds paired OpenCLIP image/text encoders, a persistent vector index, structured metadata
filters, suggested tags and tag review. These features operate locally; there is no account, cloud
inference, photo upload or query upload. Basic browsing, manual tags and metadata-only search remain
usable without the optional ML dependencies.

## Install and set up

For a CPU-only installation, install PyTorch's CPU wheels first, then img's optional features:

```sh
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.venv/bin/pip install -e '.[semantic,vector]'
.venv/bin/img
```

The `semantic` extra provides OpenCLIP, Torch and safetensors. The optional `vector` extra adds CPU
FAISS. If a FAISS wheel is unavailable, install `.[semantic]`: exact streaming cosine search remains
available with lower throughput. Missing semantic dependencies disable model indexing while metadata
filters and user organization continue to work. CUDA needs an appropriately installed GPU PyTorch
runtime; CPU is the default and CUDA has not been validated in this session.

1. Open **Search → Search & tag settings**.
2. Select **OpenCLIP ViT-B/32 · LAION-2B**, review its linked model card and acknowledge its terms.
3. Click **Download & use** (about 577 MiB), then **Save**.
4. Choose **Index library** to compute image embeddings and suggested tags.
5. Enter concepts such as `dogs playing on a beach`, `sunset over mountains` or `red cars` and search.

The default checkpoint comes from the [official LAION model repository](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K).
Its card declares MIT and separately documents research intent, deployment cautions, limitations and
English-language evaluation. Review those statements; a code license is not an accuracy guarantee.
The downloader pins repository revision `1a25a446712ba5ee05982a381eed697ef9b435cf`, size 605143316 bytes,
and SHA-256 `ac4f8c4b88af6d963118cbf40ad93176d092abbedfcb752601ae1866352656e6`, verified from official
repository metadata on 2026-11-21. No pretrained checkpoint was downloaded during development.

Downloading happens only after the explicit button click. The request contacts Hugging Face and its
asset servers for public weights; it does not send photos, metadata, embeddings or query text. Partial
or incorrect downloads are discarded and never activated. Cancellation can wait for a network read
(up to the 15-second timeout). Installed checkpoints are verified and reused offline.

For another appropriately licensed checkpoint, choose **Custom local checkpoint**, select a native
OpenCLIP architecture (`ViT-B-32`, `ViT-B-16`, `ViT-L-14`) and its matching `.safetensors` state dictionary,
then record/acknowledge its source and license. Custom weights must match the native GELU architecture,
bundled CLIP BPE tokenizer and standard OpenAI mean/std, bicubic shortest-side resize and center crop.
QuickGELU, Hugging Face Transformers state dictionaries and other preprocessing/tokenizer variants are
not supported by this adapter. Pickle-based `.pt`/`.bin` checkpoints are not accepted.

Image and text inference always load explicit local weights with automatic weight initialization
sources disabled. The same model/checkpoint supplies both encoders. Model fingerprints include the
checkpoint SHA-256, architecture, OpenCLIP version and img preprocessing version; incompatible
spaces are never mixed. The provider is loaded once and reused in a single worker. No inference runs
on the GUI thread.

## Combine concepts and structured filters

Open **Structured filters** beneath the concept field. Filters are applied separately from similarity:

- **Person:** exact user-assigned name from People. Face-recognition confirmation/ignore rules and
  the minimum-face setting are respected. CLIP does not infer a real-world identity from the name.
- **Capture dates:** inclusive `YYYY-MM-DD` start/end. These use the catalog's capture timestamp,
  including its documented filesystem-time fallback when EXIF dates were unavailable.
- **Tags:** comma-separated accepted/manual tags; every listed tag must match. Unreviewed AI
  suggestions do not qualify as accepted metadata.
- **Favorites:** retain favorite photos only.
- **Camera:** substring of camera make/model extracted into the metadata JSON.
- **Album:** exact album name, matched without case for ordinary Latin names.

For “Alice at the beach in 2024”, put `beach` in the concept field, `Alice` in Person and
`2024-01-01` / `2024-12-31` in the date fields. Names and date phrases in free text are not silently
converted to SQL constraints. Leave the concept empty to use metadata filters without loading a model.
The main window's original filename search remains a separate literal filename search.

Results are ranked by normalized image/text cosine similarity, up to the selected limit (1–1000,
default 200). Hover a result for its relevance estimate. Scores are not probabilities and do not prove
that a concept appears in an image. Structured filters remain authoritative even when a highly ranked
image is excluded. The viewer preserves result order across paginated navigation. Run Search again to
refresh the ranking after indexing or changing concepts/filters.

## Review tags and organize photos

Open any photo, then select the viewer's **Tags & albums** tab.

- AI tags appear as **AI · suggested** with a cosine relevance estimate. **Accept** makes them usable
  by tag filters. **Remove** records a rejection so reprocessing does not suggest them again.
- **Add tag** creates an accepted **Manual** tag. AI processing never overwrites manual tags.
- Accepted AI tags and rejected tags survive vocabulary/model changes. **Show removed tags** allows
  explicit restoration using Accept, or use Add tag to create a manual override.
- **Add to album…** assigns the photo to an existing or new album by name. **Remove membership**
  removes only catalog membership. Originals never move. A full album-management sidebar is Phase 4.

Search settings provide the auto-tagging checkbox, comma/newline-separated vocabulary, cosine
threshold (default 0.28) and maximum suggestions per photo (default 5). Suggestions compare image
embeddings with text prompts `a photo of {tag}`. Thresholds are similarity cutoffs, not calibrated
confidence percentages. Changing vocabulary/threshold and running Index library reuses compatible
image embeddings and refreshes only unreviewed suggestions. Disabling suggestions clears unreviewed
AI tags on the next indexing pass, while preserving accepted/manual/rejected decisions.

## Persistence, recovery and privacy

`0004_semantic` adds image-embedding references, tag provenance and album membership. Existing photos,
favorites, people and corrections are preserved. Embeddings and private vector snapshots live in
`$XDG_DATA_HOME/focal/semantic`; model checkpoints live in `$XDG_DATA_HOME/focal/models`.
The catalog and organization data remain in the same SQLite library. Include the data directory in
protected backups. Embeddings can reveal information about photo contents and are sensitive local data.

Indexing commits one photo at a time, verifies source checksums/stat snapshots, repairs missing/corrupt
embedding assets and skips unchanged images. Cancellation stops between operations; a running model
load or inference has to finish. Completed work is reusable after restarting. Failed photos retry on
Index library. Enabled semantic indexing also runs after folder scans.

The persistent FAISS `IndexIDMap2(IndexFlatIP)` stores unit-normalized float32 vectors and photo IDs.
A JSONL representation supports recovery and the no-FAISS fallback. Generation manifests pin model ID,
source-record revision, dimensions and file checksums. New snapshots are staged and switched through
an atomic pointer; a failed/cancelled rebuild preserves the previous snapshot. Missing, stale or corrupt
snapshots are rebuilt from current, checksum-matching embedding records. Use **Rebuild vector index**
to force this process without inference or deleting organization data. If an authoritative embedding
file is damaged, run Index library to regenerate it from the photo.

Modified, deleted and missing originals are excluded from current model snapshots once folder scanning
updates the catalog. Rescan folders after external modifications. Per-photo embeddings are versioned
by model and checksum; old model spaces can be reused after switching back. User tags and review
choices remain organizational data across reprocessing. There is no automatic biometric/embedding
purge; a forced kill may leave unreferenced files. Phase 4 persists local indexing jobs, recovers
interrupted work at startup and exposes explicit retry in Settings → Jobs. Model downloads never
automatically resume. See [the library guide](LIBRARY.md) for backup, restore and monitoring.

## Verification and limits

The test suite uses synthetic photos, injected inference providers and generated local model weights.
An integration test runs the actual OpenCLIP/Torch adapter with a tiny random model and blocked socket
connections. FAISS and the streaming fallback are tested with deterministic vectors. Tests do not fetch
real pretrained weights or establish their recognition/retrieval accuracy. Full weight downloads, CUDA,
physical Wayland/X11 rendering and real 100k-photo performance remain unverified.

The grid retains at most eight 200-row metadata pages and 256 decoded thumbnails. Embedding processing
is bounded to one image at a time; vector builds use 256-row batches. FAISS holds one model space in
memory (approximately 200 MiB for 100k × 512 float32 vectors, excluding IDs/library overhead). SQL
filtering currently materializes eligible integer IDs; very selective FAISS filters can require
expanding the ranked candidate set. The streaming fallback keeps only a top-k heap and reads vector
rows sequentially. English prompts generally match the default checkpoint's training/evaluation.
Small objects, exact counts, fine details, bias and ambiguous concepts remain model limitations.

Run `.venv/bin/python tests/benchmark_semantic.py --count 1000 --dimensions 512` for a deterministic
index/search benchmark without models. Reported Python allocations exclude native Torch/FAISS memory.
