---
title: Local semantic search and tags
---
# Local semantic search and tags

[User guide](index.md)

Phase 3 adds paired OpenCLIP image/text encoders, a persistent vector index, structured metadata
filters, suggested tags and tag review. These features operate locally; there is no account, cloud
inference, photo upload or query upload. Basic browsing, manual tags and metadata-only search remain
usable without the optional ML dependencies.

## Install and set up

For a CPU-only installation, install PyTorch's CPU wheels first, then pidx's optional features:

```sh
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.venv/bin/pip install -e '.[semantic,vector]'
.venv/bin/pidx
```

The `semantic` extra provides OpenCLIP, Torch and safetensors. The optional `vector` extra adds CPU
FAISS. If a FAISS wheel is unavailable, install `.[semantic]`: exact streaming cosine search remains
available with lower throughput. Missing semantic dependencies disable model indexing while metadata
filters and user organization continue to work. CUDA needs an appropriately installed GPU PyTorch
runtime; CPU is the default and CUDA has not been validated in this session.

1. Open **Settings → AI Models → Search & tag settings** and select a model. The same controls are available in Search and Explore.
2. Review that model's linked card and acknowledge its terms.
3. Click **Download & use**, then **Save**. Tags and image embeddings index in the background.

| OpenCLIP preset | Download | Intended trade-off |
| --- | ---: | --- |
| [ViT-B/16 · Balanced](https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K) | 571 MiB | Default for new setups. A finer image patch grid than ViT-B/32 while keeping a similar checkpoint size. |
| [ViT-B/32 · Fast](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) | 577 MiB | Lower compute cost. Existing setups and installations keep this preset if already selected. |
| [ViT-L/14 · Large](https://huggingface.co/laion/CLIP-ViT-L-14-laion2B-s32B-b82K) | 1,631 MiB | Higher compute and memory requirements. LAION reports a stronger ImageNet result, which measures image classification. |
| [ViT-H/14 · XL](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K) | 3,762 MiB | Highest compute and memory requirements of these presets. LAION reports 78.0% zero-shot ImageNet top-1 accuracy. |

All three are LAION-2B checkpoints and their cards declare MIT and describe usage limitations.
These models suggest labels for the whole image. Results depend on the vocabulary, threshold,
and photos. The published ImageNet results do not measure the accuracy of custom tag vocabularies.
The downloader pins each official repository revision, size and SHA-256.
See the [local model comparison](PERFORMANCE.md#local-model-comparison) for CPU timings and
how the presets behaved on generated search, tag and document examples.

Downloading happens only after the explicit button click. The request contacts Hugging Face and its
asset servers for public weights; it does not send photos, metadata, embeddings or query text. Partial
or incorrect downloads are discarded and never activated. Cancellation can wait for a network read
(up to the 15-second timeout). Installed checkpoints are verified and reused offline.

For another appropriately licensed checkpoint, choose **Custom local checkpoint**, select a native
OpenCLIP architecture (`ViT-B-32`, `ViT-B-16`, `ViT-L-14`, `ViT-H-14`) and its matching `.safetensors` state dictionary,
then record/acknowledge its source and license. Custom weights must match the native GELU architecture,
bundled CLIP BPE tokenizer and standard OpenAI mean/std, bicubic shortest-side resize and center crop.
QuickGELU, Hugging Face Transformers state dictionaries and other preprocessing/tokenizer variants are
not supported by this adapter. Pickle-based `.pt`/`.bin` checkpoints are not accepted.

Image and text inference always load explicit local weights with automatic weight initialization
sources disabled. The same model/checkpoint supplies both encoders. Model fingerprints include the
checkpoint SHA-256, architecture, OpenCLIP version and pidx preprocessing version; incompatible
spaces are never mixed. The ViT-L/14 preset uses the normalization from its model card repository.
Changing models refreshes unreviewed tags while preserving manual tags and accepted/rejected
decisions. Returning to a prior preset can reuse its cached image embeddings. The provider is
loaded once and reused in a single worker. No inference runs
on the GUI thread.

After a concept search with a smaller model, choose **Refine results** to rerank the first 50 hits
with ViT-L/14. Results outside the shortlist keep their original order. Refinement uses the same
metadata filters and the second model's own paired encoders. If ViT-L/14 is missing, pidx asks before
downloading it. Your primary model, saved index, and tags remain available during future searches.

## Combine concepts and structured filters

Open **Structured filters** beneath the concept field. Filters are applied separately from similarity:

- **Person:** exact user-assigned name from People. Face-recognition confirmation/ignore rules and
  the minimum-face setting are respected. CLIP does not infer a real-world identity from the name.
- **Capture dates:** inclusive `YYYY-MM-DD` start/end. These use the catalog's capture timestamp,
  including its documented filesystem-time fallback when EXIF dates were unavailable.
- **GPS bounds:** four comma-separated degree values in south, west, north, east order. For
  example, `51, -1, 52, 1` limits results to geotagged photos inside that rectangle. A west longitude
  greater than the east longitude selects across the antimeridian.
- **Tags:** comma-separated accepted/manual tags; every listed tag must match. Unreviewed AI
  suggestions do not qualify as accepted metadata.
- **Caption contains:** case-insensitive literal text within a saved still-image caption.
- **Recognized text contains:** case-insensitive literal text from OCR, with whitespace collapsed.
  Use **Recognize text…** in Documents to index documents and screenshots or run it for one photo.
- **Favorites:** retain favorite photos only.
- **Camera:** substring of camera make/model extracted into the metadata JSON.
- **Album:** exact album name, matched without case for ordinary Latin names.

For “Alice at the beach in 2024”, put `beach` in the concept field, `Alice` in Person and
`2024-01-01` / `2024-12-31` in the date fields. Names and date phrases in free text are not silently
converted to SQL constraints. Leave the concept empty to use metadata filters without loading a model.

Results are ranked by normalized image/text cosine similarity, up to the selected limit (1–1000,
default 200). Hover a result for its relevance estimate. Scores are not probabilities and do not prove
that a concept appears in an image. Structured filters remain authoritative even when a highly ranked
image is excluded. The viewer preserves result order across paginated navigation. During indexing,
Search ranks the photos whose embeddings are already saved and refreshes the results as more become
available. Run Search again after changing the concept or filters.

For faster image encoding, use **ViT-B/32 · Fast** or select **CUDA** with a compatible NVIDIA GPU
and a CUDA-enabled PyTorch installation. If PyTorch cannot access CUDA, indexing, concept search,
index rebuilds and Explore use CPU for the current session while keeping the saved device setting.
Changing checkpoints requires new image embeddings for that model unless pidx already has them cached.

## Explore

Open **Explore** in the sidebar to browse up to 200 indexed photos ranked for estimated visual
appeal and variety. Explore uses the local model to exclude likely text-heavy images such as
forwarded greeting cards, posters and message screenshots. It estimates text prominence by
comparing image embeddings with text-heavy and ordinary-photo prompts, so small signs or captions
can still appear. Unindexed photos are available in **Recently Added** and **All Photos**.
Use **Search & tag settings** in Explore to enable a local model and **Index library** to start
or retry the shared semantic indexing pass. **Refresh** recomputes the ranking from saved embeddings.
**Cancel ranking** keeps the current gallery.

Explore scores saved image embeddings against paired OpenCLIP prompts about composition, lighting,
and visual appeal. It takes the top 600 candidates at most and prioritizes distinct photos within
that set before highly similar shots. It uses the selected model and its existing local index.
During semantic indexing, Explore periodically reranks photos whose embeddings are already saved
and refreshes again when the pass finishes. It requires no extra checkpoint or image inference.
The ranking is a discovery aid based on the
model's estimates and does not change catalog favorites or tags.

## Tag suggestions

Open **Autotags** in the sidebar to browse groups such as Dog and Cat. A group appears when it
matches a visible photo, with larger groups listed first. Groups include local OpenCLIP suggestions
and accepted AI tags. Rejected tags, manual tags, stale suggestions, missing photos and photos in Trash are excluded.
Opening a photo lets you navigate within that group. Suggestions remain estimates, and browsing
them does not accept tags or change the accepted-tag search filter.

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
Index library. Enabled semantic indexing runs in the background on startup, after saving Search & tag settings,
and after successful folder scans. **File → Pause AI indexing** pauses both face and
object indexing after the current inference and remembers your choice across restarts. Choose
**File → Resume AI indexing** to pick up from completed work.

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
