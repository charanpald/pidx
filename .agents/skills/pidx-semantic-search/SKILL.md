---
name: pidx-semantic-search
description: Implement or modify pidx-photos OpenCLIP semantic search, autotags, explore rankings, and FAISS indexes. Use when touching semantic search, CLIP providers, or tag review.
---

# pidx-photos semantic search

Read `docs/SEARCH.md` and `AGENTS.md` § Semantic search invariants before changing search behavior.

## Encoders and weights

- Use paired image/text encoders from the same architecture/checkpoint fingerprint; normalize both vectors.
- Use native local OpenCLIP safetensors only; disable implicit image/text weight downloads and keep BPE local.
- Only `ai/model_catalog.py` may access checkpoint hosts, and only after explicit user acknowledgement.
- Tests use fake providers, synthetic archives and generated small OpenCLIP weights; never fetch real pretrained weights.

## Embeddings and indexes

- Store embeddings and index generations outside SQLite.
- Preserve source/model versions, verify snapshot checksums and publish a completed generation atomically.
- Rebuild from authoritative current embeddings.
- Keep FAISS optional with a correct exact-streaming fallback. At most one resident vector model space.

## Search and filters

- Compose SQL metadata filters independently of relevance scores.
- Scores are estimates, not probabilities or facts; label them explicitly.
- Ranked results are paginated with a bounded limit (default 200, up to 1000).

## Autotags and review

- Unreviewed suggestions are not accepted tags.
- Preserve manual tags and accepted/rejected decisions when changing models, vocabulary or thresholds.
- Provide a configurable vocabulary, cosine cutoff and maximum AI-tag suggestions per image.
- The Autotags sidebar updates group counts and photos as object indexing saves suggestions.

## Explore

- Explore ranks indexed photos for estimated visual appeal and variety using paired OpenCLIP prompts and similarity reranking.
- Reuse the configured model and saved embeddings; use a temporary CPU fallback when PyTorch cannot access CUDA.
