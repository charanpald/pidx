# Performance checks

pidx keeps decoded thumbnail icons bounded to 256 and metadata pages to eight pages of 200 rows.
Selected uncached rows are resolved one metadata page at a time; viewer navigation queries the
filtered catalog independently. SQL, discovery, image decoding and inference run in workers.
Disk thumbnails are managed separately from sensitive face/embedding assets.

## Synthetic 100,000-row catalog

Run `.venv/bin/python tests/benchmark_catalog.py --count 100000 --output report.json`.
This creates a temporary catalog in bounded batches, verifies all five sort modes at the first and
last pages, and measures traced Python allocations. It creates no original image files and requires
no AI libraries. Python 3.14.9 was used for the development measurements below.

The rating sort lacked an index matching normal visibility and ordering. Migration `0006_browse`
adds `(trashed, missing, rating DESC, id)`; query-plan tests ensure SQLite avoids a temporary sort.
Existing catalog records and ratings are preserved.

| Rating sort query | Before | After |
| --- | ---: | ---: |
| First 200 rows | 133.9 ms | 4.9 ms |
| Last 200 rows | 618.8 ms | 6.4 ms |

The after run inserted and queried 100,000 synthetic rows in 6.006 seconds; peak traced Python
allocation was 2.71 MiB. Other measured first/deep pages took roughly 5–26 ms. Full measurements are
in [before](benchmarks/catalog-before.json) and [after](benchmarks/catalog-after.json). These are
individual runs on one host, not statistical guarantees or cross-distribution results.

## Synthetic face grouping

Run the benchmark from the repository root with the same interpreter and NumPy installation for
both versions. Point `PYTHONPATH` at the baseline source tree to time that implementation with the
same fixture:

```sh
PYTHONPATH=/path/to/baseline/src .venv/bin/python tests/benchmark_faces.py --count 2200
PYTHONPATH=src .venv/bin/python tests/benchmark_faces.py --count 2200
PYTHONPATH=src .venv/bin/python tests/benchmark_faces.py --count 2200 --group-size 5
```

Medians of three runs on one host against baseline `c5febba`. The timer includes reading generated
512-component embeddings and committing assignments to SQLite. Fixture creation, photo decoding
and inference are outside the timer. Each run verifies the number of assigned faces and groups.

| Faces | Faces per identity | Before | After |
| ---: | ---: | ---: | ---: |
| 300 | 1 | 0.545 s | 0.397 s |
| 1,000 | 1 | 2.127 s | 1.378 s |
| 2,200 | 1 | 5.982 s | 3.295 s |
| 2,200 | 5 | 3.884 s | 2.625 s |

Grouping still compares each unassigned face with the eligible identity representatives.
NumPy matrix storage is capped at 64 MiB per model per pass. The remaining representatives are
compared using vectors loaded from disk. The benchmark did not reach that limit or measure
real-photo grouping accuracy.

## Additional benchmarks

```sh
.venv/bin/python tests/benchmark_scan.py --count 1000
.venv/bin/python tests/benchmark_semantic.py --count 1000 --dimensions 512
```

Scanner measurements use generated tiny JPEGs and include initial scanning, unchanged rescanning
and a metadata page query. The Phase 5 1,000-JPEG run took 2.907 s initially, 0.666 s unchanged,
and 0.0063 s for the first page, with 2.80 MiB peak traced Python allocation. Semantic measurements use generated vectors and do not measure model
inference accuracy or speed. Run benchmarks separately from tests/builds for useful comparisons.

Tracemalloc excludes native Qt/Pillow/SQLite/Torch/FAISS allocations. The catalog benchmark does not
establish 100k real-photo decoding, disk-cache, GPU or UI-rendering performance. Measure representative
original formats, storage devices, monitors and AI providers before making those claims. Physical
Wayland/X11 and screen-reader validation remain manual release checks.
