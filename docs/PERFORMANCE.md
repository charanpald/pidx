# Performance checks

pidx keeps decoded thumbnail icons bounded to 256 and metadata pages to eight pages of 200 rows.
Selected uncached rows are resolved one metadata page at a time; viewer navigation queries the
filtered catalog independently. SQL, discovery, image decoding and inference run in workers.
Disk thumbnails are managed separately from sensitive face/embedding assets.

## Synthetic 100,000-row catalog

Run `.venv/bin/python tests/benchmark_catalog.py --count 100000 --output report.json`.
This creates a temporary catalog in bounded batches, verifies all four sort modes at the first and
last pages, and measures traced Python allocations. It creates no original image files and requires
no AI libraries. Python 3.14.9 was used for the development measurements below.

The historical benchmark below measured the rating sort before and after migration `0006_browse`
added its ordering index. Ratings and their sort were retired in `0009_remove_ratings`.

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

## Local model comparison

The December 2026 comparison used already-installed weights with OpenCLIP 3.3.0 and ONNX Runtime
1.26.0 on a Ryzen 5 5600X. The pidx adapters ran offline with two CPU inference threads. Each time
is the median of seven warm calls. Image encoding includes preprocessing of a generated 640 × 480
RGB image. Query encoding includes tokenization for one prompt. Model loading and catalog indexing
are outside these timings.

| LAION-2B encoder | Image encoding | Query encoding |
| --- | ---: | ---: |
| ViT-B/32 | 69 ms | 38 ms |
| ViT-B/16 | 183 ms | 40 ms |
| ViT-L/14 | 767 ms | 82 ms |

All three returned the intended landscape first for three text queries over nine generated images.
At the default 0.28 Autotags cutoff, B/32 suggested all three intended landscape tags, B/16 suggested
two, and L/14 suggested one. This illustrates why a cosine cutoff can behave differently across
model spaces. All three classified the generated receipt, letter and spreadsheet as documents and
kept the six other images out of Documents. Explore excluded those three documents and the three
generated text graphics for all models. In a separate Explore check, each of three landscape
illustrations was compared with a darkened copy and a blurred copy. The original scored higher
in five of six comparisons with B/32, three of six with B/16, and six of six with L/14. These
fixtures check basic behavior. Real-photo retrieval, tag precision and recall, and agreement
with human preferences for Explore remain unmeasured.

| InsightFace pack | 640 × 640 detection pass | 112 × 112 recognition pass |
| --- | ---: | ---: |
| Buffalo L | 119 ms | 52 ms |
| Antelope v2 | 119 ms | 95 ms |

Face timing used generated input for detection and a generated crop for recognition. Accuracy on
small or occluded faces, false merges, and missed matches needs labeled faces. The published model
zoo provides comparative recognition results for Buffalo L and Buffalo SC. It omits Antelope v2
from the recognition table. [InsightFace model zoo](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md)
