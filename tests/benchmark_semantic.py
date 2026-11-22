"""Manual deterministic vector benchmark; never downloads models or decodes real photos."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import tempfile
import threading
import time
import tracemalloc
from pathlib import Path
from typing import NoReturn

from PIL import Image

from focal.ai.clustering import normalize
from focal.ai.semantic_search import SemanticService
from focal.core.search import SearchFilters
from focal.database.store import ImageEmbedding, Photo, Store


def main() -> None:
    """Measure synthetic vector indexing and retrieval without loading photo originals or weights."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--dimensions", type=int, default=512)
    arguments = parser.parse_args()
    if not 1 <= arguments.count <= 100000 or not 1 <= arguments.dimensions <= 4096:
        parser.error("count must be 1–100000; dimensions must be 1–4096")
    rng = random.Random(42)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        store = Store(root / "db")
        first: tuple[float, ...] = ()
        with store.session.begin() as session:
            for i in range(arguments.count):
                vector = normalize([rng.uniform(-1, 1) for _ in range(arguments.dimensions)])
                if not first:
                    first = vector
                data = json.dumps(vector).encode()
                path = root / f"{i}.json"
                path.write_bytes(data)
                photo = Photo(
                    path=f"/synthetic/{i}.jpg",
                    filename=f"{i}.jpg",
                    folder="/synthetic",
                    size=1,
                    mtime_ns=1,
                    width=1,
                    height=1,
                    checksum=str(i),
                    thumbnail="/synthetic",
                )
                session.add(photo)
                session.flush()
                session.add(
                    ImageEmbedding(
                        photo_id=photo.id,
                        model_id="benchmark",
                        source_checksum=str(i),
                        path=str(path),
                        digest=hashlib.sha256(data).hexdigest(),
                        dimensions=len(vector),
                    )
                )

        class Provider:
            """Represent provider state and behavior."""

            model_id = "benchmark"

            def encode_text(self, texts: list[str]) -> list[tuple[float, ...]]:
                """Encode the supplied concepts into deterministic test embeddings."""
                return [first for _ in texts]

            def encode_image(self, image: Image.Image) -> NoReturn:
                """Encode the synthetic image into a deterministic test embedding."""
                raise AssertionError("Benchmark must not load images")

        service = SemanticService(store)
        tracemalloc.start()
        start = time.perf_counter()
        service.rebuild("benchmark", threading.Event())
        print(
            f"Build {arguments.count} × {arguments.dimensions}: {time.perf_counter() - start:.3f}s"
        )
        start = time.perf_counter()
        hits = service.search(Provider(), "synthetic", SearchFilters(), threading.Event(), limit=20)
        print(f"Search including catalog revision check: {time.perf_counter() - start:.3f}s")
        assert hits[0].photo_id == 1
        print(
            f"Backend: {'FAISS' if service.vector_index('benchmark').loaded is not None else 'streaming'}"
        )
        print(
            f"Peak traced Python allocations: {tracemalloc.get_traced_memory()[1] / 1024**2:.2f} MiB (excludes native memory)"
        )
        tracemalloc.stop()
        store.engine.dispose()


if __name__ == "__main__":
    main()
