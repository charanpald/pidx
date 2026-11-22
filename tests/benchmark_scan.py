"""Synthetic bounded-memory scanner benchmark; run manually, not in the test suite."""

from __future__ import annotations

import argparse
import tempfile
import threading
import time
import tracemalloc
from pathlib import Path

from focal.core.scanner import scan
from focal.database.store import Store


def main() -> None:
    """Measure initial scans, unchanged rescans and query allocation using generated JPEGs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=1000)
    count = parser.parse_args().count
    # Use a repeated bounded set of colors with unique dimensions for large counts.
    from PIL import Image

    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        root = directory / "photos"
        root.mkdir()
        for i in range(count):
            Image.new("RGB", (64 + i % 20, 48), (i % 256, 80, 120)).save(root / f"{i}.jpg")
        store = Store(directory / "library.sqlite")
        tracemalloc.start()
        for label in ("first", "incremental"):
            start = time.perf_counter()
            result = scan(store, root, directory / "cache", threading.Event())
            print(f"{label}: {time.perf_counter() - start:.3f}s, {result}")
        start = time.perf_counter()
        assert len(store.page(limit=200)) == min(count, 200)
        print(f"first page: {time.perf_counter() - start:.4f}s")
        print(f"peak Python allocation: {tracemalloc.get_traced_memory()[1] / 1024**2:.2f} MiB")
        tracemalloc.stop()
        store.engine.dispose()


if __name__ == "__main__":
    main()
