"""Synthetic catalog/query benchmark, not a real-photo decoding or inference benchmark."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
import tracemalloc
from pathlib import Path

from sqlalchemy import insert

from focal.database.store import Photo, Store


def main() -> None:
    """Measure bounded synthetic catalog insertion and first/deep pages for every sort mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=100000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    with tempfile.TemporaryDirectory(prefix="focal-catalog-benchmark-") as directory:
        store = Store(Path(directory) / "library.sqlite")
        tracemalloc.start()
        started = time.perf_counter()
        for start in range(0, args.count, 1000):
            records = [
                dict(
                    path=f"/synthetic/{i:08}.jpg",
                    folder="/synthetic",
                    filename=f"{i:08}.jpg",
                    size=i + 1000,
                    mtime_ns=i,
                    width=800,
                    height=600,
                    checksum=f"{i:064x}",
                    thumbnail="/synthetic-cache",
                    capture=f"2024:01:{i % 28 + 1:02} 12:00:00",
                    favorite=i % 10 == 0,
                    rating=i % 6,
                )
                for i in range(start, min(start + 1000, args.count))
            ]
            with store.session.begin() as session:
                session.execute(insert(Photo), records)
        timings = {}
        for sort in ("capture", "filename", "imported", "size", "rating"):
            for offset in (0, max(0, args.count - 200)):
                started_query = time.perf_counter()
                rows = store.page(offset=offset, sort=sort)
                assert len(rows) == min(200, args.count - offset)
                timings[f"{sort}:{offset}"] = round(time.perf_counter() - started_query, 6)
        result = dict(
            rows=args.count,
            synthetic=True,
            elapsed_seconds=round(time.perf_counter() - started, 3),
            queries_seconds=timings,
            peak_python_mib=round(tracemalloc.get_traced_memory()[1] / 1024**2, 2),
            caveat="Catalog rows only; excludes image decoding, inference, native/Qt allocations and real-photo I/O",
        )
        tracemalloc.stop()
        store.engine.dispose()
    content = json.dumps(result, indent=2) + "\n"
    print(content)
    if args.output:
        args.output.write_text(content)


if __name__ == "__main__":
    main()
