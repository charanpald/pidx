"""Measure face grouping with generated embeddings and no inference or photo decoding."""

from __future__ import annotations

import argparse
import json
import random
import tempfile
import threading
from pathlib import Path
from statistics import median
from time import perf_counter

from sqlalchemy import func, select

from focal.ai.clustering import normalize
from focal.ai.faces import FaceService
from focal.database.store import Face, Photo, Store


def populate(store: Store, root: Path, count: int, group_size: int) -> None:
    """Seed one face per synthetic photo using repeatable 512-component embeddings."""
    rng = random.Random(42)
    base: tuple[float, ...] = ()
    with store.session.begin() as session:
        for index in range(count):
            if index % group_size == 0:
                base = normalize([rng.uniform(-1, 1) for _ in range(512)])
            vector = normalize([value + rng.uniform(-0.01, 0.01) for value in base])
            photo_id = index + 1
            asset = root / f"{index}.json"
            asset.write_text(json.dumps(vector))
            session.add(
                Photo(
                    id=photo_id,
                    path=f"/synthetic/{index}.jpg",
                    filename=f"{index}.jpg",
                    folder="/synthetic",
                    size=1,
                    mtime_ns=1,
                    width=1,
                    height=1,
                    checksum=str(index),
                    thumbnail="/synthetic",
                    capture="2024:08:01 12:00:00",
                    latitude=51.5,
                    longitude=-0.12,
                )
            )
            session.flush()
            session.add(
                Face(
                    photo_id=photo_id,
                    model_id="benchmark",
                    source_checksum=str(index),
                    ordinal=0,
                    x1=0.0,
                    y1=0.0,
                    x2=1.0,
                    y2=1.0,
                    score=1.0,
                    embedding_path=str(asset),
                    dimensions=512,
                    thumbnail="/synthetic",
                )
            )


def main() -> None:
    """Report median elapsed grouping time and verify the expected identities."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=2200)
    parser.add_argument("--group-size", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if min(args.count, args.group_size, args.repeat) < 1:
        parser.error("count, group size, and repeats must be positive")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        store = Store(root / "library.sqlite")
        populate(store, root, args.count, args.group_size)
        service = FaceService(store)
        durations = []
        for _ in range(args.repeat):
            start = perf_counter()
            count = service.cluster(0.7, threading.Event(), regroup=True)
            durations.append(perf_counter() - start)
            with store.session() as session:
                groups = session.scalar(select(func.count(Face.person_id.distinct())))
            assert count == args.count
            assert groups == (args.count + args.group_size - 1) // args.group_size
        print(f"{args.count} faces, groups of {args.group_size}: {median(durations):.3f} s")
        store.engine.dispose()


if __name__ == "__main__":
    main()
