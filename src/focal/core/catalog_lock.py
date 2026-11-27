"""Single application writer lock, held until all workers close."""

from __future__ import annotations

import fcntl
from pathlib import Path
from typing import BinaryIO


def acquire_catalog_lock(data: Path) -> BinaryIO:
    """Hold a nonblocking exclusive process lock until all catalog workers close."""
    data.mkdir(parents=True, exist_ok=True, mode=0o700)
    handle = (data / ".catalog.lock").open("a+b")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise RuntimeError(
            "This pidx library is already open in another application instance"
        ) from None
    return handle
