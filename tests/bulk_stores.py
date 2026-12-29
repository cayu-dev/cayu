"""Where a test builds a store of hundreds of megabytes or more."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pytest

# The most bytes each store's folder holds while it is built, with its write-ahead log.
BULK_STORE_BYTES = {"overview-scale": 1_900_000_000, "review-scale": 2 * 580_000_000}
# Each store serves two tests, and pytest may run those on two workers that each build it.
ALL_BULK_STORES_BYTES = 2 * sum(BULK_STORE_BYTES.values())


def _memory_for_bulk_stores(memory: Path) -> int:
    """The bytes these stores can use together: what is free and what they hold already."""

    held = 0
    for file in memory.glob("cayu-bulk-*/*"):
        with suppress(FileNotFoundError):
            held += file.stat().st_size
    return shutil.disk_usage(memory).free + held


@contextmanager
def bulk_store_folder(tmp_path_factory: pytest.TempPathFactory, name: str) -> Iterator[Path]:
    """Yield a folder in memory where every bulk store fits at once, else in pytest's folder.

    Writing such a store to disk slows every Docker test on the machine. Docker unmounts a
    container's overlay filesystem when it ends, which writes out all unwritten data on
    that disk first, so removing a container waits for the store.
    """

    if name not in BULK_STORE_BYTES:
        raise ValueError(f"Add {name!r} and its size to BULK_STORE_BYTES.")
    memory = Path("/dev/shm")
    in_memory = memory.is_dir() and _memory_for_bulk_stores(memory) >= ALL_BULK_STORES_BYTES
    folder = (
        Path(tempfile.mkdtemp(prefix=f"cayu-bulk-{name}-", dir=memory))
        if in_memory
        else tmp_path_factory.mktemp(name)
    )
    try:
        yield folder
    finally:
        shutil.rmtree(folder)
