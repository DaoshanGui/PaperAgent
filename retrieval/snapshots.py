"""Small process-local cache for read-only search objects. Publication still verifies disk."""

from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from threading import RLock
from typing import TypeVar, cast

T = TypeVar("T")
_lock = RLock()
_entries: OrderedDict[tuple[Path, str, tuple], tuple[tuple, object]] = OrderedDict()
_LIMIT = 12  # Four generations of chunks, FAISS and BM25.


def _stamp(paths: tuple[Path, ...]) -> tuple:
    return tuple(
        (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
        for s in (p.stat() for p in paths)
    )


def cached(kind: str, paths: tuple[Path, ...], identity: tuple, read: Callable[[], T]) -> T:
    key = (paths[0].parent, kind, identity)
    with _lock:
        try:
            version = _stamp(paths)
        except FileNotFoundError:
            _entries.pop(key, None)
            return read()  # Preserve the loader's error contract.
        entry = _entries.get(key)
        if entry is not None and entry[0] == version:
            _entries.move_to_end(key)
            return cast(T, entry[1])
        value = read()
        if _stamp(paths) != version:
            raise ValueError("index changed while loading, retry with the latest version")
        _entries[key] = (version, value)
        _entries.move_to_end(key)
        if len(_entries) > _LIMIT:
            _entries.popitem(last=False)
        return value


def discard(directory: Path) -> None:
    with _lock:
        for key in list(_entries):
            if key[0] == directory:
                del _entries[key]
