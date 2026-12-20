"""Explicit, bounded storage for homogeneous chemical preparation results."""

from collections import OrderedDict
from numbers import Integral
from threading import Lock
from typing import NamedTuple


class ChemicalCacheInfo(NamedTuple):
    """Counters since the last clear; integrations count published unique misses."""

    hits: int
    misses: int
    integrations: int
    max_entries: int
    currsize: int


class ChemicalPreparationCache:
    """Thread-safe LRU of immutable waited concentration vectors.

    ``max_entries`` bounds the number of vectors held in host memory. Chemical
    inputs, numerical settings and backend determine reuse; graph identity and
    electrochemical experiment settings do not. Entries contain no GPU tensors.

    ``cache_info()`` counts requested hits/misses and successfully integrated
    unique misses. Duplicate misses within one call need only one integration;
    concurrent callers may independently compute the same missing entry.
    ``clear()`` drops entries and resets all counters. Pending writes whose
    individual lookups preceded the clear are discarded; later lookups may
    repopulate the cache, including those within an already-running batch call.
    """

    def __init__(self, max_entries: int = 1024) -> None:
        if isinstance(max_entries, bool) or not isinstance(max_entries, Integral):
            raise TypeError("max_entries must be a positive integer.")
        if max_entries < 1:
            raise ValueError("max_entries must be a positive integer.")
        self._max_entries = int(max_entries)
        self._entries: OrderedDict[tuple, tuple[float, ...]] = OrderedDict()
        self._lock = Lock()
        self._generation = 0
        self._hits = self._misses = self._integrations = 0

    def clear(self) -> None:
        """Empty the cache and reset statistics; discard older pending writes."""
        with self._lock:
            self._entries.clear()
            self._hits = self._misses = self._integrations = 0
            self._generation += 1

    def cache_info(self) -> ChemicalCacheInfo:
        """Return an immutable, consistent snapshot of usage and capacity."""
        with self._lock:
            return ChemicalCacheInfo(self._hits, self._misses, self._integrations,
                                     self._max_entries, len(self._entries))

    def _get(self, key: tuple) -> tuple[tuple[float, ...] | None, int]:
        with self._lock:
            value = self._entries.get(key)
            if value is None:
                self._misses += 1
            else:
                self._hits += 1
                self._entries.move_to_end(key)
            return value, self._generation

    def _publish(self, entries: list[tuple[tuple, tuple[float, ...], int]]) -> None:
        # Publish only after the complete caller batch succeeds. A later failed
        # chunk must not leave partially populated results in this cache.
        with self._lock:
            for key, values, generation in entries:
                if generation != self._generation:
                    continue
                self._entries[key] = values
                self._entries.move_to_end(key)
                self._integrations += 1
                while len(self._entries) > self._max_entries:
                    self._entries.popitem(last=False)


__all__ = ["ChemicalPreparationCache", "ChemicalCacheInfo"]
