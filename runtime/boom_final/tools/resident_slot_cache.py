#!/usr/bin/env python3
"""Thread-safe fixed-capacity packed-object cache for resident streaming.

Objects are immutable packed byte slices (expert payloads or row groups). The cache
owns a fixed number of bytearray slots. Readers fill slots in place through
BoundedWeightProvider.read_at_into; no complete tensor or per-read temporary payload
is materialized by the cache itself.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass


class ResidentCacheError(RuntimeError):
    pass


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    waiters: int = 0
    waits: int = 0
    loaded_bytes: int = 0
    evicted_bytes: int = 0
    failures: int = 0
    peak_resident_slots: int = 0


class SlotLease:
    def __init__(self, cache: "PackedSlotCache", key, slot: int, length: int):
        self._cache = cache
        self.key = key
        self.slot = slot
        self.length = length
        self.view = memoryview(cache._slots[slot])[:length]
        self._released = False

    def release(self):
        if self._released:
            return
        self._released = True
        self.view.release()
        self._cache._release(self.key)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


class PackedSlotCache:
    """LRU cache with explicit slot ownership, eviction and blocking backpressure."""

    def __init__(self, *, slot_bytes: int, slot_count: int):
        if slot_bytes <= 0 or slot_count <= 0:
            raise ResidentCacheError("slot_bytes and slot_count must be positive")
        self.slot_bytes = slot_bytes
        self.slot_count = slot_count
        self._slots = [bytearray(slot_bytes) for _ in range(slot_count)]
        self._free = list(range(slot_count))
        self._entries = OrderedDict()  # key -> {slot,length,pins,ready}
        self._cv = threading.Condition()
        self.stats = CacheStats()

    @property
    def capacity_bytes(self) -> int:
        return self.slot_bytes * self.slot_count

    def lease(self, key, length: int, loader) -> SlotLease:
        """Lease key bytes, loading through loader(slot_buffer, length) on miss.

        Concurrent callers for the same key wait for one load. If every slot is
        pinned/loading, callers block in the condition variable: this is intentional
        backpressure rather than unbounded prefetch or silent allocation growth.
        """
        if length <= 0 or length > self.slot_bytes:
            raise ResidentCacheError(f"object length {length} does not fit slot_bytes {self.slot_bytes}")
        with self._cv:
            while True:
                ent = self._entries.get(key)
                if ent is not None:
                    if ent["ready"]:
                        self.stats.hits += 1
                        ent["pins"] += 1
                        self._entries.move_to_end(key)
                        return SlotLease(self, key, ent["slot"], ent["length"])
                    self.stats.waits += 1
                    self._cv.wait()
                    continue

                slot = self._allocate_slot_locked()
                if slot is None:
                    self.stats.waits += 1
                    self._cv.wait()
                    continue

                self.stats.misses += 1
                ent = {"slot": slot, "length": length, "pins": 1, "ready": False}
                self._entries[key] = ent
                break

        try:
            loader(self._slots[slot], length)
        except BaseException:
            with self._cv:
                self.stats.failures += 1
                self._entries.pop(key, None)
                self._free.append(slot)
                self._cv.notify_all()
            raise

        with self._cv:
            ent["ready"] = True
            self.stats.loaded_bytes += length
            self.stats.peak_resident_slots = max(self.stats.peak_resident_slots, self.slot_count - len(self._free))
            self._cv.notify_all()
            return SlotLease(self, key, slot, length)

    def _allocate_slot_locked(self):
        if self._free:
            return self._free.pop()
        for old_key, ent in list(self._entries.items()):
            if ent["ready"] and ent["pins"] == 0:
                del self._entries[old_key]
                self.stats.evictions += 1
                self.stats.evicted_bytes += ent["length"]
                return ent["slot"]
        return None

    def _release(self, key) -> None:
        with self._cv:
            ent = self._entries.get(key)
            if ent is None:
                return
            ent["pins"] -= 1
            if ent["pins"] < 0:
                raise ResidentCacheError("slot pin count underflow")
            self._entries.move_to_end(key)
            self._cv.notify_all()

    def stats_dict(self) -> dict:
        with self._cv:
            return {
                **self.stats.__dict__,
                "slot_bytes": self.slot_bytes,
                "slot_count": self.slot_count,
                "capacity_bytes": self.capacity_bytes,
                "resident_entries": len(self._entries),
                "free_slots": len(self._free),
            }
