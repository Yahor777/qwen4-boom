"""Sampled diagnostic guard, not a proof of strict attribution or a launcher.

The caller supplies fresh Windows counters (never zero-fill failed probes), starts
a separate heartbeat before resume, and terminates only its own job on any error.
Keep native allocation limits and all existing preflight/operational stops.
"""
import math

G = 1 << 30
MAX_GAP_NS = 100_000_000  # 100 ms ceiling; aim for <=20 ms polling
MAX_WALL_NS = 40_000_000_000


def _counter(row, key, *, zero=False):
    v = row.get(key) if isinstance(row, dict) else None
    if type(v) is not int or v < (0 if zero else 1):
        raise RuntimeError(f"unavailable/invalid {key}")
    return v


def _time_ns(t):
    if (type(t) not in (int, float) or not 0 <= t <= 40 or
            not math.isfinite(t)):
        raise RuntimeError("invalid elapsed time or 40 s wall limit")
    return round(t * 1_000_000_000)


def _machine(row):
    read = _counter(row, "read", zero=True)
    write = _counter(row, "write", zero=True)
    return (read + write, _counter(row, "gpu"), _counter(row, "shared", zero=True),
            _counter(row, "cache"))


class WatchdogGate:
    """One sampler writer and a separate heartbeat reader. All errors are sticky."""

    def __init__(self, base):
        disk, self.gpu, self.shared, self.cache = _machine(base)
        if disk > 100_000_000 or self.gpu > 2 * G:
            raise RuntimeError("busy GPU or disk before resume")
        self.last_ns = 0
        self.failure = None

    def heartbeat(self, elapsed):
        """Call at <=20 ms intervals independently of blocking measurement."""
        if self.failure:
            raise RuntimeError(self.failure)
        try:
            ns = _time_ns(elapsed)
            if ns - self.last_ns > MAX_GAP_NS:
                raise RuntimeError("sample gap >100 ms")
            if ns >= MAX_WALL_NS:
                raise RuntimeError("40 s wall limit")
        except RuntimeError as err:
            self.failure = str(err)
            raise

    def sample(self, row):
        """row.t = monotonically elapsed seconds at the END of fresh probing."""
        elapsed = row.get("t") if isinstance(row, dict) else None
        self.heartbeat(elapsed)
        try:
            ns = _time_ns(elapsed)
            if ns <= self.last_ns:
                raise RuntimeError("stale or out-of-order sample")
            disk, gpu, shared, cache = _machine(row)
            rss = _counter(row, "rss")
            private = _counter(row, "private")
            peak = _counter(row, "peak_wset")
            commit_peak = _counter(row, "peak_pagefile")
            available = _counter(row, "available")
            if peak < rss or commit_peak < private:
                raise RuntimeError("inconsistent Windows peak counters")
            if peak > 18 * G // 10 or commit_peak > 11 * G // 2:
                raise RuntimeError("working-set/commit early stop")
            if available <= 5 * G:
                raise RuntimeError("low available RAM")
            if peak + max(0, shared - self.shared) + max(0, cache - self.cache) > 2 * G:
                raise RuntimeError("RAM proxy >2 GiB")
            if gpu > 15 * G // 2 or gpu - self.gpu > 6 * G:
                raise RuntimeError("GPU dedicated threshold")
            if disk > 1_400_000_000:
                raise RuntimeError("physical disk read+write threshold")
            if self.failure:
                raise RuntimeError(self.failure)
            self.last_ns = ns
        except RuntimeError as err:
            self.failure = str(err)
            raise
