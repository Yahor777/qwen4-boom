#!/usr/bin/env python3
"""Bounded direct-I/O weight provider reference implementation.

This is a small executable contract/model for the llama.cpp bounded-runtime patch.
It reads through one fixed-capacity aligned arena, never mmaps or prefaults the model,
and accounts logical requests separately from aligned system-read requests.
"""
from __future__ import annotations

import ctypes
import os
import queue
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path


class BoundedIOError(RuntimeError):
    pass


@dataclass
class WeightProviderStats:
    logical_read_bytes: int = 0
    system_read_request_bytes: int = 0
    system_read_returned_bytes: int = 0
    read_syscalls: int = 0
    direct_read_bytes: int = 0
    buffered_read_bytes: int = 0
    alignment_padding_bytes: int = 0
    fallback_events: int = 0
    stage_allocations: int = 0
    stage_allocated_peak_bytes: int = 0
    zero_fill_bytes: int = 0


def _align_down(value: int, alignment: int) -> int:
    return value & ~(alignment - 1)


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


class _AlignedArena:
    def __init__(self, size: int, alignment: int):
        self.size = size
        self.alignment = alignment
        self.ptr = ctypes.c_void_p()
        if os.name == "nt":
            msvcrt = ctypes.CDLL("msvcrt")
            msvcrt._aligned_malloc.restype = ctypes.c_void_p
            msvcrt._aligned_malloc.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
            msvcrt._aligned_free.argtypes = [ctypes.c_void_p]
            self._free = msvcrt._aligned_free
            self.ptr = ctypes.c_void_p(msvcrt._aligned_malloc(size, alignment))
        else:
            libc = ctypes.CDLL(None, use_errno=True)
            libc.posix_memalign.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_size_t]
            libc.posix_memalign.restype = ctypes.c_int
            libc.free.argtypes = [ctypes.c_void_p]
            self._free = libc.free
            rc = libc.posix_memalign(ctypes.byref(self.ptr), alignment, size)
            if rc != 0:
                self.ptr = ctypes.c_void_p()
        if not self.ptr:
            raise BoundedIOError(f"failed to allocate aligned stage: size={size} alignment={alignment}")

    @property
    def address(self) -> int:
        return int(self.ptr.value or 0)

    def close(self) -> None:
        if self.ptr:
            self._free(self.ptr)
            self.ptr = ctypes.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class BoundedWeightProvider:
    """Synchronous bounded weight reader.

    The fixed stage is the complete scratch allocation of this provider. Reads are
    synchronous, so backpressure is inherent: at most one direct I/O request chain
    is active for a provider instance. A caller can instantiate two providers for
    bounded double buffering, but this reference implementation deliberately does
    not hide unbounded prefetch behind the process.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        stage_bytes: int = 4 * 1024 * 1024,
        direct: bool = True,
        fail_closed: bool = True,
    ):
        self.path = Path(path)
        self.size = self.path.stat().st_size
        self.stats = WeightProviderStats()
        self.fail_closed = fail_closed
        self.alignment = self._detect_alignment()
        if stage_bytes <= 0:
            raise BoundedIOError("stage_bytes must be positive")
        self.stage_bytes = max(_align_up(stage_bytes, self.alignment), 2 * self.alignment)
        self.arena = _AlignedArena(self.stage_bytes, self.alignment)
        self.stats.stage_allocations = 1
        self.stats.stage_allocated_peak_bytes = self.stage_bytes
        self.direct = False
        self._win32 = None
        self.fd = self._open_direct() if direct else self._open_buffered()
        self.direct = bool(direct and self.fd is not None and self._direct_opened)
        if direct and not self.direct:
            if fail_closed:
                self.close()
                raise BoundedIOError(f"unbuffered I/O is unavailable or failed for {self.path}")
            if self.fd is not None:
                try:
                    os.close(self.fd)
                except OSError:
                    pass
                self.fd = None
            self.stats.fallback_events += 1
            self.fd = self._open_buffered()
        if self.fd is None:
            self.close()
            raise BoundedIOError(f"failed to open {self.path}")

    def _detect_alignment(self) -> int:
        # 4096 is a conservative power-of-two sector alignment. On Linux st_blksize
        # is normally 4096 for the target filesystems used by these tests.
        try:
            value = int(self.path.stat().st_blksize)
            if value > 1 and value & (value - 1) == 0:
                return value
        except Exception:
            pass
        return 4096

    def _open_buffered(self):
        self._direct_opened = False
        try:
            return os.open(self.path, os.O_RDONLY)
        except OSError:
            return None

    def _open_direct(self):
        self._direct_opened = False
        if os.name == "nt":
            try:
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                create_file = kernel32.CreateFileW
                create_file.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
                create_file.restype = ctypes.c_void_p
                generic_read = 0x80000000
                file_share_read = 0x00000001
                open_existing = 3
                file_flag_no_buffering = 0x20000000
                handle = create_file(str(self.path), generic_read, file_share_read, None, open_existing, file_flag_no_buffering, None)
                invalid = ctypes.c_void_p(-1).value
                if handle == invalid or not handle:
                    return None
                self._win32 = kernel32
                self._direct_opened = True
                return int(handle)
            except Exception:
                return None
        try:
            fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_DIRECT", 0))
            self._direct_opened = bool(getattr(os, "O_DIRECT", 0))
            return fd
        except OSError:
            return None

    @property
    def has_direct_io(self) -> bool:
        return self.direct

    def close(self) -> None:
        fd = getattr(self, "fd", None)
        if fd is not None:
            if os.name == "nt" and getattr(self, "_win32", None) is not None and getattr(self, "_direct_opened", False):
                self._win32.CloseHandle(ctypes.c_void_p(fd))
            else:
                try:
                    os.close(fd)
                except OSError:
                    pass
            self.fd = None
        arena = getattr(self, "arena", None)
        if arena is not None:
            arena.close()
            self.arena = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _account(self, requested: int, returned: int, direct: bool) -> None:
        st = self.stats
        st.system_read_request_bytes += requested
        st.system_read_returned_bytes += returned
        st.read_syscalls += 1
        if direct:
            st.direct_read_bytes += requested
        else:
            st.buffered_read_bytes += requested

    def _read_into_arena(self, offset: int, length: int) -> int:
        if length > self.stage_bytes:
            raise BoundedIOError(f"internal error: read length {length} exceeds stage {self.stage_bytes}")
        done = 0
        while done < length:
            want = length - done
            if os.name == "nt" and self.direct:
                kernel32 = self._win32
                large = ctypes.c_int64(offset + done)
                newpos = ctypes.c_int64()
                if not kernel32.SetFilePointerEx(ctypes.c_void_p(self.fd), large, ctypes.byref(newpos), 0):
                    raise BoundedIOError(f"SetFilePointerEx failed at {offset + done}: {ctypes.get_last_error()}")
                got = ctypes.c_uint32()
                chunk = min(want, 0xffffffff - (0xffffffff % self.alignment))
                ok = kernel32.ReadFile(ctypes.c_void_p(self.fd), ctypes.c_void_p(self.arena.address + done), chunk, ctypes.byref(got), None)
                self._account(chunk, int(got.value), True)
                if not ok:
                    err = ctypes.get_last_error()
                    if err != 997:  # ERROR_IO_PENDING is not expected for synchronous handles
                        raise BoundedIOError(f"ReadFile failed at {offset + done}: {err}")
                ret = int(got.value)
            elif self.direct:
                libc = ctypes.CDLL(None, use_errno=True)
                pread = getattr(libc, "pread64", None) or libc.pread
                pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_longlong]
                pread.restype = ctypes.c_ssize_t
                ret = int(pread(self.fd, ctypes.c_void_p(self.arena.address + done), want, offset + done))
                self._account(want, max(ret, 0), True)
                if ret < 0:
                    err = ctypes.get_errno()
                    raise BoundedIOError(f"O_DIRECT pread failed at {offset + done}: errno={err}")
            else:
                try:
                    data = os.pread(self.fd, want, offset + done)
                except OSError as e:
                    raise BoundedIOError(f"buffered pread failed at {offset + done}: {e}") from e
                ret = len(data)
                self._account(want, ret, False)
                if ret:
                    ctypes.memmove(self.arena.address + done, data, ret)

            if ret == 0:
                break
            done += ret

        if done < length:
            # A direct aligned range may legally extend past EOF. The caller is not
            # allowed to read logical bytes past EOF, but sector padding is zeroed.
            ctypes.memset(self.arena.address + done, 0, length - done)
            self.stats.zero_fill_bytes += length - done
        return length

    def read_at_into(self, offset: int, length: int, dst, dst_offset: int = 0) -> None:
        """Read exactly into a caller-owned writable buffer without allocating per slice.

        The destination must be a contiguous writable buffer. This is the API used by
        resident streaming caches: packed bytes are copied from the fixed aligned stage
        into a preallocated slot, so a cache hit/miss does not materialize tensor-sized
        temporary objects.
        """
        if offset < 0 or length < 0 or dst_offset < 0:
            raise BoundedIOError("negative offset/length/dst_offset")
        if offset > self.size or length > self.size - offset:
            raise BoundedIOError(f"read past EOF: offset={offset} length={length} size={self.size}")
        view = memoryview(dst)
        if view.readonly or not view.contiguous:
            raise BoundedIOError("destination must be a contiguous writable buffer")
        if view.nbytes < dst_offset + length:
            raise BoundedIOError("destination buffer is too small")
        if length == 0:
            return

        st = self.stats
        st.logical_read_bytes += length
        copied_total = 0
        logical_cap = self.stage_bytes - self.alignment
        # Use the buffer protocol through a ctypes view object. The object itself is
        # metadata only; no payload copy is made. Keep it alive for the copy loop.
        cbuf = (ctypes.c_char * view.nbytes).from_buffer(view)
        dst_addr = ctypes.addressof(cbuf)
        while copied_total < length:
            absolute = offset + copied_total
            aligned_offset = _align_down(absolute, self.alignment)
            pad = absolute - aligned_offset
            logical_len = min(length - copied_total, logical_cap)
            read_len = _align_up(pad + logical_len, self.alignment)
            if read_len > self.stage_bytes:
                raise BoundedIOError("internal error: aligned request exceeds fixed stage")
            self._read_into_arena(aligned_offset, read_len)
            copy_len = min(logical_len, self.size - absolute)
            ctypes.memmove(dst_addr + dst_offset + copied_total, self.arena.address + pad, copy_len)
            copied_total += copy_len
            st.alignment_padding_bytes += read_len - copy_len

    def read_at(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0:
            raise BoundedIOError("negative offset/length")
        out = bytearray(length)
        self.read_at_into(offset, length, out)
        return bytes(out)

    def stats_dict(self) -> dict:
        return asdict(self.stats)


class BoundedDoubleBufferReader:
    """One-worker bounded prefetcher with two slice slots.

    Memory is bounded by one aligned provider stage plus at most two logical slice
    buffers in the producer/consumer pipeline. Python object overhead is outside
    the byte-cap accounting and must be included in a process-level guard.
    """

    def __init__(self, path, *, stage_bytes=4 * 1024 * 1024, max_slice_bytes=1024 * 1024, direct=True):
        self.provider = BoundedWeightProvider(path, stage_bytes=stage_bytes, direct=direct, fail_closed=True)
        self.max_slice_bytes = max_slice_bytes
        if max_slice_bytes <= 0 or max_slice_bytes > self.provider.stage_bytes - self.provider.alignment:
            raise BoundedIOError("max_slice_bytes must fit the bounded logical stage")
        self.output = queue.Queue(maxsize=2)
        self.slots = threading.Semaphore(2)
        self.queued_peak = 0
        self.error = None
        self._done = object()

    def close(self):
        self.provider.close()

    def read_slices(self, slices):
        def worker():
            try:
                for off, n in slices:
                    if n > self.max_slice_bytes:
                        raise BoundedIOError("slice exceeds max_slice_bytes")
                    self.slots.acquire()
                    try:
                        data = self.provider.read_at(off, n)
                    except Exception:
                        self.slots.release()
                        raise
                    self.output.put((off, n, data), block=True)
                    self.queued_peak = max(self.queued_peak, self.output.qsize())
            except Exception as exc:
                self.error = exc
            finally:
                self.output.put(self._done, block=True)

        thread = threading.Thread(target=worker, name="bounded-weight-prefetch", daemon=True)
        thread.start()
        while True:
            item = self.output.get()
            if item is self._done:
                break
            try:
                yield item
            finally:
                self.slots.release()
        thread.join()
        if self.error is not None:
            raise self.error

    def stats_dict(self):
        res = self.provider.stats_dict()
        res.update({
            "prefetch_queue_capacity": 2,
            "prefetch_queued_peak": self.queued_peak,
            "prefetch_max_slice_bytes": self.max_slice_bytes,
            "prefetch_max_completed_buffer_bytes": 2 * self.max_slice_bytes,
        })
        return res


def benchmark_file(
    path: str | os.PathLike[str],
    *,
    stage_bytes: int = 4 * 1024 * 1024,
    direct: bool = True,
    pattern: str = "sequential",
    slice_bytes: int = 1024 * 1024,
    seed: int = 1234,
) -> dict:
    """Run a small synchronous benchmark and return machine-readable counters."""
    import random

    with BoundedWeightProvider(path, stage_bytes=stage_bytes, direct=direct) as provider:
        size = provider.size
        slices = []
        if pattern == "sequential":
            pos = 0
            while pos < size:
                n = min(slice_bytes, size - pos)
                slices.append((pos, n))
                pos += n
        elif pattern == "random":
            rng = random.Random(seed)
            count = max(1, size // slice_bytes)
            for _ in range(count):
                n = min(slice_bytes, size)
                off = rng.randrange(0, size - n + 1)
                slices.append((off, n))
        else:
            raise ValueError(f"unknown pattern: {pattern}")

        t0 = time.perf_counter()
        digest = 0
        logical = 0
        for off, n in slices:
            data = provider.read_at(off, n)
            digest = (digest + sum(data[:64]) + sum(data[-64:]) + len(data)) & 0xffffffff
            logical += n
        wall = time.perf_counter() - t0
        stats = provider.stats_dict()

    return {
        "pattern": pattern,
        "wall_seconds": wall,
        "logical_read_bytes": logical,
        "logical_mib_per_second": logical / wall / 1048576 if wall else None,
        "checksum_control": digest,
        "stats": stats,
    }
