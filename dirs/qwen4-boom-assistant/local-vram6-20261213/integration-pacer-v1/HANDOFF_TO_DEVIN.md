# Owner hardware integration — actual local build and two guarded load attempts (2026-12-13)
Keep owner contract: 6 GiB VRAM, 2 GiB RAM, 2 physical cores (logical 0–3), SSD 1400 MB/s, <=20 decimal GB incl vision, 100 accepted tok/s, 128K–1M, 10 requests, BF16 quality target. No main merge, no new model weights. Existing source baseline 59b716523 + owner local dirty stream patch, not a clean PR65 rebuild.

**Compiled actual runtime:** isolated incremental MSVC relink from 45 existing object files, with newly compiled llama-mmap.cpp. llama-server --version succeeds (build 12973). Existing runtime/model files untouched. Exact source patch and header below; port to canonical branch, review and add regression. LLAMA_BOOM_READ_BPS is opt-in; disabled preserves read path; enabled caps Win32 synchronous llama_file requests to <=1 MiB aligned chunks, serializes actual syscall and uses high-resolution waitable timer. Expert stream path already uses llama_file::read_raw. Metadata gguf_init_from_file and mmap/page faults can bypass this limiter; physical PDH remains necessary; no strict physical enforcement claim.

**Real-byte regression:** separate C++ harness linked against patched object, 4 actual model ranges of 3,145,781 bytes each, unaligned/EOF, direct vs buffered: exact byte parity, no fallback, 16+16 syscalls, 25,182,420 charged bytes, elapsed 0.324118s, 77.6953 MB/s with configured 80 MB/s. Windows direct alignment 4096. Original GGUF size 19,147,716,088 bytes. No weight modifications.

**Full model diagnostic failed before generation:** isolated server, same GGUF, --load-mode dio --lazy-mode on --fit off -ngl all -c 512 -b 1 -ub 1 -t 4 -tb 4 --parallel 1, LLAMA_BOOM_READ_BPS=1e9, stage1MiB, fail closed, 2GiB hard private commit Job Object + 2GiB RSS/shared telemetry, 2 physical cores, PDH read/write cap. (Private committed memory cap is a conservative extra guard, not equivalent to actual resident RAM; the failure cannot yet be attributed solely to physical VRAM.)
- 1024 MiB cache: pinned allocation fails, CPU fallback fails at 286,064,672 B, Vulkan_Host buffer error, no tokens.
- 512 MiB cache + --no-host: Vulkan0 allocation 704,345,344 B fails, ErrorOutOfDeviceMemory, no tokens. Both processes exited 1; other preexisting stopped llama-cli untouched. Sampling raced with short-lived process, no reliable measured peak for either run.
- Next concrete task: canonical integration of paced I/O + allocator/placement ledger for WDDM/Job Object, print allocation name, memory type, heap budget, commit/RSS and lifetime BEFORE each allocation; bound staging; distinguish GPU driver commit from actual RAM residency. Do not silently relax owner resource limits or claim run succeeded. Then provide one executable guarded profile. User wants real model rather than another arithmetic frontier. Shared-bank and block-memory oracle negative in latest PR65, so do not promote those as trained model.
- Local artifacts: E:\qwen4-boom-assistant\local-vram6-20261213\integration-pacer-v1\ (prepare.py, build_manifest.json, patched cpp, header, test harness, both report and stderr logs, isolated bin). Below is portable source diff against current owner source; adapt context to canonical branch.

## Header src/boom_read_pacer.h
```cpp
#pragma once
#include <chrono>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <limits>
#include <algorithm>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

// Process-wide issue-rate pacing. Not a physical disk bandwidth guarantee.
class BoomReadPacer {
    using Clock = std::chrono::steady_clock;
    using Ns = std::chrono::nanoseconds;
    const uint64_t rate_;
    std::mutex mutex_;
    Clock::time_point next_ = Clock::time_point::min();
    static void wait_until(Clock::time_point target) {
#ifdef _WIN32
        struct Timer {
            HANDLE h = CreateWaitableTimerExW(nullptr, nullptr, 0x2, TIMER_MODIFY_STATE | SYNCHRONIZE);
            ~Timer() { if (h) CloseHandle(h); }
        };
        thread_local Timer timer;
        if (timer.h) {
            const auto remaining = std::chrono::duration_cast<Ns>(target-Clock::now()).count();
            if (remaining <= 0) return;
            LARGE_INTEGER due;
            due.QuadPart = -std::max<int64_t>(1, (remaining+99)/100);
            if (SetWaitableTimer(timer.h, &due, 0, nullptr, nullptr, FALSE) &&
                WaitForSingleObject(timer.h, INFINITE)==WAIT_OBJECT_0) return;
        }
#endif
        std::this_thread::sleep_until(target);
    }
public:
    static constexpr uint64_t chunk_max = 1024*1024;
    explicit BoomReadPacer(uint64_t rate): rate_(rate) {
        if (rate > 1400000000ULL || (rate && rate < 1000000ULL))
            throw std::invalid_argument("invalid model read rate");
    }
    uint64_t chunk(uint64_t remaining, uint64_t alignment = 1) const {
        if (!alignment || alignment > chunk_max || remaining % alignment)
            throw std::invalid_argument("invalid aligned request");
        return rate_ ? std::min(remaining, chunk_max / alignment * alignment) : remaining;
    }
    Clock::time_point before_read(uint64_t bytes) {
        if (!rate_ || !bytes) return Clock::now();
        if (bytes > chunk_max) throw std::invalid_argument("oversized paced read");
        std::unique_lock<std::mutex> guard(mutex_);
        auto now = Clock::now();
        while (now < next_) { wait_until(next_); now = Clock::now(); }
        // Charge physical request length, including alignment padding. No accumulated credits.
        const auto ns = (bytes * 1000000000ULL + rate_ - 1) / rate_;
        next_ = now + Ns(ns);
        return now;
    }
};
```
## Source diff
```diff
--- a/src/llama-mmap.cpp
+++ b/src/llama-mmap.cpp
@@ -34,6 +34,7 @@
     #include <malloc.h>
     #include <windows.h>
     #include <io.h>
+    #include "boom_read_pacer.h"
 #endif
 
 #if defined(__APPLE__)
@@ -50,6 +51,50 @@
 
 // TODO: consider moving to llama-impl.h if needed in more places
 #if defined(_WIN32)
+// Local diagnostic opt-in. Covers llama_file Win32 synchronous reads only.
+static uint64_t llama_boom_read_bps() {
+    static const uint64_t rate = []() -> uint64_t {
+        const char * s = std::getenv("LLAMA_BOOM_READ_BPS");
+        if (!s || !*s) return 0;
+        for (const char * p = s; *p; ++p) {
+            if (*p < '0' || *p > '9') throw std::invalid_argument("invalid LLAMA_BOOM_READ_BPS");
+        }
+        char * end = nullptr;
+        errno = 0;
+        const auto v = std::strtoull(s, &end, 10);
+        if (errno || *end || v > 1400000000ULL || (v && v < 1000000ULL)) {
+            throw std::invalid_argument("LLAMA_BOOM_READ_BPS out of range");
+        }
+        return v;
+    }();
+    return rate;
+}
+
+static size_t llama_boom_read_chunk(size_t n, size_t alignment = 1) {
+    if (!llama_boom_read_bps()) return n;
+    if (!alignment || alignment > BoomReadPacer::chunk_max || n % alignment)
+        throw std::invalid_argument("invalid paced read alignment");
+    return std::min<size_t>(n, BoomReadPacer::chunk_max / alignment * alignment);
+}
+
+static BOOL llama_boom_read_file(HANDLE file, void * ptr, DWORD count, DWORD * got) {
+    if (!llama_boom_read_bps()) return ReadFile(file, ptr, count, got, NULL);
+    static BoomReadPacer pacer(llama_boom_read_bps());
+    static std::mutex issue_mutex;
+    // Serialize synchronous calls to preserve actual issue ordering, including when
+    // a worker is descheduled after reserving a slot. No catch-up after slow reads.
+    BOOL result;
+    DWORD error;
+    {
+        std::lock_guard<std::mutex> guard(issue_mutex);
+        pacer.before_read(count);
+        result = ReadFile(file, ptr, count, got, NULL);
+        error = GetLastError();
+    }
+    SetLastError(error);
+    return result;
+}
+
 static std::string llama_format_win_err(DWORD err) {
     LPSTR buf;
     size_t size = FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
@@ -314,10 +359,10 @@
             const size_t read_size = std::min(len, size - read_offset);
             size_t bytes_read = 0;
             while (bytes_read < read_size) {
-                const DWORD to_read = (DWORD) std::min<size_t>(read_size - bytes_read, MAXDWORD);
+                const DWORD to_read = (DWORD) llama_boom_read_chunk(std::min<size_t>(read_size - bytes_read, MAXDWORD));
                 DWORD chunk_read = 0;
-                BOOL result = ReadFile(fp_win32, reinterpret_cast<char *>(ptr) + bytes_read,
-                                       to_read, &chunk_read, NULL);
+                BOOL result = llama_boom_read_file(fp_win32, reinterpret_cast<char *>(ptr) + bytes_read,
+                                       to_read, &chunk_read);
                 stats.account_syscall(to_read, chunk_read, false);
                 if (!result) {
                     throw std::runtime_error(format("read error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
@@ -345,12 +390,12 @@
         }
 
         size_t bytes_read = 0;
-        const size_t max_read_size = (size_t) MAXDWORD & ~(alignment - 1);
+        const size_t max_read_size = llama_boom_read_chunk((size_t) MAXDWORD & ~(alignment - 1), alignment);
         while (error == ERROR_SUCCESS && bytes_read < len) {
             const DWORD to_read = (DWORD) std::min(len - bytes_read, max_read_size);
             DWORD chunk_read = 0;
-            BOOL result = ReadFile(fp_win32_direct, reinterpret_cast<char *>(ptr) + bytes_read,
-                                   to_read, &chunk_read, NULL);
+            BOOL result = llama_boom_read_file(fp_win32_direct, reinterpret_cast<char *>(ptr) + bytes_read,
+                                   to_read, &chunk_read);
             stats.account_syscall(to_read, chunk_read, true);
             if (!result) {
                 error = GetLastError();
```
