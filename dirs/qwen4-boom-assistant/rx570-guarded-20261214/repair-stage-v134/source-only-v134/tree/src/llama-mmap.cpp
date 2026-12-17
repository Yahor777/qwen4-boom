#include "llama-mmap.h"

#include "llama-impl.h"

#include "ggml.h"
#include "ggml-boom-io.h"

#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <cerrno>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#ifdef __has_include
    #if __has_include(<unistd.h>)
        #include <unistd.h>
        #include <fcntl.h>
        #include <sys/stat.h>
        #if defined(_POSIX_MAPPED_FILES)
            #include <sys/mman.h>
        #endif
        #if defined(_POSIX_MEMLOCK_RANGE)
            #include <sys/resource.h>
        #endif
    #endif
#endif

#if defined(_WIN32)
    #define WIN32_LEAN_AND_MEAN
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <malloc.h>
    #include <windows.h>
    #include <io.h>
#endif

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

#ifdef _WIN32
#    define llama_mmap_ftell _ftelli64
#    define llama_mmap_fseek _fseeki64
#else
#    define llama_mmap_ftell ftello
#    define llama_mmap_fseek fseeko
#endif

// TODO: consider moving to llama-impl.h if needed in more places
#if defined(_WIN32)
static size_t llama_boom_read_chunk(size_t n, size_t alignment = 1) {
    if (!ggml_boom_io_max_bps()) return n;
    if (!alignment || alignment > GGML_BOOM_IO_PACED_CHUNK_MAX || n % alignment)
        throw std::invalid_argument("invalid paced read alignment");
    return std::min<size_t>(n, GGML_BOOM_IO_PACED_CHUNK_MAX / alignment * alignment);
}

static BOOL llama_boom_read_file(HANDLE file, void * ptr, DWORD count, DWORD * got) {
    if (!ggml_boom_io_max_bps()) return ReadFile(file, ptr, count, got, NULL);
    ggml_boom_pace_read_request(count);
    return ReadFile(file, ptr, count, got, NULL);
}

static std::string llama_format_win_err(DWORD err) {
    LPSTR buf;
    size_t size = FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                 NULL, err, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), (LPSTR)&buf, 0, NULL);
    if (!size) {
        return "FormatMessageA failed";
    }
    std::string ret(buf, size);
    LocalFree(buf);
    return ret;
}
#endif

#if defined(__linux__)
static size_t llama_boom_probe_direct_io_alignment(int fd, size_t file_size, size_t fallback) {
    static const size_t candidates[] = { 4096, 2048, 1024, 512 };

    void * ptr = nullptr;
    if (posix_memalign(&ptr, 4096, 4096) != 0) {
        return fallback;
    }

    size_t best = 0;
    for (const size_t candidate : candidates) {
        if (candidate > file_size) {
            continue;
        }
        errno = 0;
        const ssize_t n = pread(fd, ptr, candidate, 0);
        if (n == (ssize_t) candidate) {
            best = candidate;
            continue;
        }
        if (errno != EINVAL) {
            break;
        }
    }

    free(ptr);
    return best != 0 ? best : fallback;
}
#endif

size_t llama_boom_direct_io_stage_bytes() {
    const char * env = std::getenv("LLAMA_BOOM_IO_STAGE_BYTES");
    if (env == nullptr || *env == 0) {
        return LLAMA_DIRECT_IO_BUFFER_SIZE;
    }

    char * end = nullptr;
    errno = 0;
    const unsigned long long value = std::strtoull(env, &end, 10);
    if (errno != 0 || end == env || *end != 0 || value == 0 || value > 512ull*1024ull*1024ull) {
        throw std::runtime_error(format("invalid LLAMA_BOOM_IO_STAGE_BYTES='%s' (expected 1..536870912 bytes)", env));
    }
    return (size_t) value;
}

bool llama_boom_direct_io_fail_closed() {
    const char * env = std::getenv("LLAMA_BOOM_IO_FAIL_CLOSED");
    if (env == nullptr) {
        return false;
    }
    return std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 || std::strcmp(env, "yes") == 0 || std::strcmp(env, "on") == 0;
}

static size_t llama_boom_align_up(size_t value, size_t alignment) {
    return alignment <= 1 ? value : (value + alignment - 1) & ~(alignment - 1);
}

static void * llama_boom_aligned_alloc(size_t alignment, size_t size) {
#if defined(_WIN32)
    return _aligned_malloc(size, alignment);
#else
    void * ptr = nullptr;
    return posix_memalign(&ptr, alignment, size) == 0 ? ptr : nullptr;
#endif
}

static void llama_boom_aligned_free(void * ptr) {
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

struct llama_file_io_counters {
    std::atomic<uint64_t> logical_read_bytes{0};
    std::atomic<uint64_t> system_read_request_bytes{0};
    std::atomic<uint64_t> system_read_returned_bytes{0};
    std::atomic<uint64_t> read_syscalls{0};
    std::atomic<uint64_t> direct_read_bytes{0};
    std::atomic<uint64_t> buffered_read_bytes{0};
    std::atomic<uint64_t> logical_write_bytes{0};
    std::atomic<uint64_t> system_write_request_bytes{0};
    std::atomic<uint64_t> system_write_returned_bytes{0};
    std::atomic<uint64_t> write_syscalls{0};
    std::atomic<uint64_t> alignment_padding_bytes{0};
    std::atomic<uint64_t> fallback_events{0};
    std::atomic<uint64_t> stage_allocations{0};
    std::atomic<uint64_t> stage_allocated_peak_bytes{0};

    llama_file_io_stats snapshot() const {
        llama_file_io_stats res;
        res.logical_read_bytes         = logical_read_bytes.load();
        res.system_read_request_bytes  = system_read_request_bytes.load();
        res.system_read_returned_bytes = system_read_returned_bytes.load();
        res.read_syscalls              = read_syscalls.load();
        res.direct_read_bytes          = direct_read_bytes.load();
        res.buffered_read_bytes        = buffered_read_bytes.load();
        res.logical_write_bytes        = logical_write_bytes.load();
        res.system_write_request_bytes = system_write_request_bytes.load();
        res.system_write_returned_bytes = system_write_returned_bytes.load();
        res.write_syscalls             = write_syscalls.load();
        res.alignment_padding_bytes    = alignment_padding_bytes.load();
        res.fallback_events            = fallback_events.load();
        res.stage_allocations          = stage_allocations.load();
        res.stage_allocated_peak_bytes = stage_allocated_peak_bytes.load();
        return res;
    }

    void account_logical(uint64_t bytes) {
        logical_read_bytes += bytes;
    }

    void account_syscall(uint64_t requested, uint64_t returned, bool direct) {
        system_read_request_bytes  += requested;
        system_read_returned_bytes += returned;
        read_syscalls              += 1;
        if (direct) {
            direct_read_bytes += requested;
        } else {
            buffered_read_bytes += requested;
        }
    }

    void account_write(uint64_t requested, uint64_t returned) {
        logical_write_bytes        += requested;
        system_write_request_bytes += requested;
        system_write_returned_bytes += returned;
        write_syscalls             += 1;
    }
};

struct llama_file_io_registry {
    struct entry {
        const llama_file_io_counters * counters;
        std::string name;
    };

    std::mutex mutex;
    std::vector<entry> active;
    llama_file_io_stats cumulative;
    uint64_t stage_allocated_peak = 0;
    std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
    std::atomic<int64_t> last_write_ms{0};
    bool exit_registered = false;

    static const char * ledger_path() {
        const char * path = std::getenv("LLAMA_BOOM_IO_RATE_LEDGER");
        return path && *path ? path : nullptr;
    }

    static void add_total(llama_file_io_stats & total, const llama_file_io_stats & cur) {
        total.logical_read_bytes         += cur.logical_read_bytes;
        total.system_read_request_bytes  += cur.system_read_request_bytes;
        total.system_read_returned_bytes += cur.system_read_returned_bytes;
        total.read_syscalls              += cur.read_syscalls;
        total.direct_read_bytes          += cur.direct_read_bytes;
        total.buffered_read_bytes        += cur.buffered_read_bytes;
        total.logical_write_bytes        += cur.logical_write_bytes;
        total.system_write_request_bytes += cur.system_write_request_bytes;
        total.system_write_returned_bytes += cur.system_write_returned_bytes;
        total.write_syscalls             += cur.write_syscalls;
        total.alignment_padding_bytes    += cur.alignment_padding_bytes;
        total.fallback_events            += cur.fallback_events;
        total.stage_allocations          += cur.stage_allocations;
        total.stage_allocated_peak_bytes  = std::max(total.stage_allocated_peak_bytes, cur.stage_allocated_peak_bytes);
    }

    void write_locked(const char * reason) {
        const char * path = ledger_path();
        if (!path) {
            return;
        }
        llama_file_io_stats total = cumulative;
        size_t active_count = active.size();
        for (const auto & item : active) {
            add_total(total, item.counters->snapshot());
        }
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count();
        ggml_boom_io_stats gguf_stats{};
        ggml_boom_io_stats_snapshot(&gguf_stats);
        const uint64_t accounted_request_bytes = total.system_read_request_bytes + total.system_write_request_bytes + gguf_stats.gguf_read_request_bytes;
        FILE * out = fopen(path, "w");
        if (!out) {
            return;
        }
        const char * rate_env = std::getenv("LLAMA_BOOM_IO_MAX_BPS");
        if (!rate_env || !*rate_env) {
            rate_env = std::getenv("LLAMA_BOOM_READ_BPS");
        }
        uint64_t configured_rate = 0;
        if (rate_env && *rate_env) {
            char * end = nullptr;
            const auto parsed = std::strtoull(rate_env, &end, 10);
            if (end != rate_env && end && *end == 0) {
                configured_rate = parsed;
            }
        }
        fprintf(out, "{\n");
        fprintf(out, "  \"schema\": \"qwen4boom.runtime-io-rate-ledger.v2\",\n");
        fprintf(out, "  \"reason\": \"%s\",\n", reason);
        fprintf(out, "  \"elapsed_nanoseconds\": %lld,\n", (long long) elapsed);
        fprintf(out, "  \"configured_rate_bps\": %" PRIu64 ",\n", configured_rate);
        fprintf(out, "  \"active_file_count\": %zu,\n", active_count);
        fprintf(out, "  \"logical_read_bytes\": %" PRIu64 ",\n", total.logical_read_bytes);
        fprintf(out, "  \"system_read_request_bytes\": %" PRIu64 ",\n", total.system_read_request_bytes);
        fprintf(out, "  \"system_read_returned_bytes\": %" PRIu64 ",\n", total.system_read_returned_bytes);
        fprintf(out, "  \"read_syscalls\": %" PRIu64 ",\n", total.read_syscalls);
        fprintf(out, "  \"direct_read_bytes\": %" PRIu64 ",\n", total.direct_read_bytes);
        fprintf(out, "  \"buffered_read_bytes\": %" PRIu64 ",\n", total.buffered_read_bytes);
        fprintf(out, "  \"logical_write_bytes\": %" PRIu64 ",\n", total.logical_write_bytes);
        fprintf(out, "  \"system_write_request_bytes\": %" PRIu64 ",\n", total.system_write_request_bytes);
        fprintf(out, "  \"system_write_returned_bytes\": %" PRIu64 ",\n", total.system_write_returned_bytes);
        fprintf(out, "  \"write_syscalls\": %" PRIu64 ",\n", total.write_syscalls);
        fprintf(out, "  \"alignment_padding_bytes\": %" PRIu64 ",\n", total.alignment_padding_bytes);
        fprintf(out, "  \"fallback_events\": %" PRIu64 ",\n", total.fallback_events);
        fprintf(out, "  \"stage_allocations\": %" PRIu64 ",\n", total.stage_allocations);
        fprintf(out, "  \"stage_allocated_peak_bytes\": %" PRIu64 ",\n", total.stage_allocated_peak_bytes);
        fprintf(out, "  \"gguf_read_request_bytes\": %" PRIu64 ",\n", gguf_stats.gguf_read_request_bytes);
        fprintf(out, "  \"gguf_read_returned_bytes\": %" PRIu64 ",\n", gguf_stats.gguf_read_returned_bytes);
        fprintf(out, "  \"gguf_read_syscalls\": %" PRIu64 ",\n", gguf_stats.gguf_read_syscalls);
        fprintf(out, "  \"paced_read_bytes\": %" PRIu64 ",\n", gguf_stats.paced_read_bytes);
        fprintf(out, "  \"paced_read_requests\": %" PRIu64 ",\n", gguf_stats.paced_read_requests);
        fprintf(out, "  \"paced_wait_nanoseconds\": %" PRIu64 ",\n", gguf_stats.paced_wait_nanoseconds);
        fprintf(out, "  \"accounted_read_write_request_bytes\": %" PRIu64 ",\n", accounted_request_bytes);
        fprintf(out, "  \"metadata_gguf_header_bytes_included\": true,\n");
        fprintf(out, "  \"boundary\": \"aggregate llama_file plus gguf file-reader workload accounting at snapshot time; mmap/page-fault traffic is not included and system request bytes are not a kernel proof of physical device sectors\"\n");
        fprintf(out, "}\n");
        fclose(out);
    }

    void write(const char * reason) {
        std::lock_guard<std::mutex> guard(mutex);
        write_locked(reason);
    }

    void note_activity() {
        if (!ledger_path()) {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
        int64_t last = last_write_ms.load(std::memory_order_relaxed);
        if (last != 0 && now_ms - last < 1000) {
            return;
        }
        if (last_write_ms.compare_exchange_strong(last, now_ms, std::memory_order_relaxed)) {
            write("periodic");
        }
    }

    void add_file(const llama_file_io_counters * counters, const char * name) {
        std::lock_guard<std::mutex> guard(mutex);
        active.push_back({counters, name ? name : ""});
        if (!exit_registered) {
            std::atexit([]() { instance().write("atexit"); });
            exit_registered = true;
        }
    }

    void remove_file(const llama_file_io_counters * counters) {
        std::lock_guard<std::mutex> guard(mutex);
        for (size_t i = 0; i < active.size(); ++i) {
            if (active[i].counters == counters) {
                add_total(cumulative, counters->snapshot());
                active.erase(active.begin() + i);
                return;
            }
        }
    }

    static llama_file_io_registry & instance() {
        static auto * registry = new llama_file_io_registry();
        return *registry;
    }
};

static void llama_boom_io_note_activity() {
    llama_file_io_registry::instance().note_activity();
}

// llama_file

struct llama_file::impl {
#if defined(_WIN32)
    // Keep the buffered handle as the logical cursor; the direct handle only issues aligned I/O.
    HANDLE fp_win32        = INVALID_HANDLE_VALUE;
    HANDLE fp_win32_direct = INVALID_HANDLE_VALUE;

    std::string GetErrorMessageWin32(DWORD error_code) const {
        std::string ret;
        LPSTR lpMsgBuf = NULL;
        DWORD bufLen = FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                    NULL, error_code, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), (LPSTR)&lpMsgBuf, 0, NULL);
        if (!bufLen) {
            ret = format("Win32 error code: %lx", error_code);
        } else {
            ret = lpMsgBuf;
            LocalFree(lpMsgBuf);
        }

        while (!ret.empty() && (ret.back() == '\r' || ret.back() == '\n')) {
            ret.pop_back();
        }

        return ret;
    }

    impl(const char * fname, size_t direct_alignment, bool direct_clone) : fname(fname) {
        GGML_UNUSED(direct_clone);
        init_buffered_io("rb");
        DWORD error = ERROR_SUCCESS;
        if (!init_direct_io(error, true, direct_alignment)) {
            throw std::runtime_error(format("failed to open independent file '%s' with unbuffered I/O: %s",
                                            fname, GetErrorMessageWin32(error).c_str()));
        }
    }

    impl(const char * fname, const char * mode, const bool use_direct_io = false) : fname(fname) {
        init_buffered_io(mode);
        if (use_direct_io && std::strcmp(mode, "rb") == 0) {
            DWORD error = ERROR_SUCCESS;
            if (!init_direct_io(error)) {
                if (llama_boom_direct_io_fail_closed()) {
                    throw std::runtime_error(format("failed to open file '%s' with unbuffered I/O: %s",
                                                    fname, GetErrorMessageWin32(error).c_str()));
                }
                LLAMA_LOG_WARN("Failed to open file '%s' with unbuffered I/O: %s. Falling back to buffered I/O\n",
                               fname, GetErrorMessageWin32(error).c_str());
            }
        }
    }

    bool init_direct_io(DWORD& error, bool independent_handle = false, size_t alignment_hint = 0) {
        error = ERROR_SUCCESS;
        alignment = 1;

        fp_win32_direct = independent_handle ?
            CreateFileA(fname.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                        nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr) :
            ReOpenFile(
                fp_win32,
                GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                FILE_FLAG_NO_BUFFERING);

        if (fp_win32_direct == INVALID_HANDLE_VALUE) {
            error = GetLastError();
            return false;
        }

        const bool ok = [&]() -> bool {
#if defined(NTDDI_VERSION) && defined(NTDDI_WIN8) && (NTDDI_VERSION >= NTDDI_WIN8)
            FILE_STORAGE_INFO storage_info{};
            if (!GetFileInformationByHandleEx(
                    fp_win32_direct,
                    FileStorageInfo,
                    &storage_info,
                    static_cast<DWORD>(sizeof(storage_info)))) {
                error = GetLastError();
                return false;
            }

            alignment = std::max<size_t>({
                static_cast<size_t>(storage_info.LogicalBytesPerSector),
                static_cast<size_t>(storage_info.PhysicalBytesPerSectorForAtomicity),
                static_cast<size_t>(storage_info.PhysicalBytesPerSectorForPerformance),
                static_cast<size_t>(storage_info.FileSystemEffectivePhysicalBytesPerSectorForAtomicity)
            });
#else
            error = ERROR_NOT_SUPPORTED;
            return false;
#endif
            // Required for bit-mask rounding and aligned allocation schemes.
            if (alignment <= 1 || (alignment & (alignment - 1)) != 0) {
                error = ERROR_NOT_SUPPORTED;
                return false;
            }

            // ReOpenFile creates a distinct handle; explicitly start direct I/O at offset 0.
            LARGE_INTEGER zero{};
            if (!SetFilePointerEx(fp_win32_direct, zero, nullptr, FILE_BEGIN)) {
                error = GetLastError();
                return false;
            }

            return true;
        }();

        if (ok && alignment_hint != 0 && alignment != alignment_hint) {
            error = ERROR_INVALID_PARAMETER;
        }

        if (!ok || error != ERROR_SUCCESS) {
            CloseHandle(fp_win32_direct);
            fp_win32_direct = INVALID_HANDLE_VALUE;
            alignment = 1;
            return false;
        }

        LLAMA_LOG_INFO("%s: file '%s' opened with unbuffered I/O (alignment: %zu bytes)\n",
                       __func__, fname.c_str(), alignment);
        return true;
    }

    void init_buffered_io(const char * mode) {
        fp = ggml_fopen(fname.c_str(), mode);
        if (fp == NULL) {
            throw std::runtime_error(format("failed to open %s: %s", fname.c_str(), strerror(errno)));
        }
        fp_win32 = (HANDLE) _get_osfhandle(_fileno(fp));
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    impl(FILE * file) : fname("(file*)"), owns_fp(false) {
        fp = file;
        fp_win32 = (HANDLE) _get_osfhandle(_fileno(fp));
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    size_t tell() const {
        LARGE_INTEGER li;
        li.QuadPart = 0;
        BOOL ret = SetFilePointerEx(fp_win32, li, &li, FILE_CURRENT);
        if (!ret) {
            throw std::runtime_error(format("tell error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
        }

        return li.QuadPart;
    }

    void seek(size_t offset, int whence) const {
        static_assert(SEEK_SET == FILE_BEGIN, "SEEK_SET != FILE_BEGIN");
        static_assert(SEEK_CUR == FILE_CURRENT, "SEEK_CUR != FILE_CURRENT");
        static_assert(SEEK_END == FILE_END, "SEEK_END != FILE_END");

        LARGE_INTEGER li;
        li.QuadPart = offset;
        BOOL ret = SetFilePointerEx(fp_win32, li, NULL, whence);
        if (!ret) {
            throw std::runtime_error(format("seek error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
        }
    }

    void read_raw_unsafe(void * ptr, size_t len) {
        if (len == 0) {
            return;
        }

        const size_t read_offset = tell();
        if (read_offset > size) {
            throw std::runtime_error("unexpectedly reached end of file");
        }

        if (!has_direct_io()) {
            const size_t read_size = std::min(len, size - read_offset);
            size_t bytes_read = 0;
            while (bytes_read < read_size) {
                const DWORD to_read = (DWORD) llama_boom_read_chunk(std::min<size_t>(read_size - bytes_read, MAXDWORD));
                DWORD chunk_read = 0;
                BOOL result = llama_boom_read_file(fp_win32, reinterpret_cast<char *>(ptr) + bytes_read,
                                       to_read, &chunk_read);
                stats.account_syscall(to_read, chunk_read, false);
                if (!result) {
                    throw std::runtime_error(format("read error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
                }
                if (chunk_read < to_read) {
                    throw std::runtime_error("unexpectedly reached end of file");
                }

                bytes_read += chunk_read;
            }
            return;
        }

        DWORD error = ERROR_SUCCESS;
        if ((read_offset & (alignment - 1)) != 0 ||
            (len & (alignment - 1)) != 0 ||
            (reinterpret_cast<uintptr_t>(ptr) & (alignment - 1)) != 0) {
            error = ERROR_INVALID_PARAMETER;
        } else {
            LARGE_INTEGER li;
            li.QuadPart = read_offset;
            if (!SetFilePointerEx(fp_win32_direct, li, NULL, FILE_BEGIN)) {
                error = GetLastError();
            }
        }

        size_t bytes_read = 0;
        const size_t max_read_size = llama_boom_read_chunk((size_t) MAXDWORD & ~(alignment - 1), alignment);
        while (error == ERROR_SUCCESS && bytes_read < len) {
            const DWORD to_read = (DWORD) std::min(len - bytes_read, max_read_size);
            DWORD chunk_read = 0;
            BOOL result = llama_boom_read_file(fp_win32_direct, reinterpret_cast<char *>(ptr) + bytes_read,
                                   to_read, &chunk_read);
            stats.account_syscall(to_read, chunk_read, true);
            if (!result) {
                error = GetLastError();
                if (error == ERROR_HANDLE_EOF && bytes_read == size - read_offset) {
                    error = ERROR_SUCCESS;
                    break;
                }
                break;
            }

            bytes_read += chunk_read;
            if (chunk_read < to_read) {
                if (bytes_read == size - read_offset) {
                    break;
                }
                error = ERROR_HANDLE_EOF;
            }
        }

        if (error == ERROR_INVALID_PARAMETER || error == ERROR_INVALID_USER_BUFFER || error == ERROR_NOACCESS) {
            if (llama_boom_direct_io_fail_closed()) {
                throw std::runtime_error(format("unbuffered I/O alignment/read failure for '%s': %s",
                                                fname.c_str(), GetErrorMessageWin32(error).c_str()));
            }
            stats.fallback_events += 1;
            LLAMA_LOG_WARN("%s: file '%s' falling back to buffered I/O due to %s\n",
                           __func__, fname.c_str(), GetErrorMessageWin32(error).c_str());
            CloseHandle(fp_win32_direct);
            fp_win32_direct = INVALID_HANDLE_VALUE;
            alignment = 1;
            seek(read_offset, SEEK_SET);
            read_raw_unsafe(ptr, len);
            return;
        }
        if (error != ERROR_SUCCESS) {
            throw std::runtime_error(format("read error: %s", GetErrorMessageWin32(error).c_str()));
        }

        seek(len > size - read_offset ? size : read_offset + len, SEEK_SET);
    }

    void read_aligned_chunk(void * dest, size_t len) {
        if (len == 0) {
            return;
        }

        const size_t offset = tell();
        if (offset > size || len > size - offset) {
            throw std::runtime_error("unexpectedly reached end of file");
        }

        const size_t aligned_offset = offset & ~(alignment - 1);
        const size_t offset_from_alignment = offset - aligned_offset;
        const size_t bytes_to_read = (offset_from_alignment + len + alignment - 1) & ~(alignment - 1);
        const size_t stage_size = llama_boom_align_up(llama_boom_direct_io_stage_bytes(), alignment);
        const size_t buffer_size = std::min<size_t>(bytes_to_read, stage_size);
        stats.alignment_padding_bytes += bytes_to_read - len;

        if (!ensure_stage_buffer(buffer_size)) {
            if (llama_boom_direct_io_fail_closed()) {
                throw std::runtime_error(format("failed to allocate a %zu-byte bounded unbuffered I/O stage", buffer_size));
            }
            stats.fallback_events += 1;
            LLAMA_LOG_WARN("%s: Falling back to buffered I/O due to %s\n",
                           __func__, GetErrorMessageWin32(ERROR_NOT_ENOUGH_MEMORY).c_str());
            CloseHandle(fp_win32_direct);
            fp_win32_direct = INVALID_HANDLE_VALUE;
            alignment = 1;
            seek(offset, SEEK_SET);
            read_raw_unsafe(dest, len);
            return;
        }

        seek(aligned_offset, SEEK_SET);

        size_t skip   = offset_from_alignment;
        size_t copied = 0;
        for (size_t done = 0; done < bytes_to_read; ) {
            const size_t n = std::min(buffer_size, bytes_to_read - done);
            read_raw_unsafe(stage_buffer, n);

            const size_t chunk_skip = std::min(skip, n);
            const size_t count = std::min(n - chunk_skip, len - copied);
            memcpy(reinterpret_cast<char *>(dest) + copied, reinterpret_cast<char *>(stage_buffer) + chunk_skip, count);

            copied += count;
            skip   -= chunk_skip;
            done   += n;
        }

        seek(offset + len, SEEK_SET);
    }

    void read_raw(void * ptr, size_t len) {
        if (len == 0) {
            return;
        }

        const size_t offset = tell();
        if (offset > size || len > size - offset) {
            throw std::runtime_error("unexpectedly reached end of file");
        }

        if (has_direct_io()) {
            read_aligned_chunk(ptr, len);
        } else {
            read_raw_unsafe(ptr, len);
        }
    }

    uint32_t read_u32() {
        uint32_t val;
        read_raw(&val, sizeof(val));
        return val;
    }

    void write_raw(const void * ptr, size_t len) {
        size_t bytes_written = 0;
        while (bytes_written < len) {
            size_t chunk_size = std::min<size_t>(len - bytes_written, LLAMA_DIRECT_IO_BUFFER_SIZE);
            DWORD chunk_written = 0;
            BOOL result = WriteFile(fp_win32, reinterpret_cast<char const*>(ptr) + bytes_written, chunk_size, &chunk_written, NULL);
            stats.account_write(chunk_size, chunk_written);
            if (!result) {
                throw std::runtime_error(format("write error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
            }
            if (chunk_written < chunk_size || chunk_written == 0) {
                throw std::runtime_error("unexpectedly failed to write bytes");
            }

            bytes_written += chunk_written;
        }
    }

    void write_u32(uint32_t val) {
        write_raw(&val, sizeof(val));
    }

    bool has_direct_io() const {
        return fp_win32_direct != INVALID_HANDLE_VALUE && alignment > 1;
    }

    ~impl() {
        free_stage_buffer();
        if (fp_win32_direct != INVALID_HANDLE_VALUE) {
            CloseHandle(fp_win32_direct);
        }
        if (fp && owns_fp) {
            std::fclose(fp);
        }
    }
    std::string fname;
#else
    impl(const char * fname, size_t direct_alignment, bool direct_clone) : fname(fname) {
        GGML_UNUSED(direct_clone);
#ifdef __linux__
        if (direct_alignment <= 1 || (direct_alignment & (direct_alignment - 1)) != 0) {
            throw std::runtime_error(format("invalid cloned unbuffered I/O alignment %zu", direct_alignment));
        }
        fd = open(fname, O_RDONLY | O_DIRECT);
        if (fd == -1) {
            throw std::runtime_error(format("failed to open independent file '%s' with unbuffered I/O: %s", fname, strerror(errno)));
        }
        struct stat file_stats{};
        if (fstat(fd, &file_stats) != 0) {
            const int err = errno;
            close(fd);
            fd = -1;
            throw std::runtime_error(format("fstat error: %s", strerror(err)));
        }
        size = file_stats.st_size;
        alignment = direct_alignment;
        if (lseek(fd, 0, SEEK_SET) == -1) {
            const int err = errno;
            close(fd);
            fd = -1;
            throw std::runtime_error(format("seek error: %s", strerror(err)));
        }
#else
        throw std::runtime_error(format("independent unbuffered I/O clone of '%s' is not supported", fname));
#endif
    }

    impl(const char * fname, const char * mode, [[maybe_unused]] const bool use_direct_io = false) : fname(fname) {
#ifdef __linux__
        // Try unbuffered I/O for read only
        if (use_direct_io && std::strcmp(mode, "rb") == 0) {
            if (init_fd()) {
                LLAMA_LOG_INFO("%s: file '%s' opened with direct I/O (alignment: %zu bytes)\n",
                               __func__, fname, alignment);
                return;
            }
            if (llama_boom_direct_io_fail_closed()) {
                throw std::runtime_error(format("failed to open file '%s' with unbuffered I/O: %s", fname, strerror(errno)));
            }
            LLAMA_LOG_WARN("Failed to open file '%s' with unbuffered I/O: %s. Falling back to buffered I/O\n",
                           fname, strerror(errno));
        }
#endif
        init_fp(mode);
    }

#ifdef __linux__
    bool init_fd() {
        fd = open(fname.c_str(), O_RDONLY | O_DIRECT);

        if (fd != -1) {
            struct stat file_stats{};
            fstat(fd, &file_stats);

            size = file_stats.st_size;
            alignment = llama_boom_probe_direct_io_alignment(fd, size, file_stats.st_blksize);

            off_t ret = lseek(fd, 0, SEEK_SET);
            if (ret == -1) {
                throw std::runtime_error(format("seek error: %s", strerror(errno)));
            }
            return true;
        }
        return false;
    }
#endif

    void init_fp(const char * mode) {
        fp = ggml_fopen(fname.c_str(), mode);
        if (fp == NULL) {
            throw std::runtime_error(format("failed to open %s: %s", fname.c_str(), strerror(errno)));
        }
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    impl(FILE * file) : fname("(file*)"), owns_fp(false) {
        fp = file;
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    size_t tell() const {
        if (fd == -1) {
            off_t ret = llama_mmap_ftell(fp);
            if (ret == -1) {
                throw std::runtime_error(format("ftell error: %s", strerror(errno)));
            }

            return (size_t) ret;
        }

        off_t pos = lseek(fd, 0, SEEK_CUR);
        if (pos == -1) {
            throw std::runtime_error(format("lseek error: %s", strerror(errno)));
        }
        return (size_t) pos;
    }

    void seek(size_t offset, int whence) const {
        off_t ret = 0;
        if (fd == -1) {
            ret = llama_mmap_fseek(fp, offset, whence);
        } else {
            ret = lseek(fd, offset, whence);
        }
        if (ret == -1) {
            throw std::runtime_error(format("seek error: %s", strerror(errno)));
        }
    }

    void read_raw_unsafe(void * ptr, size_t len) {
        if (len == 0) {
            return;
        }
        errno = 0;
        if (fd == -1) {
            const size_t read_offset = tell();
            const size_t read_size = std::min(len, size - read_offset);
            size_t bytes_read = 0;
            while (bytes_read < read_size) {
                size_t to_read = read_size - bytes_read;
                if (ggml_boom_io_max_bps()) {
                    to_read = std::min(to_read, static_cast<size_t>(GGML_BOOM_IO_PACED_CHUNK_MAX));
                }
                ggml_boom_pace_read_request(to_read);
                const size_t chunk_read = std::fread(reinterpret_cast<char *>(ptr) + bytes_read, 1, to_read, fp);
                stats.account_syscall(to_read, chunk_read, false);
                if (ferror(fp)) {
                    throw std::runtime_error(format("read error: %s", strerror(errno)));
                }
                if (chunk_read != to_read) {
                    throw std::runtime_error("unexpectedly reached end of file");
                }
                bytes_read += chunk_read;
            }
        } else {
            size_t bytes_read = 0;
            if (ggml_boom_io_max_bps() && alignment > GGML_BOOM_IO_PACED_CHUNK_MAX) {
                throw std::invalid_argument("invalid paced read alignment");
            }
            const size_t paced_max = ggml_boom_io_max_bps() ?
                GGML_BOOM_IO_PACED_CHUNK_MAX / alignment * alignment :
                std::numeric_limits<size_t>::max();
            while (bytes_read < len) {
                const size_t to_read = std::min(len - bytes_read, paced_max);
                ggml_boom_pace_read_request(to_read);
                ssize_t ret = ::read(fd, reinterpret_cast<char *>(ptr) + bytes_read, to_read);
                stats.account_syscall(to_read, ret > 0 ? (uint64_t) ret : 0, true);

                if (ret == -1) {
                    if (errno == EINTR) {
                        continue;
                    }
                    if (errno == EFAULT || errno == EINVAL || errno == EIO) {
                        if (llama_boom_direct_io_fail_closed()) {
                            throw std::runtime_error(format("unbuffered I/O alignment/read failure for '%s': %s",
                                                            fname.c_str(), strerror(errno)));
                        }
                        stats.fallback_events += 1;
                        LLAMA_LOG_WARN("%s: file '%s' falling back to buffered I/O due to %s\n",
                                       __func__, fname.c_str(), strerror(errno));
                        const size_t read_offset = tell();
                        close(fd);
                        fd = -1;
                        alignment = 1;
                        init_fp("rb");
                        seek(read_offset, SEEK_SET);
                        read_raw_unsafe(static_cast<char *>(ptr) + bytes_read, to_read);
                        return;
                    }
                    throw std::runtime_error(format("read error: %s", strerror(errno)));
                }
                if (ret == 0) {
                    off_t pos = lseek(fd, 0, SEEK_CUR);
                    if (pos != -1 && (size_t) pos == size) {
                        std::memset(reinterpret_cast<char *>(ptr) + bytes_read, 0, len - bytes_read);
                        return;
                    }
                    throw std::runtime_error("unexpectedly reached end of file");
                }

                bytes_read += (size_t) ret;
            }
        }
    }

    void read_aligned_chunk(void * dest, size_t len) {
        size_t offset = tell();
        off_t aligned_offset = offset & ~(alignment - 1);
        off_t offset_from_alignment = offset - aligned_offset;
        size_t bytes_to_read = (offset_from_alignment + len + alignment - 1) & ~(alignment - 1);

        // stage through a bounded reusable buffer, so that a large tensor is not held in memory twice while it loads
        const size_t stage_size = llama_boom_align_up(llama_boom_direct_io_stage_bytes(), alignment);
        const size_t buffer_size = std::min<size_t>(bytes_to_read, stage_size);
        stats.alignment_padding_bytes += bytes_to_read - len;

        if (!ensure_stage_buffer(buffer_size)) {
            if (llama_boom_direct_io_fail_closed()) {
                throw std::runtime_error(format("failed to allocate a %zu-byte bounded unbuffered I/O stage", buffer_size));
            }
            stats.fallback_events += 1;
            LLAMA_LOG_WARN("%s: file '%s' falling back to buffered I/O due to allocation failure\n",
                           __func__, fname.c_str());
            close(fd);
            fd = -1;
            alignment = 1;
            init_fp("rb");
            seek(offset, SEEK_SET);
            read_raw_unsafe(dest, len);
            return;
        }

        seek(aligned_offset, SEEK_SET);

        size_t skip   = offset_from_alignment;
        size_t copied = 0;
        for (size_t done = 0; done < bytes_to_read; ) {
            const size_t n = std::min(buffer_size, bytes_to_read - done);
            read_raw_unsafe(stage_buffer, n);

            const size_t count = std::min(n - skip, len - copied);
            memcpy(reinterpret_cast<char *>(dest) + copied, reinterpret_cast<char *>(stage_buffer) + skip, count);

            copied += count;
            skip    = 0;
            done   += n;
        }

        seek(offset + len, SEEK_SET);
    }

    void read_raw(void * ptr, size_t len) {
        if (has_direct_io()) {
            read_aligned_chunk(ptr, len);
        } else {
            read_raw_unsafe(ptr, len);
        }
    }

    uint32_t read_u32() {
        uint32_t ret;
        read_raw(&ret, sizeof(ret));
        return ret;
    }

    void write_raw(const void * ptr, size_t len) {
        if (len == 0) {
            return;
        }
        errno = 0;
        size_t ret = std::fwrite(ptr, len, 1, fp);
        stats.account_write(len, ret == 1 ? len : 0);
        if (ret != 1) {
            throw std::runtime_error(format("write error: %s", strerror(errno)));
        }
    }

    void write_u32(uint32_t val) {
        write_raw(&val, sizeof(val));
    }

    bool has_direct_io() const {
        return fd != -1 && alignment > 1;
    }

    ~impl() {
        free_stage_buffer();
        if (fd != -1) {
            close(fd);
        } else if (fp && owns_fp) {
            std::fclose(fp);
        }
    }
    int fd = -1;
    std::string fname;
#endif

    size_t read_alignment() const {
        return alignment;
    }

    bool ensure_stage_buffer(size_t size) {
        if (stage_buffer != nullptr && stage_capacity >= size) {
            return true;
        }

        llama_boom_aligned_free(stage_buffer);
        stage_buffer = nullptr;
        stage_capacity = 0;

        const size_t alloc_size = llama_boom_align_up(size, alignment);
        void * ptr = llama_boom_aligned_alloc(alignment, alloc_size);
        if (ptr == nullptr) {
            return false;
        }

        stage_buffer = ptr;
        stage_capacity = alloc_size;
        stats.stage_allocations += 1;
        if (alloc_size > stats.stage_allocated_peak_bytes) {
            stats.stage_allocated_peak_bytes = alloc_size;
        }
        return true;
    }

    void free_stage_buffer() {
        llama_boom_aligned_free(stage_buffer);
        stage_buffer = nullptr;
        stage_capacity = 0;
    }

    size_t alignment = 1;

    FILE * fp{};
    size_t size{};
    bool owns_fp = true;

    llama_file_io_counters stats;
    void * stage_buffer = nullptr;
    size_t stage_capacity = 0;
};

llama_file::llama_file(const char * fname, const char * mode, const bool use_direct_io) :
    pimpl(std::make_unique<impl>(fname, mode, use_direct_io)) {
    llama_file_io_registry::instance().add_file(&pimpl->stats, pimpl->fname.c_str());
}

llama_file::llama_file(const char * fname, size_t direct_alignment, bool direct_clone) :
    pimpl(std::make_unique<impl>(fname, direct_alignment, direct_clone)) {
    llama_file_io_registry::instance().add_file(&pimpl->stats, pimpl->fname.c_str());
}

std::unique_ptr<llama_file> llama_file::open_direct_clone(const char * fname, size_t alignment) {
    return std::unique_ptr<llama_file>(new llama_file(fname, alignment, true));
}

llama_file::llama_file(FILE * file) : pimpl(std::make_unique<impl>(file)) {
    llama_file_io_registry::instance().add_file(&pimpl->stats, pimpl->fname.c_str());
}

llama_file::~llama_file() {
    llama_file_io_registry::instance().remove_file(&pimpl->stats);
}

size_t llama_file::tell() const { return pimpl->tell(); }
size_t llama_file::size() const { return pimpl->size; }

size_t llama_file::read_alignment() const { return pimpl->read_alignment(); }
bool llama_file::has_direct_io() const { return pimpl->has_direct_io(); }

int llama_file::file_id() const {
#ifdef _WIN32
    return _fileno(pimpl->fp);
#else
    if (pimpl->fd != -1) {
        return pimpl->fd;
    }
#if defined(fileno)
    return fileno(pimpl->fp);
#else
    return ::fileno(pimpl->fp);
#endif
#endif
}

void llama_file::seek(size_t offset, int whence) const { pimpl->seek(offset, whence); }
void llama_file::read_raw(void * ptr, size_t len) {
    pimpl->stats.account_logical(len);
    pimpl->read_raw(ptr, len);
    llama_boom_io_note_activity();
}
void llama_file::read_raw_unsafe(void * ptr, size_t len) {
    pimpl->stats.account_logical(len);
    pimpl->read_raw_unsafe(ptr, len);
    llama_boom_io_note_activity();
}

const char * llama_file::name() const { return pimpl->fname.c_str(); }
llama_file_io_stats llama_file::io_stats() const { return pimpl->stats.snapshot(); }
void llama_file::account_alignment_padding(uint64_t bytes) { pimpl->stats.alignment_padding_bytes += bytes; }

uint32_t llama_file::read_u32() { return pimpl->read_u32(); }

void llama_file::write_raw(const void * ptr, size_t len) const {
    pimpl->write_raw(ptr, len);
    llama_boom_io_note_activity();
}
void llama_file::write_u32(uint32_t val) const { pimpl->write_u32(val); }

// llama_mmap

#if defined(_POSIX_MAPPED_FILES) || defined(_WIN32)
// merge `ranges` and return their complement within [0, limit)
static llama_mmap::ranges ranges_complement(llama_mmap::ranges ranges, size_t limit) {
    llama_mmap::ranges res;
    std::sort(ranges.begin(), ranges.end());

    size_t pos = 0;
    for (const auto & range : ranges) {
        const size_t beg = std::min(range.first,  limit);
        const size_t end = std::min(range.second, limit);
        if (beg > pos) {
            res.emplace_back(pos, beg);
        }
        pos = std::max(pos, end);
    }
    if (pos < limit) {
        res.emplace_back(pos, limit);
    }

    return res;
}
#endif

struct llama_mmap::impl {
#ifdef _POSIX_MAPPED_FILES
    std::vector<std::pair<size_t, size_t>> mapped_fragments;

    impl(struct llama_file * file, size_t prefetch, bool numa, const llama_mmap::ranges & lazy_ranges) {
        size = file->size();
        int fd = file->file_id();
        int flags = MAP_SHARED;
        if (numa) { prefetch = 0; }
#ifdef __linux__
        if (posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL)) {
            LLAMA_LOG_WARN("warning: posix_fadvise(.., POSIX_FADV_SEQUENTIAL) failed: %s\n",
                    strerror(errno));
        }
        // MAP_POPULATE would fault in the lazy ranges too
        if (prefetch && lazy_ranges.empty()) { flags |= MAP_POPULATE; }
#endif
        addr = mmap(NULL, file->size(), PROT_READ, flags, fd, 0);
        if (addr == MAP_FAILED) {
            throw std::runtime_error(format("mmap failed: %s", strerror(errno)));
        }

        // page-aligned madvise over [beg, end), clamped to the file
        auto advise = [&](size_t beg, size_t end, int advice, const char * name) {
            const size_t page_size = sysconf(_SC_PAGESIZE);
            beg = beg & ~(page_size - 1);
            end = std::min((end + page_size - 1) & ~(page_size - 1), file->size());
            if (beg >= end) {
                return;
            }
            if (posix_madvise((char *) addr + beg, end - beg, advice)) {
                LLAMA_LOG_WARN("warning: posix_madvise(.., %s) failed: %s\n", name, strerror(errno));
            }
        };

        if (prefetch > 0) {
            for (const auto & range : ranges_complement(lazy_ranges, std::min(file->size(), prefetch))) {
                advise(range.first, range.second, POSIX_MADV_WILLNEED, "POSIX_MADV_WILLNEED");
            }
        }
        for (const auto & range : lazy_ranges) {
            advise(range.first, range.second, POSIX_MADV_RANDOM, "POSIX_MADV_RANDOM");
        }
        if (numa) {
            if (posix_madvise(addr, file->size(), POSIX_MADV_RANDOM)) {
                LLAMA_LOG_WARN("warning: posix_madvise(.., POSIX_MADV_RANDOM) failed: %s\n",
                        strerror(errno));
            }
        }

        mapped_fragments.emplace_back(0, file->size());
    }

    static void align_range(size_t * first, size_t * last, size_t page_size) {
        size_t offset_in_page = *first & (page_size - 1);
        size_t offset_to_page = offset_in_page == 0 ? 0 : page_size - offset_in_page;
        *first += offset_to_page;

        *last = *last & ~(page_size - 1);

        if (*last <= *first) {
            *last = *first;
        }
    }

    void unmap_fragment(size_t first, size_t last) {
        int page_size = sysconf(_SC_PAGESIZE);
        align_range(&first, &last, page_size);
        size_t len = last - first;

        if (len == 0) {
            return;
        }

        GGML_ASSERT(first % page_size == 0);
        GGML_ASSERT(last % page_size == 0);
        GGML_ASSERT(last > first);

        void * next_page_start = (uint8_t *) addr + first;

        if (munmap(next_page_start, len)) {
            LLAMA_LOG_WARN("warning: munmap failed: %s\n", strerror(errno));
        }

        std::vector<std::pair<size_t, size_t>> new_mapped_fragments;
        for (const auto & frag : mapped_fragments) {
            if (frag.first < first && frag.second > last) {
                new_mapped_fragments.emplace_back(frag.first, first);
                new_mapped_fragments.emplace_back(last, frag.second);
            } else if (frag.first < first && frag.second > first) {
                new_mapped_fragments.emplace_back(frag.first, first);
            } else if (frag.first < last && frag.second > last) {
                new_mapped_fragments.emplace_back(last, frag.second);
            } else if (frag.first >= first && frag.second <= last) {
            } else {
                new_mapped_fragments.push_back(frag);
            }
        }
        mapped_fragments = std::move(new_mapped_fragments);
    }

    ~impl() {
        for (const auto & frag : mapped_fragments) {
            if (munmap((char *) addr + frag.first, frag.second - frag.first)) {
                LLAMA_LOG_WARN("warning: munmap failed: %s\n", strerror(errno));
            }
        }
    }
#elif defined(_WIN32)
    HANDLE hMapping = nullptr;

    impl(struct llama_file * file, size_t prefetch, bool numa, const llama_mmap::ranges & lazy_ranges) {
        GGML_UNUSED(numa);

        size = file->size();

        HANDLE hFile = (HANDLE) _get_osfhandle(file->file_id());

        hMapping = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);

        if (hMapping == NULL) {
            DWORD error = GetLastError();
            throw std::runtime_error(format("CreateFileMappingA failed: %s", llama_format_win_err(error).c_str()));
        }

        addr = MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, 0);
        DWORD error = GetLastError();

        if (addr == NULL) {
            CloseHandle(hMapping);
            throw std::runtime_error(format("MapViewOfFile failed: %s", llama_format_win_err(error).c_str()));
        }

        if (prefetch > 0) {
#if _WIN32_WINNT >= 0x602
            BOOL (WINAPI *pPrefetchVirtualMemory) (HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
            HMODULE hKernel32 = GetModuleHandleW(L"kernel32.dll");

            pPrefetchVirtualMemory = (decltype(pPrefetchVirtualMemory))(void *) GetProcAddress(hKernel32, "PrefetchVirtualMemory");

            if (pPrefetchVirtualMemory) {
                std::vector<WIN32_MEMORY_RANGE_ENTRY> entries;
                for (const auto & range : ranges_complement(lazy_ranges, std::min(size, prefetch))) {
                    WIN32_MEMORY_RANGE_ENTRY entry;
                    entry.VirtualAddress = (char *) addr + range.first;
                    entry.NumberOfBytes  = (SIZE_T) (range.second - range.first);
                    entries.push_back(entry);
                }
                if (!entries.empty() &&
                        !pPrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) entries.size(), entries.data(), 0)) {
                    LLAMA_LOG_WARN("warning: PrefetchVirtualMemory failed: %s\n",
                            llama_format_win_err(GetLastError()).c_str());
                }
            }
#else
            LLAMA_LOG_DEBUG("skipping PrefetchVirtualMemory because _WIN32_WINNT < 0x602\n");
#endif
        }
    }

    void unmap_fragment(size_t first, size_t last) {
        GGML_UNUSED(first);
        GGML_UNUSED(last);
    }

    ~impl() {
        if (hMapping) {
            if (addr) {
                if (!UnmapViewOfFile(addr)) {
                    LLAMA_LOG_WARN("warning: UnmapViewOfFile failed: %s\n",
                            llama_format_win_err(GetLastError()).c_str());
                }
            }
            if (!CloseHandle(hMapping)) {
                LLAMA_LOG_WARN("warning: CloseHandle failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
            }
        }
    }
#else
    impl(struct llama_file * file, size_t prefetch, bool numa, const llama_mmap::ranges & lazy_ranges) {
        GGML_UNUSED(file);
        GGML_UNUSED(prefetch);
        GGML_UNUSED(numa);
        GGML_UNUSED(lazy_ranges);

        throw std::runtime_error("mmap not supported");
    }

    void unmap_fragment(size_t first, size_t last) {
        GGML_UNUSED(first);
        GGML_UNUSED(last);

        throw std::runtime_error("mmap not supported");
    }
#endif

    void * addr;
    size_t size;
};

llama_mmap::llama_mmap(struct llama_file * file, size_t prefetch, bool numa,
        const ranges & lazy_ranges) : pimpl(std::make_unique<impl>(file, prefetch, numa, lazy_ranges)) {}
llama_mmap::~llama_mmap() = default;

size_t llama_mmap::size() const { return pimpl->size; }
void * llama_mmap::addr() const { return pimpl->addr; }

void llama_mmap::unmap_fragment(size_t first, size_t last) { pimpl->unmap_fragment(first, last); }

#if defined(_POSIX_MEMLOCK_RANGE) || defined(_WIN32)
const bool llama_mmap::SUPPORTED  = true;
#else
const bool llama_mmap::SUPPORTED  = false;
#endif

// llama_mlock

struct llama_mlock::impl {
#ifdef _POSIX_MEMLOCK_RANGE
    static size_t lock_granularity() {
        return (size_t) sysconf(_SC_PAGESIZE);
    }

    bool raw_lock(const void * addr, size_t size) const {
        if (!mlock(addr, size)) {
            return true;
        }

#ifdef __APPLE__
#define MLOCK_SUGGESTION \
        "Try increasing the sysctl values 'vm.user_wire_limit' and 'vm.global_user_wire_limit' and/or " \
        "decreasing 'vm.global_no_user_wire_amount'.  Also try increasing RLIMIT_MEMLOCK (ulimit -l).\n"
#else
#define MLOCK_SUGGESTION \
        "Try increasing RLIMIT_MEMLOCK ('ulimit -l' as root).\n"
#endif

        char* errmsg = std::strerror(errno);
        bool suggest = (errno == ENOMEM);
#if defined(TARGET_OS_VISION) || defined(TARGET_OS_TV) || defined(_AIX) || defined(__HAIKU__)
        // visionOS/tvOS/Haiku don't support RLIMIT_MEMLOCK
        // Skip resource limit checks on these platforms
        suggest = false;
#else
        struct rlimit lock_limit;
        if (suggest && getrlimit(RLIMIT_MEMLOCK, &lock_limit)) {
            suggest = false;
        }
        if (suggest && ((uint64_t)lock_limit.rlim_max > (uint64_t)lock_limit.rlim_cur + size)) {
            suggest = false;
        }
#endif

        LLAMA_LOG_WARN("warning: failed to mlock %zu-byte buffer (after previously locking %zu bytes): %s\n%s",
                size, this->size, errmsg, suggest ? MLOCK_SUGGESTION : "");
        return false;
    }

    static void raw_unlock(void * addr, size_t size) {
        if (munlock(addr, size)) {
            LLAMA_LOG_WARN("warning: failed to munlock buffer: %s\n", std::strerror(errno));
        }
    }
#elif defined(_WIN32)
    static size_t lock_granularity() {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return (size_t) si.dwPageSize;
    }

    bool raw_lock(void * ptr, size_t len) const {
        for (int tries = 1; ; tries++) {
            if (VirtualLock(ptr, len)) {
                return true;
            }
            if (tries == 2) {
                LLAMA_LOG_WARN("warning: failed to VirtualLock %zu-byte buffer (after previously locking %zu bytes): %s\n",
                    len, size, llama_format_win_err(GetLastError()).c_str());
                return false;
            }

            SIZE_T min_ws_size, max_ws_size;
            if (!GetProcessWorkingSetSize(GetCurrentProcess(), &min_ws_size, &max_ws_size)) {
                LLAMA_LOG_WARN("warning: GetProcessWorkingSetSize failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
                return false;
            }
            size_t increment = len + 1048576;
            min_ws_size += increment;
            max_ws_size += increment;
            if (!SetProcessWorkingSetSize(GetCurrentProcess(), min_ws_size, max_ws_size)) {
                LLAMA_LOG_WARN("warning: SetProcessWorkingSetSize failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
                return false;
            }
        }
    }

    static void raw_unlock(void * ptr, size_t len) {
        if (!VirtualUnlock(ptr, len)) {
            LLAMA_LOG_WARN("warning: failed to VirtualUnlock buffer: %s\n",
                    llama_format_win_err(GetLastError()).c_str());
        }
    }
#else
    static size_t lock_granularity() {
        return (size_t) 65536;
    }

    bool raw_lock(const void * addr, size_t len) const {
        LLAMA_LOG_WARN("warning: mlock not supported on this system\n");
        return false;
    }

    static void raw_unlock(const void * addr, size_t len) {}
#endif

    impl() : addr(NULL), size(0), failed_already(false) {}

    void init(void * ptr) {
        GGML_ASSERT(addr == NULL && size == 0);
        addr = ptr;
    }

    void grow_to(size_t target_size) {
        GGML_ASSERT(addr);
        if (failed_already) {
            return;
        }
        size_t granularity = lock_granularity();
        target_size = (target_size + granularity - 1) & ~(granularity - 1);
        if (target_size > size) {
            if (raw_lock((uint8_t *) addr + size, target_size - size)) {
                size = target_size;
            } else {
                failed_already = true;
            }
        }
    }

    void * addr;
    size_t size;

    bool failed_already;
};

llama_mlock::llama_mlock() : pimpl(std::make_unique<impl>()) {}
llama_mlock::~llama_mlock() = default;

void llama_mlock::init(void * ptr) { pimpl->init(ptr); }
void llama_mlock::grow_to(size_t target_size) { pimpl->grow_to(target_size); }

#if defined(_POSIX_MEMLOCK_RANGE) || defined(_WIN32)
const bool llama_mlock::SUPPORTED = true;
#else
const bool llama_mlock::SUPPORTED = false;
#endif

void llama_prefetch(llama_memory_ranges mr) {
#if defined(__linux__) || defined(__APPLE__) || (defined(_WIN32) && _WIN32_WINNT >= 0x602)
    if (mr.empty()) {
        return;
    }

#if defined(_WIN32)
    using prefetch_virtual_memory_t = BOOL (WINAPI *)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    static const auto pPrefetchVirtualMemory = (prefetch_virtual_memory_t) (void *) GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory");
    if (!pPrefetchVirtualMemory) {
        return;
    }

    static const long page_size = [] {
        SYSTEM_INFO info;
        GetSystemInfo(&info);
        return (long) info.dwPageSize;
    }();
#else
    static const long page_size = sysconf(_SC_PAGESIZE);
#endif
    if (page_size <= 0) {
        return;
    }

    const size_t page = (size_t) page_size;
    std::sort(mr.begin(), mr.end(), [](const llama_memory_range & a, const llama_memory_range & b) {
        return (uintptr_t) a.addr < (uintptr_t) b.addr;
    });

    uintptr_t begin = 0, end = 0;
    size_t n_ranges = 0;
    for (const auto & range : mr) {
        if (!range.addr || range.size == 0) {
            continue;
        }
        const uintptr_t pointer = (uintptr_t) range.addr;
        const uintptr_t first = pointer / page * page;
        const uintptr_t last = (pointer + range.size + page - 1) / page * page;
        if (end && first > end) {
            mr[n_ranges++] = { (const void *) begin, end - begin };
            end = 0;
        }
        if (!end) {
            begin = first;
        }
        end = std::max(end, last);
    }
    if (end) {
        mr[n_ranges++] = { (const void *) begin, end - begin };
    }
    mr.resize(n_ranges);
#if defined(_WIN32)
    // prefetch the merged ranges in one call, so the reads can be issued concurrently
    std::vector<WIN32_MEMORY_RANGE_ENTRY> entries;
    entries.reserve(mr.size());
    for (const auto & range : mr) {
        entries.push_back({ const_cast<PVOID>(range.addr), (SIZE_T) range.size });
    }
    if (!entries.empty() && !pPrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) entries.size(), entries.data(), 0)) {
        LLAMA_LOG_WARN("llama_prefetch: PrefetchVirtualMemory failed: %s\n",
                llama_format_win_err(GetLastError()).c_str());
    }
#else
    for (const auto & range : mr) {
        // TODO: in a follow-up, use posix_madvise(.., POSIX_MADV_WILLNEED) to match the rest of this file
        if (madvise(const_cast<void *>(range.addr), range.size, MADV_WILLNEED) != 0) {
            LLAMA_LOG_WARN("llama_prefetch: madvise(MADV_WILLNEED) failed: %s\n", strerror(errno));
            return;
        }
    }
#endif
#else
    GGML_UNUSED(mr);
#endif
}
