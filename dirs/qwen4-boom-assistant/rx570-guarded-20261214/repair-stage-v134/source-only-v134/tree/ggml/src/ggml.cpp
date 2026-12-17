#include "ggml-impl.h"

#include <cstdlib>
#include <exception>

static std::terminate_handler previous_terminate_handler;

GGML_NORETURN static void ggml_uncaught_exception() {
    ggml_print_backtrace();
    if (previous_terminate_handler) {
        previous_terminate_handler();
    }
    abort(); // unreachable unless previous_terminate_handler was nullptr
}

static bool ggml_uncaught_exception_init = []{
    const char * GGML_NO_BACKTRACE = getenv("GGML_NO_BACKTRACE");
    if (GGML_NO_BACKTRACE) {
        return false;
    }
    const auto prev{std::get_terminate()};
    GGML_ASSERT(prev != ggml_uncaught_exception);
    previous_terminate_handler = prev;
    std::set_terminate(ggml_uncaught_exception);
    return true;
}();

#include "ggml-boom-io.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

std::atomic<uint64_t> gguf_read_request_bytes{0};
std::atomic<uint64_t> gguf_read_returned_bytes{0};
std::atomic<uint64_t> gguf_read_syscalls{0};
std::atomic<uint64_t> paced_read_bytes{0};
std::atomic<uint64_t> paced_read_requests{0};
std::atomic<uint64_t> paced_wait_nanoseconds{0};

class ggml_boom_read_pacer {
    using clock = std::chrono::steady_clock;
    using ns = std::chrono::nanoseconds;

    const uint64_t rate;
    std::mutex mutex;
    clock::time_point next = clock::time_point::min();

    static void wait_until(clock::time_point target) {
#ifdef _WIN32
        struct timer {
            HANDLE h = CreateWaitableTimerExW(nullptr, nullptr, 0x2, TIMER_MODIFY_STATE | SYNCHRONIZE);
            ~timer() { if (h) CloseHandle(h); }
        };
        thread_local timer wait_timer;
        if (wait_timer.h) {
            const auto remaining = std::chrono::duration_cast<ns>(target - clock::now()).count();
            if (remaining <= 0) return;
            LARGE_INTEGER due;
            due.QuadPart = -std::max<int64_t>(1, (remaining + 99)/100);
            if (SetWaitableTimer(wait_timer.h, &due, 0, nullptr, nullptr, FALSE) &&
                WaitForSingleObject(wait_timer.h, INFINITE) == WAIT_OBJECT_0) return;
        }
#endif
        std::this_thread::sleep_until(target);
    }

public:
    explicit ggml_boom_read_pacer(uint64_t rate_) : rate(rate_) {
        if (rate > 1400000000ULL || (rate && rate < 1000000ULL)) {
            throw std::invalid_argument("invalid model read rate");
        }
    }

    void before_read(uint64_t bytes) {
        if (!rate || !bytes) return;
        if (bytes > GGML_BOOM_IO_PACED_CHUNK_MAX) {
            throw std::invalid_argument("oversized paced read");
        }
        std::unique_lock<std::mutex> guard(mutex);
        auto now = clock::now();
        const auto wait_start = now;
        while (now < next) {
            wait_until(next);
            now = clock::now();
        }
        paced_wait_nanoseconds += std::chrono::duration_cast<ns>(now - wait_start).count();
        const auto delay = (bytes*1000000000ULL + rate - 1)/rate;
        next = now + ns(delay);
        paced_read_bytes += bytes;
        paced_read_requests += 1;
    }
};

} // namespace

uint64_t ggml_boom_io_max_bps(void) {
    static const uint64_t rate = []() -> uint64_t {
        const char * value = std::getenv("LLAMA_BOOM_IO_MAX_BPS");
        if (!value || !*value) {
            value = std::getenv("LLAMA_BOOM_READ_BPS");
        }
        if (!value || !*value) return 0;
        for (const char * p = value; *p; ++p) {
            if (*p < '0' || *p > '9') {
                throw std::invalid_argument("invalid llama file read rate");
            }
        }
        char * end = nullptr;
        errno = 0;
        const auto parsed = std::strtoull(value, &end, 10);
        if (errno || !end || *end || parsed > 1400000000ULL || (parsed && parsed < 1000000ULL)) {
            throw std::invalid_argument("llama file read rate out of range");
        }
        return parsed;
    }();
    return rate;
}

void ggml_boom_pace_read_request(uint64_t bytes) {
    const uint64_t rate = ggml_boom_io_max_bps();
    if (!rate || !bytes) return;
    static ggml_boom_read_pacer pacer(rate);
    pacer.before_read(bytes);
}

void ggml_boom_account_gguf_read(uint64_t requested, uint64_t returned) {
    gguf_read_request_bytes += requested;
    gguf_read_returned_bytes += returned;
    gguf_read_syscalls += 1;
}

void ggml_boom_io_stats_snapshot(struct ggml_boom_io_stats * stats) {
    if (!stats) return;
    stats->gguf_read_request_bytes = gguf_read_request_bytes.load();
    stats->gguf_read_returned_bytes = gguf_read_returned_bytes.load();
    stats->gguf_read_syscalls = gguf_read_syscalls.load();
    stats->paced_read_bytes = paced_read_bytes.load();
    stats->paced_read_requests = paced_read_requests.load();
    stats->paced_wait_nanoseconds = paced_wait_nanoseconds.load();
}
