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
