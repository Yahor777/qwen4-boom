// CPU memory/FMA microbenchmark. No model download required.
// Measures streaming reads, AVX2 FMA throughput, and random 4 KiB touches.

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char ** argv) {
    size_t mib = argc > 1 ? (size_t) std::stoull(argv[1]) : 512;
    unsigned threads = argc > 2 ? (unsigned) std::stoul(argv[2]) : std::thread::hardware_concurrency();
    if (threads == 0) threads = 1;
    size_t bytes = mib * 1024ull * 1024ull;
    bytes -= bytes % 4096;
    const size_t nfloat = bytes / sizeof(float);

#ifdef _WIN32
    float * data = static_cast<float *>(_aligned_malloc(bytes, 4096));
#else
    float * data = static_cast<float *>(aligned_alloc(4096, bytes));
#endif
    if (!data) {
        std::cerr << "allocation failed\n";
        return 1;
    }
    for (size_t i = 0; i < nfloat; ++i) data[i] = (float) ((i % 1024) - 512) * 0.001f;

    std::vector<float> read_sink(threads, 0.0f);
    std::vector<float> fma_sink(threads, 0.0f);
    auto worker_read = [&](unsigned tid, size_t begin, size_t end) {
        __m256 acc = _mm256_setzero_ps();
        for (size_t i = begin; i + 8 <= end; i += 8) {
            acc = _mm256_add_ps(acc, _mm256_load_ps(data + i));
        }
        float tmp[8];
        _mm256_store_ps(tmp, acc);
        read_sink[tid] += tmp[tid % 8];
    };

    auto parallel = [&](auto fn) {
        std::vector<std::thread> ts;
        const size_t chunk = ((nfloat / threads) + 2047) / 2048 * 2048;
        for (unsigned t = 0; t < threads; ++t) {
            const size_t b = std::min(nfloat, t * chunk);
            const size_t e = std::min(nfloat, b + chunk);
            if (b < e) ts.emplace_back(fn, t, b, e);
        }
        for (auto & th : ts) th.join();
    };

    parallel(worker_read); // warm
    double best = 1e100;
    for (int rep = 0; rep < 7; ++rep) {
        const double t0 = now_s();
        parallel(worker_read);
        best = std::min(best, now_s() - t0);
    }
    const double read_gbps = bytes / best / 1e9;

    // FMA peak-ish: repeated independent vector accumulators over a small cache resident tile.
    const size_t tile = 4096;
    auto worker_fma = [&](unsigned tid, size_t, size_t) {
        __m256 a0 = _mm256_set1_ps(0.000001f), a1 = _mm256_set1_ps(0.000002f);
        __m256 a2 = _mm256_set1_ps(0.000003f), a3 = _mm256_set1_ps(0.000004f);
        __m256 b = _mm256_set1_ps(1.0000001f), c = _mm256_set1_ps(0.00001f);
        const size_t reps = 200000;
        for (size_t r = 0; r < reps; ++r) {
            for (size_t i = 0; i < tile; i += 32) {
                __m256 x0 = _mm256_load_ps(data + i + 0);
                __m256 x1 = _mm256_load_ps(data + i + 8);
                __m256 x2 = _mm256_load_ps(data + i + 16);
                __m256 x3 = _mm256_load_ps(data + i + 24);
                a0 = _mm256_fmadd_ps(x0, b, a0);
                a1 = _mm256_fmadd_ps(x1, b, a1);
                a2 = _mm256_fmadd_ps(x2, b, a2);
                a3 = _mm256_fmadd_ps(x3, b, a3);
            }
        }
        float tmp[8];
        _mm256_store_ps(tmp, _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        fma_sink[tid] += tmp[0];
    };
    const double f0 = now_s();
    {
        std::vector<std::thread> ts;
        for (unsigned t = 0; t < threads; ++t) ts.emplace_back(worker_fma, t, 0, 0);
        for (auto & th : ts) th.join();
    }
    const double fsec = now_s() - f0;
    const double fma_gflops = (double) threads * 200000.0 * (tile / 32.0) * 4.0 * 8.0 * 2.0 / fsec / 1e9;

    // Random 4 KiB touches. This is not a PLE emulation; it exposes page/cache latency effects.
    const size_t pages = bytes / 4096;
    const size_t probes = std::min<size_t>(pages, 200000);
    std::vector<size_t> order(pages);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 rng(12345);
    std::shuffle(order.begin(), order.end(), rng);
    volatile uint64_t rsink = 0;
    const double r0 = now_s();
    for (size_t i = 0; i < probes; ++i) {
        const uint8_t * p = reinterpret_cast<const uint8_t *>(data) + order[i] * 4096;
        rsink += *reinterpret_cast<const volatile uint64_t *>(p);
    }
    const double rsec = now_s() - r0;

    std::cout << "RESULT threads=" << threads
              << " bytes=" << bytes
              << " read_GBps=" << read_gbps
              << " fma_GFLOPs=" << fma_gflops
              << " random_4k_touches_per_s=" << probes / rsec
              << " random_effective_GBps=" << (double) probes * 4096 / rsec / 1e9
              << " sink=" << std::accumulate(read_sink.begin(), read_sink.end(), 0.0f) + std::accumulate(fma_sink.begin(), fma_sink.end(), 0.0f) + (float) rsink << "\n";

#ifdef _WIN32
    _aligned_free(data);
#else
    free(data);
#endif
    return 0;
}
