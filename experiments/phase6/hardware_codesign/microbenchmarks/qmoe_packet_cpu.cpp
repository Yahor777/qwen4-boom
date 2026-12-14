// Packed-ternary expert packet decode microbenchmark.
// This is a lower-bound proxy for sub-2-bit entropy-coded expert execution, not the official QMoE codec.
// It measures sequential unpack+matvec and random packet access without downloading a model.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static inline float ternary_value(uint8_t code) {
    return code == 0 ? -1.0f : code == 1 ? 0.0f : 1.0f;
}

int main(int argc, char ** argv) {
    const size_t n_experts = argc > 1 ? (size_t) std::stoull(argv[1]) : 256;
    const size_t params = argc > 2 ? (size_t) std::stoull(argv[2]) : 3145728; // one Qwen4 expert, all three matrices
    const unsigned threads = argc > 3 ? (unsigned) std::stoul(argv[3]) : 6;
    const size_t packed_bytes_per_expert = params / 4;
    const size_t total = n_experts * packed_bytes_per_expert;

    std::vector<uint8_t> packed(total);
    std::mt19937_64 rng(123);
    for (size_t i = 0; i < total; i += 8) {
        const uint64_t x = rng();
        for (size_t j = 0; j < 8 && i + j < total; ++j) packed[i + j] = (uint8_t) (x >> (8 * j));
    }
    std::vector<float> x(params);
    for (size_t i = 0; i < params; ++i) x[i] = (float) ((int) (i % 251) - 125) / 251.0f;

    std::vector<float> thread_sink(std::min<size_t>(threads, 8), 0.0f);
    auto decode_one = [&](size_t expert) {
        const uint8_t * p = packed.data() + expert * packed_bytes_per_expert;
        float acc = 0.0f;
        size_t j = 0;
        for (size_t byte_i = 0; byte_i < packed_bytes_per_expert; ++byte_i) {
            const uint8_t v = p[byte_i];
            acc += ternary_value((v >> 0) & 3) * x[j++];
            acc += ternary_value((v >> 2) & 3) * x[j++];
            acc += ternary_value((v >> 4) & 3) * x[j++];
            acc += ternary_value((v >> 6) & 3) * x[j++];
        }
        return acc;
    };

    // Sequential top-8 style workload repeated enough times to amortize timer overhead.
    const int reps = 8;
    const double t0 = now_s();
    for (int r = 0; r < reps; ++r) {
        std::vector<std::thread> ts;
        const size_t groups = std::min<size_t>(threads, 8);
        for (size_t g = 0; g < groups; ++g) {
            ts.emplace_back([&, g]() {
                for (size_t e = g; e < 8; e += groups) thread_sink[g] += decode_one(e);
            });
        }
        for (auto & th : ts) th.join();
    }
    const double sec = now_s() - t0;
    const double packet_bytes = 8.0 * reps * packed_bytes_per_expert;
    const double macs = 8.0 * reps * params;

    // Random packet touches: one cache-line-sized read per expert-sized packet in shuffled order.
    std::vector<size_t> order(n_experts);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    volatile uint64_t rsink = 0;
    const double r0 = now_s();
    for (size_t e : order) {
        const volatile uint64_t * p = reinterpret_cast<const volatile uint64_t *>(packed.data() + e * packed_bytes_per_expert);
        rsink += *p;
    }
    const double rsec = now_s() - r0;

    std::cout << "RESULT proxy=fixed2bit_ternary_not_qmoe_entropy"
              << " experts=" << n_experts
              << " params_per_expert=" << params
              << " threads=" << threads
              << " packet_GBps=" << packet_bytes / sec / 1e9
              << " decode GMACs=" << macs / sec / 1e9
              << " random_packet_touches_per_s=" << n_experts / rsec
              << " random_effective_packet_GBps=" << n_experts * packed_bytes_per_expert / rsec / 1e9
              << " sink=" << std::accumulate(thread_sink.begin(), thread_sink.end(), 0.0f) + (float) rsink << "\n";
    return 0;
}
