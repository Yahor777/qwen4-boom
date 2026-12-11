#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <tuple>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int WIDTH = 128;
constexpr int V = 2;
constexpr int STEPS = WIDTH / V;
constexpr int L = 16;
constexpr int NSTATES = 1 << L;
constexpr float INF = 1e30f;

std::vector<float> read_f32(const std::string &path, size_t expected) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open input: " + path);
    in.seekg(0, std::ios::end);
    const size_t bytes = static_cast<size_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    if (bytes != expected * sizeof(float)) {
        throw std::runtime_error("unexpected float32 file size for " + path);
    }
    std::vector<float> out(expected);
    in.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(bytes));
    if (!in) throw std::runtime_error("short read: " + path);
    return out;
}

void write_bytes(const std::string &path, const std::vector<uint8_t> &data) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open output: " + path);
    out.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
    if (!out) throw std::runtime_error("write failed: " + path);
}

inline void step_error(const float *lut, float x0, float x1, float *err) {
    #pragma omp simd
    for (int s = 0; s < NSTATES; ++s) {
        const float a = lut[2 * s] - x0;
        const float b = lut[2 * s + 1] - x1;
        err[s] = a * a + b * b;
    }
}

void viterbi_bitshift(
    const float *seq,
    const float *lut,
    int step_bits,
    int overlap,
    std::vector<uint16_t> &states,
    std::vector<float> &cost,
    std::vector<float> &nextcost,
    std::vector<float> &err,
    std::vector<float> &bestbasecost,
    std::vector<uint8_t> &parent_high) {
    const int outdegree = 1 << step_bits;
    const int basecount = 1 << (L - step_bits);

    step_error(lut, seq[0], seq[1], err.data());
    if (overlap < 0) {
        std::copy(err.begin(), err.end(), cost.begin());
    } else {
        std::fill(cost.begin(), cost.end(), INF);
        for (int low = 0; low < outdegree; ++low) {
            const int state = (overlap << step_bits) + low;
            cost[state] = err[state];
        }
    }

    for (int t = 1; t < STEPS; ++t) {
        const float x0 = seq[t * V];
        const float x1 = seq[t * V + 1];
        if (outdegree == 4) {
            for (int base = 0; base < basecount; ++base) {
                const float c0 = cost[base];
                const float c1 = cost[base + basecount];
                const float c2 = cost[base + 2 * basecount];
                const float c3 = cost[base + 3 * basecount];
                float best = c0;
                int besth = 0;
                if (c1 < best) { best = c1; besth = 1; }
                if (c2 < best) { best = c2; besth = 2; }
                if (c3 < best) { best = c3; besth = 3; }
                bestbasecost[base] = best;
                parent_high[static_cast<size_t>(t) * basecount + base] = static_cast<uint8_t>(besth);
            }
        } else {
            for (int base = 0; base < basecount; ++base) {
                float best = cost[base];
                int besth = 0;
                for (int h = 1; h < outdegree; ++h) {
                    const float c = cost[base + h * basecount];
                    if (c < best) {
                        best = c;
                        besth = h;
                    }
                }
                bestbasecost[base] = best;
                parent_high[static_cast<size_t>(t) * basecount + base] = static_cast<uint8_t>(besth);
            }
        }
        #pragma omp simd
        for (int y = 0; y < NSTATES; ++y) {
            const float a = lut[2 * y] - x0;
            const float b = lut[2 * y + 1] - x1;
            nextcost[y] = a * a + b * b + bestbasecost[y >> step_bits];
        }
        cost.swap(nextcost);
    }

    int final_state = 0;
    float final_best = INF;
    if (overlap < 0) {
        for (int s = 0; s < NSTATES; ++s) {
            if (cost[s] < final_best) {
                final_best = cost[s];
                final_state = s;
            }
        }
    } else {
        for (int high = 0; high < outdegree; ++high) {
            const int state = (high << (L - step_bits)) + overlap;
            if (cost[state] < final_best) {
                final_best = cost[state];
                final_state = state;
            }
        }
    }

    states[STEPS - 1] = static_cast<uint16_t>(final_state);
    for (int t = STEPS - 1; t > 0; --t) {
        const int base = states[t] >> step_bits;
        const int h = parent_high[static_cast<size_t>(t) * basecount + base];
        states[t - 1] = static_cast<uint16_t>(base + h * basecount);
    }
}

inline size_t write_bits_msb(uint8_t *out, size_t bitpos, size_t total_bits, uint32_t value, int nbits) {
    for (int bit = nbits - 1; bit >= 0; --bit) {
        if (bitpos >= total_bits) return bitpos;
        if ((value >> bit) & 1U) {
            out[bitpos / 8] |= static_cast<uint8_t>(1U << (7U - (bitpos % 8U)));
        }
        ++bitpos;
    }
    return bitpos;
}

inline uint16_t bf16_round_bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t bias = 0x7fffU + ((u >> 16U) & 1U);
    return static_cast<uint16_t>((u + bias) >> 16U);
}

inline void pack_scale(float alpha, const std::string &format, uint8_t *dst) {
    if (format == "bf16") {
        const uint16_t b = bf16_round_bits(alpha);
        dst[0] = static_cast<uint8_t>(b & 0xffU);
        dst[1] = static_cast<uint8_t>(b >> 8U);
    } else if (format == "log8") {
        int q = 0;
        if (alpha > 0.0f && std::isfinite(alpha)) {
            q = static_cast<int>(std::lround(std::log2(alpha) * 16.0f)) + 64;
            q = std::max(1, std::min(255, q));
        }
        dst[0] = static_cast<uint8_t>(q);
    } else {
        throw std::runtime_error("unknown scale format");
    }
}

inline float unpack_scale(const uint8_t *src, const std::string &format) {
    if (format == "bf16") {
        const uint16_t b = static_cast<uint16_t>(src[0]) | (static_cast<uint16_t>(src[1]) << 8U);
        const uint32_t u = static_cast<uint32_t>(b) << 16U;
        float x;
        std::memcpy(&x, &u, sizeof(x));
        return x;
    }
    if (format == "log8") {
        const int q = static_cast<int>(src[0]);
        if (q == 0) return 0.0f;
        return std::pow(2.0f, static_cast<float>(q - 64) / 16.0f);
    }
    throw std::runtime_error("unknown scale format");
}

inline int scale_bytes(const std::string &format) {
    if (format == "bf16") return 2;
    if (format == "log8") return 1;
    throw std::runtime_error("unknown scale format");
}

void encode_rows(const std::string &lut_path, const std::string &rows_path, const std::string &out_path,
                 size_t nrows, int step_bits, const std::string &format, int threads) {
    const auto lut = read_f32(lut_path, NSTATES * 2);
    auto rows = read_f32(rows_path, nrows * WIDTH);
    const int code_bytes = STEPS * step_bits / 8;
    const int row_bytes = code_bytes + scale_bytes(format);
    std::vector<uint8_t> payload(nrows * row_bytes, 0);

#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#endif

    #pragma omp parallel
    {
        std::vector<float> seq(WIDTH), rolled(WIDTH);
        std::vector<uint16_t> states(STEPS), firststates(STEPS);
        std::vector<float> cost(NSTATES), nextcost(NSTATES), err(NSTATES);
        const int basecount = 1 << (L - step_bits);
        std::vector<float> bestbasecost(basecount);
        std::vector<uint8_t> parent_high(static_cast<size_t>(STEPS) * basecount);

        #pragma omp for schedule(static)
        for (ptrdiff_t r = 0; r < static_cast<ptrdiff_t>(nrows); ++r) {
            const float *x = rows.data() + static_cast<size_t>(r) * WIDTH;
            double ss = 0.0;
            for (int i = 0; i < WIDTH; ++i) ss += static_cast<double>(x[i]) * x[i];
            const float norm = static_cast<float>(std::sqrt(ss));
            const float mul = norm > 0.0f ? static_cast<float>(std::sqrt(static_cast<double>(WIDTH))) / norm : 0.0f;
            for (int i = 0; i < WIDTH; ++i) seq[i] = x[i] * mul;

            // Positive torch/numpy roll by half the number of 2-value groups.
            for (int p = 0; p < STEPS; ++p) {
                const int src = (p - STEPS / 2 + STEPS) % STEPS;
                rolled[2 * p] = seq[2 * src];
                rolled[2 * p + 1] = seq[2 * src + 1];
            }
            viterbi_bitshift(rolled.data(), lut.data(), step_bits, -1, firststates, cost, nextcost, err, bestbasecost, parent_high);
            const int overlap = static_cast<int>(firststates[STEPS / 2] >> step_bits);
            viterbi_bitshift(seq.data(), lut.data(), step_bits, overlap, states, cost, nextcost, err, bestbasecost, parent_high);

            double fss = 0.0;
            for (int t = 0; t < STEPS; ++t) {
                const float a = lut[2 * states[t]];
                const float b = lut[2 * states[t] + 1];
                fss += static_cast<double>(a) * a + static_cast<double>(b) * b;
            }
            const float fnorm = static_cast<float>(std::sqrt(fss));
            const float alpha = fnorm > 0.0f ? norm / fnorm : 0.0f;

            uint8_t *dst = payload.data() + static_cast<size_t>(r) * row_bytes;
            std::memset(dst, 0, row_bytes);
            const size_t total_bits = static_cast<size_t>(STEPS * step_bits);
            size_t bitpos = write_bits_msb(dst, 0, total_bits, states[0], L);
            for (int t = 1; t < STEPS; ++t) {
                bitpos = write_bits_msb(dst, bitpos, total_bits, states[t] & ((1U << step_bits) - 1U), step_bits);
            }
            pack_scale(alpha, format, dst + code_bytes);
        }
    }
    write_bytes(out_path, payload);
}

inline uint32_t read_bits_msb(const uint8_t *in, size_t bitpos, int nbits) {
    uint32_t value = 0;
    for (int i = 0; i < nbits; ++i) {
        const size_t p = bitpos + static_cast<size_t>(i);
        value = (value << 1U) | ((in[p / 8] >> (7U - (p % 8U))) & 1U);
    }
    return value;
}


inline void decode_one_row(const uint8_t *src, const float *lut, int step_bits, const std::string &format, float *dst) {
    const int code_bytes = STEPS * step_bits / 8;
    const size_t total_bits = static_cast<size_t>(STEPS * step_bits);
    auto wrapped_bit = [&](size_t pos) -> uint32_t {
        if (pos >= total_bits) pos -= total_bits;
        return (src[pos / 8] >> (7U - (pos % 8U))) & 1U;
    };
    auto read_wrapped = [&](size_t pos, int nbits) -> uint32_t {
        uint32_t value = 0;
        for (int i = 0; i < nbits; ++i) value = (value << 1U) | wrapped_bit(pos + static_cast<size_t>(i));
        return value;
    };
    uint16_t states[STEPS];
    states[0] = static_cast<uint16_t>(read_wrapped(0, L));
    size_t pos = L;
    for (int t = 1; t < STEPS; ++t) {
        const uint32_t trans = read_wrapped(pos, step_bits);
        states[t] = static_cast<uint16_t>(((states[t - 1] << step_bits) & ((1U << L) - 1U)) + trans);
        pos += step_bits;
    }
    const float alpha = unpack_scale(src + code_bytes, format);
    for (int t = 0; t < STEPS; ++t) {
        dst[2 * t] = lut[2 * states[t]] * alpha;
        dst[2 * t + 1] = lut[2 * states[t] + 1] * alpha;
    }
}

constexpr size_t MLP_HEADER_BYTES = 16;
constexpr size_t MLP_PARAM_FLOATS = 34176;

std::vector<float> read_mlp_weights(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open MLP weights");
    in.seekg(0, std::ios::end);
    const size_t bytes = static_cast<size_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    if (bytes != MLP_HEADER_BYTES + MLP_PARAM_FLOATS * sizeof(float)) throw std::runtime_error("unexpected MLP weight file size");
    char magic[8];
    uint32_t version = 0, count = 0;
    in.read(magic, 8);
    in.read(reinterpret_cast<char *>(&version), 4);
    in.read(reinterpret_cast<char *>(&count), 4);
    if (std::memcmp(magic, "CPMLP13\0", 8) != 0 || version != 1 || count != MLP_PARAM_FLOATS) throw std::runtime_error("invalid MLP weight header");
    std::vector<float> w(MLP_PARAM_FLOATS);
    in.read(reinterpret_cast<char *>(w.data()), static_cast<std::streamsize>(w.size() * sizeof(float)));
    if (!in) throw std::runtime_error("short MLP weight read");
    return w;
}

inline float gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

inline void apply_mlp_denoiser(float *row, int head, const float *w) {
    const float *head_w = w;                    // [16,8]
    const float *w1 = w + 128;                  // [128,136]
    const float *b1 = w1 + 128 * 136;           // [128]
    const float *w2 = b1 + 128;                 // [128,128]
    const float *b2 = w2 + 128 * 128;           // [128]
    float z[136];
    for (int i = 0; i < WIDTH; ++i) z[i] = row[i];
    for (int i = 0; i < 8; ++i) z[WIDTH + i] = head_w[head * 8 + i];
    float hidden[128];
    for (int j = 0; j < 128; ++j) {
        float acc = b1[j];
        const float *wj = w1 + j * 136;
        #pragma omp simd reduction(+:acc)
        for (int k = 0; k < 136; ++k) acc += wj[k] * z[k];
        hidden[j] = gelu_exact(acc);
    }
    float correction[WIDTH];
    for (int i = 0; i < WIDTH; ++i) {
        float acc = b2[i];
        const float *wi = w2 + i * 128;
        #pragma omp simd reduction(+:acc)
        for (int j = 0; j < 128; ++j) acc += wi[j] * hidden[j];
        correction[i] = acc;
    }
    for (int i = 0; i < WIDTH; ++i) row[i] += correction[i];
}

constexpr int CPS3_GROUP_BYTES = 131;
constexpr int CPS3_GROUP_ROWS = 8;

inline int unpack_scale_index3(const uint8_t *src, int within) {
    const int bitpos = within * 3;
    int value = 0;
    for (int k = 0; k < 3; ++k) {
        const int p = bitpos + k;
        value = (value << 1) | ((src[p / 8] >> (7 - (p % 8))) & 1);
    }
    return value;
}

inline void decode_one_s3_row(const uint8_t *group, int within, const uint8_t *scale_table,
                              const float *lut, float *dst) {
    uint8_t payload[18] = {};
    std::memcpy(payload, group + within * 16, 16);
    const int idx = unpack_scale_index3(group + 128, within);
    payload[16] = scale_table[idx];
    decode_one_row(payload, lut, 2, "log8", dst);
}

std::vector<uint8_t> read_u8_exact(const std::string &path, size_t expected) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open uint8 input: " + path);
    in.seekg(0, std::ios::end);
    const size_t bytes = static_cast<size_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    if (bytes != expected) throw std::runtime_error("unexpected uint8 file size");
    std::vector<uint8_t> out(expected);
    in.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(bytes));
    if (!in) throw std::runtime_error("short uint8 read");
    return out;
}

void decode_rows_s3(const std::string &lut_path, const std::string &payload_path, const std::string &out_path,
                    size_t nrows, const std::string &scale_table_path) {
    const auto lut = read_f32(lut_path, NSTATES * 2);
    const auto scales = read_u8_exact(scale_table_path, 8);
    const size_t groups = (nrows + CPS3_GROUP_ROWS - 1) / CPS3_GROUP_ROWS;
    const size_t bytes = groups * CPS3_GROUP_BYTES;
    std::ifstream in(payload_path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open CPS3 payload");
    in.seekg(0, std::ios::end);
    if (static_cast<size_t>(in.tellg()) != bytes) throw std::runtime_error("unexpected CPS3 payload size");
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> payload(bytes);
    in.read(reinterpret_cast<char *>(payload.data()), static_cast<std::streamsize>(bytes));
    std::vector<float> out(nrows * WIDTH, 0.0f);
    #pragma omp parallel for schedule(static)
    for (ptrdiff_t r = 0; r < static_cast<ptrdiff_t>(nrows); ++r) {
        const size_t group = static_cast<size_t>(r) / CPS3_GROUP_ROWS;
        const int within = static_cast<int>(r) % CPS3_GROUP_ROWS;
        decode_one_s3_row(payload.data() + group * CPS3_GROUP_BYTES, within, scales.data(), lut.data(), out.data() + static_cast<size_t>(r) * WIDTH);
    }
    std::ofstream fout(out_path, std::ios::binary);
    fout.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
}

void bench_lookup_s3(const std::string &lut_path, const std::string &payload_path, size_t nrows,
                     const std::string &scale_table_path, size_t accesses) {
    const auto lut = read_f32(lut_path, NSTATES * 2);
    const auto scales = read_u8_exact(scale_table_path, 8);
    const size_t groups = (nrows + CPS3_GROUP_ROWS - 1) / CPS3_GROUP_ROWS;
    const size_t bytes = groups * CPS3_GROUP_BYTES;
    int fd = open(payload_path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open CPS3 payload for bench");
    void *map = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        close(fd);
        throw std::runtime_error("mmap failed");
    }
#ifdef POSIX_FADV_DONTNEED
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    const uint8_t *base = reinterpret_cast<const uint8_t *>(map);
    std::vector<uint32_t> indices(accesses);
    uint32_t rng = 20261211U;
    for (size_t i = 0; i < accesses; ++i) {
        rng = rng * 1664525U + 1013904223U;
        indices[i] = rng % nrows;
    }
    std::vector<double> cold_ns, warm_ns;
    std::vector<float> dst(WIDTH);
    volatile float sink = 0.0f;
    for (int pass = 0; pass < 2; ++pass) {
        for (uint32_t ix : indices) {
            const size_t group = static_cast<size_t>(ix) / CPS3_GROUP_ROWS;
            const int within = static_cast<int>(ix) % CPS3_GROUP_ROWS;
            const auto t0 = std::chrono::steady_clock::now();
            decode_one_s3_row(base + group * CPS3_GROUP_BYTES, within, scales.data(), lut.data(), dst.data());
            sink += dst[0];
            const auto t1 = std::chrono::steady_clock::now();
            const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
            (pass == 0 ? cold_ns : warm_ns).push_back(ns);
        }
    }
    auto summarize = [](std::vector<double> a) {
        std::sort(a.begin(), a.end());
        auto pct = [&](double q) { return a[static_cast<size_t>((a.size() - 1) * q)]; };
        double mean = 0.0;
        for (double x : a) mean += x;
        mean /= a.size();
        return std::make_tuple(mean, pct(0.5), pct(0.95));
    };
    const auto [cm, cp50, cp95] = summarize(cold_ns);
    const auto [wm, wp50, wp95] = summarize(warm_ns);
    munmap(map, bytes);
    close(fd);
    std::cout << "{\"cold_mean_ns\":" << cm << ",\"cold_p50_ns\":" << cp50 << ",\"cold_p95_ns\":" << cp95
              << ",\"warm_mean_ns\":" << wm << ",\"warm_p50_ns\":" << wp50 << ",\"warm_p95_ns\":" << wp95
              << ",\"accesses\":" << accesses << ",\"sink\":" << sink << "}\n";
}

void bench_lookup_s3_mlp(const std::string &lut_path, const std::string &payload_path, size_t nrows,
                     const std::string &scale_table_path, const std::string &weights_path, size_t accesses) {
    const auto lut = read_f32(lut_path, NSTATES * 2);
    const auto scales = read_u8_exact(scale_table_path, 8);
    const auto weights = read_mlp_weights(weights_path);
    const size_t groups = (nrows + CPS3_GROUP_ROWS - 1) / CPS3_GROUP_ROWS;
    const size_t bytes = groups * CPS3_GROUP_BYTES;
    int fd = open(payload_path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open CPS3 payload for bench");
    void *map = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        close(fd);
        throw std::runtime_error("mmap failed");
    }
#ifdef POSIX_FADV_DONTNEED
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    const uint8_t *base = reinterpret_cast<const uint8_t *>(map);
    std::vector<uint32_t> indices(accesses);
    uint32_t rng = 20261211U;
    for (size_t i = 0; i < accesses; ++i) {
        rng = rng * 1664525U + 1013904223U;
        indices[i] = rng % nrows;
    }
    std::vector<double> cold_ns, warm_ns;
    std::vector<float> dst(WIDTH);
    volatile float sink = 0.0f;
    for (int pass = 0; pass < 2; ++pass) {
        for (uint32_t ix : indices) {
            const size_t group = static_cast<size_t>(ix) / CPS3_GROUP_ROWS;
            const int within = static_cast<int>(ix) % CPS3_GROUP_ROWS;
            const auto t0 = std::chrono::steady_clock::now();
            decode_one_s3_row(base + group * CPS3_GROUP_BYTES, within, scales.data(), lut.data(), dst.data());
            apply_mlp_denoiser(dst.data(), static_cast<int>(ix & 15U), weights.data());
            sink += dst[0];
            const auto t1 = std::chrono::steady_clock::now();
            const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
            (pass == 0 ? cold_ns : warm_ns).push_back(ns);
        }
    }
    auto summarize = [](std::vector<double> a) {
        std::sort(a.begin(), a.end());
        auto pct = [&](double q) { return a[static_cast<size_t>((a.size() - 1) * q)]; };
        double mean = 0.0;
        for (double x : a) mean += x;
        mean /= a.size();
        return std::make_tuple(mean, pct(0.5), pct(0.95));
    };
    const auto [cm, cp50, cp95] = summarize(cold_ns);
    const auto [wm, wp50, wp95] = summarize(warm_ns);
    munmap(map, bytes);
    close(fd);
    std::cout << "{\"cold_mean_ns\":" << cm << ",\"cold_p50_ns\":" << cp50 << ",\"cold_p95_ns\":" << cp95
              << ",\"warm_mean_ns\":" << wm << ",\"warm_p50_ns\":" << wp50 << ",\"warm_p95_ns\":" << wp95
              << ",\"accesses\":" << accesses << ",\"sink\":" << sink << ",\"mlp_head_semantics\":\"diagnostic synthetic head=row_index%16\"}\n";
}

void decode_rows(const std::string &lut_path, const std::string &payload_path, const std::string &out_path,
                 size_t nrows, int step_bits, const std::string &format) {
    const auto lut = read_f32(lut_path, NSTATES * 2);
    std::ifstream in(payload_path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open payload");
    in.seekg(0, std::ios::end);
    const size_t bytes = static_cast<size_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    const int code_bytes = STEPS * step_bits / 8;
    const int row_bytes = code_bytes + scale_bytes(format);
    if (bytes != nrows * static_cast<size_t>(row_bytes)) throw std::runtime_error("unexpected payload size");
    std::vector<uint8_t> payload(bytes);
    in.read(reinterpret_cast<char *>(payload.data()), static_cast<std::streamsize>(bytes));
    std::vector<float> out(nrows * WIDTH, 0.0f);

    #pragma omp parallel for schedule(static)
    for (ptrdiff_t r = 0; r < static_cast<ptrdiff_t>(nrows); ++r) {
        const uint8_t *src = payload.data() + static_cast<size_t>(r) * row_bytes;
        float *dst = out.data() + static_cast<size_t>(r) * WIDTH;
        decode_one_row(src, lut.data(), step_bits, format, dst);
    }

    std::ofstream fout(out_path, std::ios::binary);
    fout.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
}


void decode_rows_mlp(const std::string &lut_path, const std::string &payload_path, const std::string &out_path,
                     size_t nrows, int step_bits, const std::string &format, const std::string &weights_path,
                     const std::string &heads_path) {
    const auto lut = read_f32(lut_path, NSTATES * 2);
    const auto weights = read_mlp_weights(weights_path);
    std::ifstream hin(heads_path, std::ios::binary);
    if (!hin) throw std::runtime_error("cannot open heads file");
    std::vector<uint8_t> heads(nrows);
    hin.read(reinterpret_cast<char *>(heads.data()), static_cast<std::streamsize>(nrows));
    if (!hin) throw std::runtime_error("short heads file");
    std::ifstream in(payload_path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open payload");
    in.seekg(0, std::ios::end);
    const size_t bytes = static_cast<size_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    const int code_bytes = STEPS * step_bits / 8;
    const int row_bytes = code_bytes + scale_bytes(format);
    if (bytes != nrows * static_cast<size_t>(row_bytes)) throw std::runtime_error("unexpected payload size");
    std::vector<uint8_t> payload(bytes);
    in.read(reinterpret_cast<char *>(payload.data()), static_cast<std::streamsize>(bytes));
    std::vector<float> out(nrows * WIDTH, 0.0f);

    #pragma omp parallel for schedule(static)
    for (ptrdiff_t r = 0; r < static_cast<ptrdiff_t>(nrows); ++r) {
        const uint8_t *src = payload.data() + static_cast<size_t>(r) * row_bytes;
        float *dst = out.data() + static_cast<size_t>(r) * WIDTH;
        decode_one_row(src, lut.data(), step_bits, format, dst);
        if (heads[r] >= 16) throw std::runtime_error("invalid head id");
        apply_mlp_denoiser(dst, static_cast<int>(heads[r]), weights.data());
    }

    std::ofstream fout(out_path, std::ios::binary);
    fout.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
}

void bench_lookup(const std::string &lut_path, const std::string &payload_path, size_t nrows, int step_bits,
                  const std::string &format, size_t accesses) {
    const auto lut = read_f32(lut_path, NSTATES * 2);
    const int row_bytes = STEPS * step_bits / 8 + scale_bytes(format);
    int fd = open(payload_path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open payload for bench");
    const size_t bytes = nrows * static_cast<size_t>(row_bytes);
    void *map = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        close(fd);
        throw std::runtime_error("mmap failed");
    }
#ifdef POSIX_FADV_DONTNEED
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    const uint8_t *base = reinterpret_cast<const uint8_t *>(map);
    std::vector<uint32_t> indices(accesses);
    uint32_t rng = 20261211U;
    for (size_t i = 0; i < accesses; ++i) {
        rng = rng * 1664525U + 1013904223U;
        indices[i] = rng % nrows;
    }
    std::vector<double> cold_ns, warm_ns;
    cold_ns.reserve(accesses);
    warm_ns.reserve(accesses);
    std::vector<float> dst(WIDTH);
    volatile float sink = 0.0f;
    for (int pass = 0; pass < 2; ++pass) {
        for (uint32_t ix : indices) {
            const auto t0 = std::chrono::steady_clock::now();
            decode_one_row(base + static_cast<size_t>(ix) * row_bytes, lut.data(), step_bits, format, dst.data());
            sink += dst[0];
            const auto t1 = std::chrono::steady_clock::now();
            const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
            (pass == 0 ? cold_ns : warm_ns).push_back(ns);
        }
    }
    auto summarize = [](std::vector<double> a) {
        std::sort(a.begin(), a.end());
        auto pct = [&](double q) { return a[static_cast<size_t>((a.size() - 1) * q)]; };
        double mean = 0.0;
        for (double x : a) mean += x;
        mean /= a.size();
        return std::make_tuple(mean, pct(0.5), pct(0.95));
    };
    const auto [cm, cp50, cp95] = summarize(cold_ns);
    const auto [wm, wp50, wp95] = summarize(warm_ns);
    munmap(map, bytes);
    close(fd);
    std::cout << "{\"cold_mean_ns\":" << cm << ",\"cold_p50_ns\":" << cp50 << ",\"cold_p95_ns\":" << cp95
              << ",\"warm_mean_ns\":" << wm << ",\"warm_p50_ns\":" << wp50 << ",\"warm_p95_ns\":" << wp95
              << ",\"accesses\":" << accesses << ",\"sink\":" << sink << "}\n";
}

void bench_lookup_mlp(const std::string &lut_path, const std::string &payload_path, size_t nrows, int step_bits,
                      const std::string &format, const std::string &weights_path, size_t accesses) {
    const auto lut = read_f32(lut_path, NSTATES * 2);
    const auto weights = read_mlp_weights(weights_path);
    const int row_bytes = STEPS * step_bits / 8 + scale_bytes(format);
    int fd = open(payload_path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open payload for bench");
    const size_t bytes = nrows * static_cast<size_t>(row_bytes);
    void *map = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        close(fd);
        throw std::runtime_error("mmap failed");
    }
#ifdef POSIX_FADV_DONTNEED
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    const uint8_t *base = reinterpret_cast<const uint8_t *>(map);
    std::vector<uint32_t> indices(accesses);
    uint32_t rng = 20261211U;
    for (size_t i = 0; i < accesses; ++i) {
        rng = rng * 1664525U + 1013904223U;
        indices[i] = rng % nrows;
    }
    std::vector<double> cold_ns, warm_ns;
    std::vector<float> dst(WIDTH);
    volatile float sink = 0.0f;
    for (int pass = 0; pass < 2; ++pass) {
        for (uint32_t ix : indices) {
            const auto t0 = std::chrono::steady_clock::now();
            decode_one_row(base + static_cast<size_t>(ix) * row_bytes, lut.data(), step_bits, format, dst.data());
            apply_mlp_denoiser(dst.data(), static_cast<int>(ix & 15U), weights.data());
            sink += dst[0];
            const auto t1 = std::chrono::steady_clock::now();
            const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
            (pass == 0 ? cold_ns : warm_ns).push_back(ns);
        }
    }
    auto summarize = [](std::vector<double> a) {
        std::sort(a.begin(), a.end());
        auto pct = [&](double q) { return a[static_cast<size_t>((a.size() - 1) * q)]; };
        double mean = 0.0;
        for (double x : a) mean += x;
        mean /= a.size();
        return std::make_tuple(mean, pct(0.5), pct(0.95));
    };
    const auto [cm, cp50, cp95] = summarize(cold_ns);
    const auto [wm, wp50, wp95] = summarize(warm_ns);
    munmap(map, bytes);
    close(fd);
    std::cout << "{\"cold_mean_ns\":" << cm << ",\"cold_p50_ns\":" << cp50 << ",\"cold_p95_ns\":" << cp95
              << ",\"warm_mean_ns\":" << wm << ",\"warm_p50_ns\":" << wp50 << ",\"warm_p95_ns\":" << wp95
              << ",\"accesses\":" << accesses << ",\"sink\":" << sink << ",\"mlp_head_semantics\":\"diagnostic synthetic head=row_index%16\"}\n";
}

} // namespace

int main(int argc, char **argv) {
    try {
        if (argc < 2) throw std::runtime_error("usage: cp_trellis_native encode|decode ...");
        const std::string mode = argv[1];
        if (mode == "encode") {
            if (argc != 9) throw std::runtime_error("encode lut rows out nrows step_bits scale_format threads");
            encode_rows(argv[2], argv[3], argv[4], std::stoull(argv[5]), std::stoi(argv[6]), argv[7], std::stoi(argv[8]));
        } else if (mode == "decode") {
            if (argc != 8) throw std::runtime_error("decode lut payload out nrows step_bits scale_format");
            decode_rows(argv[2], argv[3], argv[4], std::stoull(argv[5]), std::stoi(argv[6]), argv[7]);
        } else if (mode == "decodes3") {
            if (argc != 7) throw std::runtime_error("decodes3 lut payload out nrows scale_table_u8");
            decode_rows_s3(argv[2], argv[3], argv[4], std::stoull(argv[5]), argv[6]);
        } else if (mode == "benchs3") {
            if (argc != 7) throw std::runtime_error("benchs3 lut payload nrows scale_table_u8 accesses");
            bench_lookup_s3(argv[2], argv[3], std::stoull(argv[4]), argv[5], std::stoull(argv[6]));
        } else if (mode == "benchs3mlp") {
            if (argc != 8) throw std::runtime_error("benchs3mlp lut payload nrows scale_table_u8 weights accesses");
            bench_lookup_s3_mlp(argv[2], argv[3], std::stoull(argv[4]), argv[5], argv[6], std::stoull(argv[7]));
        } else if (mode == "decodemlp") {
            if (argc != 10) throw std::runtime_error("decodemlp lut payload out nrows step_bits scale_format weights heads_u8");
            decode_rows_mlp(argv[2], argv[3], argv[4], std::stoull(argv[5]), std::stoi(argv[6]), argv[7], argv[8], argv[9]);
        } else if (mode == "bench") {
            if (argc != 8) throw std::runtime_error("bench lut payload nrows step_bits scale_format accesses");
            bench_lookup(argv[2], argv[3], std::stoull(argv[4]), std::stoi(argv[5]), argv[6], std::stoull(argv[7]));
        } else if (mode == "benchmlp") {
            if (argc != 9) throw std::runtime_error("benchmlp lut payload nrows step_bits scale_format weights accesses");
            bench_lookup_mlp(argv[2], argv[3], std::stoull(argv[4]), std::stoi(argv[5]), argv[6], argv[7], std::stoull(argv[8]));
        } else {
            throw std::runtime_error("unknown mode");
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << "\n";
        return 2;
    }
}
