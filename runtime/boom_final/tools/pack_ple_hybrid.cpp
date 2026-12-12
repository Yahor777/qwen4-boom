// Build a row-hybrid packed PLE blob: q1_0-compatible rows plus symmetric 2-bit rows.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <omp.h>
#include <unordered_map>
#include <immintrin.h>

static uint16_t fp16_from_fp32(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000;
    int exp = (int) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t mant = x & 0x7fffff;
    if (exp <= 0) return (uint16_t) sign;
    if (exp >= 31) return (uint16_t) (sign | 0x7c00);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (mant >> 13));
}

static float fp32_from_fp16(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    const uint32_t exp = (h >> 10) & 0x1f;
    const uint32_t mant = h & 0x03ff;
    uint32_t x;
    if (exp == 0) {
        x = sign | (mant ? 0x33800000u : 0);
    } else if (exp == 31) {
        x = sign | 0x7f800000u | (mant << 13);
    } else {
        x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

static inline float bf16_to_fp32(uint16_t x) {
    uint32_t u = (uint32_t) x << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct mmap_ro {
    const uint8_t * p = nullptr;
    size_t n = 0;
    int fd = -1;
    mmap_ro(const char * path) {
        fd = open(path, O_RDONLY);
        if (fd < 0) throw std::runtime_error("open input failed");
        struct stat st{};
        if (fstat(fd, &st) != 0) throw std::runtime_error("stat input failed");
        n = (size_t) st.st_size;
        p = (const uint8_t *) mmap(nullptr, n, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) throw std::runtime_error("mmap input failed");
    }
    ~mmap_ro() { if (p && p != MAP_FAILED) munmap((void *) p, n); if (fd >= 0) close(fd); }
};

static void put64(uint8_t * p, uint64_t x) { std::memcpy(p, &x, 8); }
static void put32(uint8_t * p, uint32_t x) { std::memcpy(p, &x, 4); }

struct row_err {
    float excess = 0.0f;
    float q1 = 0.0f;
    float q2 = 0.0f;
};

static inline void encode_q1(const float * x, uint8_t * out) {
    float sum = 0.0f;
    for (int j = 0; j < 128; ++j) sum += std::abs(x[j]);
    const float d = _cvtsh_ss((uint16_t) _cvtss_sh(sum / 128.0f, _MM_FROUND_TO_NEAREST_INT));
    const uint16_t h = (uint16_t) _cvtss_sh(d, _MM_FROUND_TO_NEAREST_INT);
    std::memcpy(out, &h, 2);
    std::memset(out + 2, 0, 16);
    for (int j = 0; j < 128; ++j) {
        if (x[j] >= 0.0f) out[2 + j/8] |= (uint8_t) (1u << (j % 8));
    }
}

static inline float q1_error(const float * x) {
    float sum = 0.0f;
    for (int j = 0; j < 128; ++j) sum += std::abs(x[j]);
    const float d = _cvtsh_ss((uint16_t) _cvtss_sh(sum / 128.0f, _MM_FROUND_TO_NEAREST_INT));
    float e = 0.0f;
    for (int j = 0; j < 128; ++j) {
        const float q = x[j] >= 0.0f ? d : -d;
        const float z = q - x[j];
        e += z*z;
    }
    return e;
}

static inline uint16_t q2_fp16_bits(float x) {
    return (uint16_t) _cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT);
}

static inline float q2_fp16_float(uint16_t h) {
    return _cvtsh_ss(h);
}

static inline float q2_block_error(const float * x, float d) {
    const __m256 vd = _mm256_set1_ps(d);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 three = _mm256_set1_ps(3.0f);
    __m256 acc = zero;
    for (int j = 0; j < 64; j += 8) {
        const __m256 vx = _mm256_loadu_ps(x + j);
        const __m256 zdiv = _mm256_div_ps(vx, vd);
        __m256 q = _mm256_add_ps(_mm256_floor_ps(_mm256_add_ps(zdiv, half)), one);
        q = _mm256_min_ps(_mm256_max_ps(q, zero), three);
        const __m256 rec = _mm256_mul_ps(_mm256_sub_ps(q, one), vd);
        const __m256 diff = _mm256_sub_ps(rec, vx);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(diff, diff));
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, acc);
    float e = 0.0f;
    for (float v : lanes) e += v;
    return e;
}

static inline void q2_block_params(const float * x, float & best_d, float & best_e) {
    best_e = 1e30f;
    best_d = 0.0f;
    uint16_t best_bits = 0;
    for (int sign = 0; sign <= 1; ++sign) {
        const uint16_t base = sign ? 0xb000 : 0x3000;
        const uint16_t end = sign ? 0xb700 : 0x3700;
        for (uint16_t bits = base; bits < end; bits += 8) {
            const float d = q2_fp16_float(bits);
            const float e = q2_block_error(x, d);
            if (e < best_e) {
                best_e = e;
                best_bits = bits;
            }
        }
    }
    const uint16_t signbit = best_bits & 0x8000;
    const uint16_t lo = best_bits > 8 ? best_bits - 8 : best_bits;
    const uint16_t hi = best_bits + 8;
    for (uint16_t bits = lo; bits <= hi; ++bits) {
        if ((bits & 0x8000) != signbit) continue;
        if ((bits & 0x7fff) < 0x3000 || (bits & 0x7fff) >= 0x3700) continue;
        const float d = q2_fp16_float(bits);
        const float e = q2_block_error(x, d);
        if (e < best_e) {
            best_e = e;
            best_bits = bits;
        }
    }
    best_d = q2_fp16_float(best_bits);
}

static inline float q2_error_row(const float * x) {
    float e = 0.0f;
    for (int b = 0; b < 2; ++b) {
        float d, eb;
        q2_block_params(x + 64*b, d, eb);
        e += eb;
    }
    return e;
}

static inline void encode_q2(const float * x, uint8_t * out) {
    for (int b = 0; b < 2; ++b) {
        const float * xb = x + 64*b;
        uint8_t * ob = out + 18*b;
        float d, e;
        q2_block_params(xb, d, e);
        const uint16_t h = q2_fp16_bits(d);
        std::memcpy(ob, &h, 2);
        std::memset(ob + 2, 0, 16);
        for (int j = 0; j < 64; ++j) {
            int q = (int) std::floor(xb[j] / d + 0.5f) + 1;
            q = std::max(0, std::min(3, q));
            ob[2 + j/4] |= (uint8_t) (q << ((j % 4) * 2));
        }
    }
}

int main(int argc, char ** argv) {
    if (argc != 6 && argc != 7) {
        std::cerr << "usage: pack_ple_hybrid BF16.gguf ABS_TENSOR_OFFSET ROWS OUT.qpleh Q2_FRACTION [FREQ.plfq]\n";
        return 2;
    }
    const char * input = argv[1];
    const uint64_t abs_off = std::stoull(argv[2]);
    const uint64_t rows = std::stoull(argv[3]);
    const char * outpath = argv[4];
    const double frac = std::stod(argv[5]);
    if (frac <= 0.0 || frac > 0.25) {
        std::cerr << "q2 fraction must be in (0, 0.25]\n";
        return 2;
    }

    mmap_ro src(input);
    if (abs_off + rows*256 > src.n) {
        std::cerr << "tensor range outside input\n";
        return 2;
    }

    std::vector<row_err> errs(rows);
    const int nth = std::max(1, std::min(32, omp_get_max_threads()));
    std::cerr << "scan " << rows << " rows with " << nth << " threads\n";
    #pragma omp parallel for schedule(static) num_threads(nth)
    for (int64_t r = 0; r < (int64_t) rows; ++r) {
        const uint16_t * raw = (const uint16_t *) (src.p + abs_off + (uint64_t) r * 256);
        float x[128];
        for (int j = 0; j < 128; ++j) x[j] = bf16_to_fp32(raw[j]);
        const float e1 = q1_error(x);
        const float e2 = q2_error_row(x);
        errs[r] = {e1 - e2, e1, e2};
    }

    std::vector<uint32_t> freq(rows, 0);
    uint64_t nforced = 0;
    if (argc == 7) {
        FILE * ff = fopen(argv[6], "rb");
        if (!ff) throw std::runtime_error("open frequency file failed");
        char magic[5] = {};
        if (fread(magic, 1, 4, ff) != 4 || std::memcmp(magic, "PLFQ", 4) != 0) throw std::runtime_error("bad frequency file magic");
        while (true) {
            uint32_t row = 0, count = 0;
            if (fread(&row, 4, 1, ff) != 1) break;
            if (fread(&count, 4, 1, ff) != 1) throw std::runtime_error("truncated frequency file");
            if (row < rows) {
                if (!freq[row]) ++nforced;
                freq[row] = count;
            }
        }
        fclose(ff);
        std::cerr << "frequency_rows=" << nforced << "\n";
    }

    std::vector<uint32_t> ids(rows);
    std::iota(ids.begin(), ids.end(), 0);
    const size_t nq2 = std::max<size_t>(1, (size_t) (rows * frac));
    std::nth_element(ids.begin(), ids.begin() + nq2, ids.end(), [&](uint32_t a, uint32_t b) {
        const double sa = errs[a].excess * ((double) freq[a] + 1e-6);
        const double sb = errs[b].excess * ((double) freq[b] + 1e-6);
        return sa > sb;
    });
    ids.resize(nq2);
    std::sort(ids.begin(), ids.end());

    const uint64_t header = 128;
    const uint64_t ids_off = header;
    const uint64_t q1_off = (ids_off + nq2*4 + 31) / 32 * 32;
    const uint64_t nq1 = rows - nq2;
    const uint64_t q2_off = (q1_off + nq1*18 + 31) / 32 * 32;
    const uint64_t total = q2_off + nq2*36;

    std::ofstream out(outpath, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("open output failed");
    out.seekp((std::streamoff) total - 1);
    out.put(0);
    out.flush();

    int fd = open(outpath, O_RDWR);
    if (fd < 0) throw std::runtime_error("mmap output open failed");
    uint8_t * dst = (uint8_t *) mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (dst == MAP_FAILED) throw std::runtime_error("mmap output failed");
    std::memset(dst, 0, total);
    std::memcpy(dst, "QPLEH01\0", 8);
    put32(dst + 8, 1);
    put32(dst + 12, 128);
    put64(dst + 16, rows);
    put64(dst + 24, nq2);
    put64(dst + 32, ids_off);
    put64(dst + 40, q1_off);
    put64(dst + 48, q2_off);
    put64(dst + 56, total);
    for (size_t i = 0; i < nq2; ++i) put32(dst + ids_off + 4*i, ids[i]);

    std::cerr << "encode q1_rows=" << nq1 << " q2_rows=" << nq2 << " bytes=" << total << "\n";
    #pragma omp parallel for schedule(static) num_threads(nth)
    for (int64_t r = 0; r < (int64_t) rows; ++r) {
        const uint16_t * raw = (const uint16_t *) (src.p + abs_off + (uint64_t) r * 256);
        float x[128];
        for (int j = 0; j < 128; ++j) x[j] = bf16_to_fp32(raw[j]);
        const uint32_t row = (uint32_t) r;
        auto it = std::lower_bound(ids.begin(), ids.end(), row);
        const bool is_q2 = it != ids.end() && *it == row;
        if (is_q2) {
            const uint64_t rank = (uint64_t) (it - ids.begin());
            encode_q2(x, dst + q2_off + rank*36);
        } else {
            const uint64_t rankq2 = (uint64_t) (it - ids.begin());
            const uint64_t rank = (uint64_t) row - rankq2;
            encode_q1(x, dst + q1_off + rank*18);
        }
    }
    munmap(dst, total);
    close(fd);

    double sum1 = 0, sum2sel = 0, sum2all = 0, base = 0;
    for (const auto & e : errs) {
        sum1 += e.q1;
        sum2all += e.q2;
        base += 1.0;
    }
    for (uint32_t id : ids) sum2sel += errs[id].excess;
    std::cerr << "q2_fraction=" << frac << " rows=" << rows << " nq2=" << nq2
              << " mean_excess_selected=" << (sum2sel / nq2)
              << " frequency_forced_rows=" << nforced
              << " q1_sse=" << sum1 << " q2all_sse=" << sum2all << "\n";
    return 0;
}
