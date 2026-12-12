// Optimized MSE quantizer for ggml Q2_0 blocks stored as BF16 input.
#include <immintrin.h>
#include <omp.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

static inline float bf16_to_f32(uint16_t v) {
    uint32_t bits = uint32_t(v) << 16;
    float x;
    memcpy(&x, &bits, 4);
    return x;
}

static inline uint16_t f32_to_f16(float x) {
    return uint16_t(_cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT));
}

static inline float f16_to_f32(uint16_t h) {
    return _cvtsh_ss(h);
}

static inline float block_mse_avx(const float * x, float d) {
    const __m256 vd = _mm256_set1_ps(d);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 three = _mm256_set1_ps(3.0f);
    __m256 acc = zero;
    for (int j = 0; j < 64; j += 8) {
        __m256 vx = _mm256_loadu_ps(x + j);
        __m256 z = _mm256_div_ps(vx, vd);
        __m256 q = _mm256_add_ps(_mm256_floor_ps(_mm256_add_ps(z, half)), one);
        q = _mm256_min_ps(_mm256_max_ps(q, zero), three);
        __m256 rec = _mm256_mul_ps(_mm256_sub_ps(q, one), vd);
        __m256 diff = _mm256_sub_ps(rec, vx);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(diff, diff));
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, acc);
    float s = 0.0f;
    for (float v : lanes) s += v;
    return s / 64.0f;
}

static inline void quantize_block(const float * x, float d, uint8_t * out) {
    uint8_t qs[16] = {};
    for (int byte_index = 0; byte_index < 16; ++byte_index) {
        uint8_t v = 0;
        for (int k = 0; k < 4; ++k) {
            int j = byte_index * 4 + k;
            float z = x[j] / d;
            int q = int(floorf(z + 0.5f) + 1.0f);
            if (q < 0) q = 0;
            if (q > 3) q = 3;
            v |= uint8_t(q << (k * 2));
        }
        qs[byte_index] = v;
    }
    uint16_t h = f32_to_f16(d);
    out[0] = uint8_t(h & 0xff);
    out[1] = uint8_t(h >> 8);
    memcpy(out + 2, qs, 16);
}

int main(int argc, char ** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s input_gguf byte_offset nblocks output_raw\n", argv[0]);
        return 2;
    }
    const char * input_path = argv[1];
    uint64_t byte_offset = strtoull(argv[2], nullptr, 0);
    uint64_t nblocks = strtoull(argv[3], nullptr, 0);
    const char * output_path = argv[4];

    int fd = open(input_path, O_RDONLY);
    if (fd < 0) { perror("open input"); return 1; }
    struct stat st;
    if (fstat(fd, &st) != 0) { perror("stat"); return 1; }
    if (byte_offset + nblocks * 128ull > uint64_t(st.st_size)) {
        fprintf(stderr, "input range is out of bounds\n"); return 1;
    }
    const uint8_t * src = (const uint8_t *)mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (src == MAP_FAILED) { perror("mmap"); return 1; }

    std::vector<uint8_t> out(nblocks * 18ull);
    auto t0 = std::chrono::steady_clock::now();
    double mse_sum = 0.0;

    #pragma omp parallel for schedule(dynamic, 4096) reduction(+:mse_sum)
    for (int64_t bi = 0; bi < int64_t(nblocks); ++bi) {
        const uint16_t * raw = (const uint16_t *)(src + byte_offset + uint64_t(bi) * 128ull);
        float x[64];
        for (int j = 0; j < 64; ++j) x[j] = bf16_to_f32(raw[j]);

        float best_mse = INFINITY;
        uint16_t best_bits = 0;
        for (int sign = 0; sign <= 1; ++sign) {
            uint16_t base = sign ? 0xb000 : 0x3000;
            uint16_t end = sign ? 0xb700 : 0x3700;
            for (uint16_t bits = base; bits < end; bits += 8) {
                float d = f16_to_f32(bits);
                float mse = block_mse_avx(x, d);
                if (mse < best_mse) {
                    best_mse = mse;
                    best_bits = bits;
                }
            }
        }
        uint16_t signbit = best_bits & 0x8000;
        uint16_t lo = best_bits > 8 ? best_bits - 8 : best_bits;
        uint16_t hi = best_bits + 8;
        for (uint16_t bits = lo; bits <= hi; ++bits) {
            if ((bits & 0x8000) != signbit) continue;
            if ((bits & 0x7fff) < 0x3000 || (bits & 0x7fff) >= 0x3700) continue;
            float d = f16_to_f32(bits);
            float mse = block_mse_avx(x, d);
            if (mse < best_mse) {
                best_mse = mse;
                best_bits = bits;
            }
        }

        float d = f16_to_f32(best_bits);
        quantize_block(x, d, out.data() + uint64_t(bi) * 18ull);
        mse_sum += best_mse;
    }

    FILE * fo = fopen(output_path, "wb");
    if (!fo) { perror("open output"); return 1; }
    if (fwrite(out.data(), 1, out.size(), fo) != out.size()) { perror("write output"); return 1; }
    if (fclose(fo) != 0) { perror("close output"); return 1; }
    auto t1 = std::chrono::steady_clock::now();
    double seconds = std::chrono::duration<double>(t1 - t0).count();
    printf("{\"output\":\"%s\",\"size\":%zu,\"blocks\":%llu,\"mean_block_mse\":%.9g,\"threads\":%d,\"seconds\":%.3f}\n",
        output_path, out.size(), (unsigned long long)nblocks, mse_sum / double(nblocks), omp_get_max_threads(), seconds);
    return 0;
}
