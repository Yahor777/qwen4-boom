// Benchmark for the Phase 4 custom packed affine research format.
// This is not a llama.cpp kernel; it measures simple scalar/vectorizable decode cost.
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static inline float half_to_float(uint16_t h) {
    return _cvtsh_ss(h);
}

static inline unsigned read_bits_le(const uint8_t *buf, size_t bitpos, int bits) {
    size_t byte = bitpos >> 3;
    unsigned shift = (unsigned)(bitpos & 7);
    uint32_t v = (uint32_t)buf[byte] | ((uint32_t)buf[byte + 1] << 8) | ((uint32_t)buf[byte + 2] << 16);
    return (v >> shift) & ((1u << bits) - 1u);
}

static void pack_bits_le(uint8_t *out, const uint8_t *q, size_t n, int bits) {
    for (size_t i = 0; i < n; i++) {
        size_t bitpos = i * (size_t)bits;
        size_t byte = bitpos >> 3;
        unsigned shift = (unsigned)(bitpos & 7);
        uint32_t v = (uint32_t)q[i] << shift;
        out[byte] |= (uint8_t)v;
        out[byte + 1] |= (uint8_t)(v >> 8);
        if (shift + (unsigned)bits > 16) out[byte + 2] |= (uint8_t)(v >> 16);
    }
}

static void dequant_affine(const uint8_t *packed, const uint16_t *mins, const uint16_t *scales,
                           float *out, size_t rows, size_t cols, int bits, int group) {
    size_t groups = cols / (size_t)group;
    for (size_t r = 0; r < rows; r++) {
        for (size_t g = 0; g < groups; g++) {
            float mn = half_to_float(mins[r * groups + g]);
            float sc = half_to_float(scales[r * groups + g]);
            for (size_t j = 0; j < (size_t)group; j++) {
                size_t i = r * cols + g * (size_t)group + j;
                out[i] = mn + sc * (float)read_bits_le(packed, i * (size_t)bits, bits);
            }
        }
    }
}

static void matvec_dense(const float *w, const float *x, float *y, size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; r++) {
        float acc = 0.0f;
        const float *wr = w + r * cols;
        for (size_t c = 0; c < cols; c++) acc += wr[c] * x[c];
        y[r] = acc;
    }
}

static void matvec_packed_affine(const uint8_t *packed, const uint16_t *mins, const uint16_t *scales,
                                 const float *x, float *y, size_t rows, size_t cols, int bits, int group) {
    size_t groups = cols / (size_t)group;
    for (size_t r = 0; r < rows; r++) {
        float acc = 0.0f;
        size_t base = r * cols;
        for (size_t g = 0; g < groups; g++) {
            float mn = half_to_float(mins[r * groups + g]);
            float sc = half_to_float(scales[r * groups + g]);
            for (size_t j = 0; j < (size_t)group; j++) {
                size_t i = base + g * (size_t)group + j;
                float w = mn + sc * (float)read_bits_le(packed, i * (size_t)bits, bits);
                acc += w * x[i - base];
            }
        }
        y[r] = acc;
    }
}

int main(int argc, char **argv) {
    size_t rows = argc > 1 ? (size_t)atol(argv[1]) : 1024;
    size_t cols = argc > 2 ? (size_t)atol(argv[2]) : 2048;
    int bits = argc > 3 ? atoi(argv[3]) : 3;
    int group = argc > 4 ? atoi(argv[4]) : 128;
    int reps = argc > 5 ? atoi(argv[5]) : 50;
    if (cols % (size_t)group || bits < 1 || bits > 8) {
        fprintf(stderr, "bad shape/bits/group\n");
        return 2;
    }
    size_t n = rows * cols;
    size_t groups = rows * (cols / (size_t)group);
    size_t packed_n = (n * (size_t)bits + 7) / 8 + 2;
    uint8_t *packed = calloc(packed_n, 1);
    uint8_t *q = malloc(n);
    uint16_t *mins = malloc(groups * sizeof(uint16_t));
    uint16_t *scales = malloc(groups * sizeof(uint16_t));
    float *w = malloc(n * sizeof(float));
    float *x = malloc(cols * sizeof(float));
    float *y = malloc(rows * sizeof(float));
    if (!packed || !q || !mins || !scales || !w || !x || !y) return 2;
    srand(20261209);
    for (size_t i = 0; i < n; i++) q[i] = (uint8_t)(rand() & ((1 << bits) - 1));
    for (size_t i = 0; i < groups; i++) {
        mins[i] = 0x3c00;      // 1.0 in fp16 bit pattern, used only as deterministic numeric input
        scales[i] = 0x3800;    // 0.5 in fp16 bit pattern
    }
    for (size_t i = 0; i < cols; i++) x[i] = (float)((int)(rand() % 2001 - 1000)) / 1000.0f;
    pack_bits_le(packed, q, n, bits);

    dequant_affine(packed, mins, scales, w, rows, cols, bits, group);
    matvec_dense(w, x, y, rows, cols);
    matvec_packed_affine(packed, mins, scales, x, y, rows, cols, bits, group);

    double t0 = now_s();
    for (int rep = 0; rep < reps; rep++) dequant_affine(packed, mins, scales, w, rows, cols, bits, group);
    double dequant_s = (now_s() - t0) / reps;

    t0 = now_s();
    for (int rep = 0; rep < reps; rep++) matvec_dense(w, x, y, rows, cols);
    double dense_mv_s = (now_s() - t0) / reps;

    t0 = now_s();
    for (int rep = 0; rep < reps; rep++) matvec_packed_affine(packed, mins, scales, x, y, rows, cols, bits, group);
    double packed_mv_s = (now_s() - t0) / reps;

    printf("{\"rows\":%zu,\"cols\":%zu,\"bits\":%d,\"group\":%d,\"weights\":%zu,"
           "\"dequant_ms\":%.6f,\"dense_matvec_ms\":%.6f,\"packed_matvec_ms\":%.6f,"
           "\"packed_overhead_vs_dense\":%.6f,\"dequant_mweights_per_s\":%.3f}\n",
           rows, cols, bits, group, n, dequant_s * 1000.0, dense_mv_s * 1000.0, packed_mv_s * 1000.0,
           packed_mv_s / dense_mv_s, (double)n / dequant_s / 1e6);
    free(packed); free(q); free(mins); free(scales); free(w); free(x); free(y);
    return 0;
}
