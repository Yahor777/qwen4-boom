// Phase 3 bounded random-access decode microbenchmark for compressed PLE rows.
// Decode cost is data-independent; quality is measured in experiments/phase3_ple_compression.py.
// Compile: gcc -O3 -mavx2 -mfma -mno-avx512f -o /tmp/phase3_ple_random_access benchmarks/phase3_ple_random_access.c
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define ROWS (1U << 20)
#define WIDTH 128
#define HEADS 16
#define ITERS 20000

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float bf16_to_float(uint16_t x) {
    uint32_t bits = ((uint32_t)x) << 16;
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static void decode_bf16(const uint8_t *table, uint32_t row, float *dst) {
    const uint16_t *src = (const uint16_t *)(table + (size_t)row * WIDTH * 2);
    for (int j = 0; j < WIDTH; j++) dst[j] = bf16_to_float(src[j]);
}

static void decode_pq8(const uint8_t *table, const float *cb, uint32_t row, float *dst) {
    const uint8_t *src = table + (size_t)row * 16;
    for (int p = 0; p < 16; p++) memcpy(dst + 8*p, cb + (p * 256 + src[p]) * 8, 32);
}

static void decode_scaled_pq8(const uint8_t *table, const uint16_t *scales, const float *cb, uint32_t row, float *dst) {
    decode_pq8(table, cb, row, dst);
    float scale = bf16_to_float(scales[row]);
    for (int j = 0; j < WIDTH; j++) dst[j] *= scale;
}

static void decode_scaled_pq8_sparse8(const uint8_t *table, const uint16_t *scales, const float *cb, const uint8_t *sparse_idx, const uint16_t *sparse_val, uint32_t row, float *dst) {
    decode_scaled_pq8(table, scales, cb, row, dst);
    for (int k = 0; k < 8; k++) {
        size_t p = (size_t)row * 8 + k;
        dst[sparse_idx[p]] += bf16_to_float(sparse_val[p]);
    }
}

static void decode_rvq4(const uint8_t *table, const float *cb, uint32_t row, float *dst) {
    const uint8_t *src = table + (size_t)row * 4;
    memset(dst, 0, WIDTH * sizeof(float));
    for (int s = 0; s < 4; s++) {
        const float *c = cb + ((size_t)s * 256 + src[s]) * WIDTH;
        for (int j = 0; j < WIDTH; j++) dst[j] += c[j];
    }
}

static void decode_scaled_rvq4(const uint8_t *table, const uint16_t *scales, const float *cb, uint32_t row, float *dst) {
    decode_rvq4(table, cb, row, dst);
    float scale = bf16_to_float(scales[row]);
    for (int j = 0; j < WIDTH; j++) dst[j] *= scale;
}

static inline uint32_t getbits10(const uint8_t *src, int part) {
    size_t bit = (size_t)part * 10;
    const uint8_t *q = src + (bit >> 3);
    uint32_t v = (uint32_t)q[0] | ((uint32_t)q[1] << 8) | ((uint32_t)q[2] << 16);
    return (v >> (bit & 7)) & 1023U;
}

static void decode_pq4_k1024(const uint8_t *table, const float *cb, uint32_t row, float *dst) {
    const uint8_t *src = table + (size_t)row * 40;
    for (int p = 0; p < 32; p++) {
        uint32_t idx = getbits10(src, p);
        memcpy(dst + 4*p, cb + ((size_t)p * 1024 + idx) * 4, 16);
    }
}

static void decode_scaled_pq4_k1024(const uint8_t *table, const uint16_t *scales, const float *cb, uint32_t row, float *dst) {
    decode_pq4_k1024(table, cb, row, dst);
    float scale = bf16_to_float(scales[row]);
    for (int j = 0; j < WIDTH; j++) dst[j] *= scale;
}

static void decode_scaled_pq4_k1024_sparse4(const uint8_t *table, const uint16_t *scales, const float *cb, const uint8_t *sparse_idx, const uint16_t *sparse_val, uint32_t row, float *dst) {
    decode_scaled_pq4_k1024(table, scales, cb, row, dst);
    for (int k = 0; k < 4; k++) {
        size_t p = (size_t)row * 4 + k;
        dst[sparse_idx[p]] += bf16_to_float(sparse_val[p]);
    }
}

static void decode_scaled_pq4_k1024_sparse8(const uint8_t *table, const uint16_t *scales, const float *cb, const uint8_t *sparse_idx, const uint16_t *sparse_val, uint32_t row, float *dst) {
    decode_scaled_pq4_k1024(table, scales, cb, row, dst);
    for (int k = 0; k < 8; k++) {
        size_t p = (size_t)row * 8 + k;
        dst[sparse_idx[p]] += bf16_to_float(sparse_val[p]);
    }
}

static void decode_interleaved_scaled_pq4_k1024_sparse8(const uint8_t *table, const float *cb, uint32_t row, float *dst) {
    const uint8_t *rec = table + (size_t)row * 66;
    for (int p = 0; p < 32; p++) {
        uint32_t idx = getbits10(rec, p);
        memcpy(dst + 4*p, cb + ((size_t)p * 1024 + idx) * 4, 16);
    }
    uint16_t scale_bits;
    memcpy(&scale_bits, rec + 40, 2);
    float scale = bf16_to_float(scale_bits);
    for (int j = 0; j < WIDTH; j++) dst[j] *= scale;
    for (int k = 0; k < 8; k++) {
        uint16_t val_bits;
        memcpy(&val_bits, rec + 50 + 2*k, 2);
        dst[rec[42 + k]] += bf16_to_float(val_bits);
    }
}

static inline float load_bf16_unaligned(const uint8_t *p) {
    uint16_t bits;
    memcpy(&bits, p, 2);
    return bf16_to_float(bits);
}

static void decode_scalar_affine_row4(const uint8_t *table, uint32_t row, float *dst) {
    const uint8_t *rec = table + (size_t)row * 68;
    float lo = load_bf16_unaligned(rec + 64);
    float scale = load_bf16_unaligned(rec + 66);
    for (int j = 0; j < 64; j++) {
        uint8_t v = rec[j];
        dst[2*j] = lo + (float)(v & 15) * scale;
        dst[2*j + 1] = lo + (float)(v >> 4) * scale;
    }
}

static void decode_scalar_cb_affine_row4(const uint8_t *table, const float *cb, uint32_t row, float *dst) {
    const uint8_t *rec = table + (size_t)row * 68;
    float lo = load_bf16_unaligned(rec + 64);
    float scale = load_bf16_unaligned(rec + 66) * 15.0f;
    for (int j = 0; j < 64; j++) {
        uint8_t v = rec[j];
        dst[2*j] = lo + cb[v & 15] * scale;
        dst[2*j + 1] = lo + cb[v >> 4] * scale;
    }
}

static void decode_scalar_affine_g32_b4(const uint8_t *table, uint32_t row, float *dst) {
    const uint8_t *rec = table + (size_t)row * 80;
    for (int g = 0; g < 4; g++) {
        float lo = load_bf16_unaligned(rec + 64 + 4*g);
        float scale = load_bf16_unaligned(rec + 66 + 4*g);
        for (int j = 0; j < 16; j++) {
            uint8_t v = rec[g * 16 + j];
            dst[g * 32 + 2*j] = lo + (float)(v & 15) * scale;
            dst[g * 32 + 2*j + 1] = lo + (float)(v >> 4) * scale;
        }
    }
}

#define ADAPT_HOT 128
static uint8_t *adapt_cold_table, *adapt_hot_table;
static uint32_t adapt_hot_ids[ADAPT_HOT];

static void decode_adaptive_scalar4_recurrent_exact(uint32_t row, float *dst) {
    int lo = 0, hi = ADAPT_HOT;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (adapt_hot_ids[mid] < row) lo = mid + 1;
        else hi = mid;
    }
    if (lo < ADAPT_HOT && adapt_hot_ids[lo] == row) {
        decode_bf16(adapt_hot_table, (uint32_t)lo, dst);
    } else {
        decode_scalar_affine_row4(adapt_cold_table, row - (uint32_t)lo, dst);
    }
}

static void decode_sensitivity_pq8(const uint8_t *table, const float *cb, const float *inv, uint32_t row, float *dst) {
    float z[WIDTH];
    decode_pq8(table, cb, row, z);
    for (int i = 0; i < WIDTH; i++) {
        float acc = 0.0f;
        const float *a = inv + i * WIDTH;
        for (int j = 0; j < WIDTH; j++) acc += z[j] * a[j];
        dst[i] = acc;
    }
}

typedef void (*decode_fn)(const void *, uint32_t, float *);

typedef struct {
    const char *name;
    int mode;
    double bytes_per_row;
} method_t;

static uint8_t *bf16_table, *pq_table, *rvq_table, *sparse_idx, *pq10_table, *interleaved_table, *scalar68_table, *scalar80_table;
static uint16_t *scales, *sparse_val;
static float *pq_cb, *rvq_cb, *inv_matrix, *pq4_cb, *scalar_cb;
static float *out;

static void run_method(const char *name, int mode, double bpr, const uint32_t *ids, double *elapsed) {
    double acc = 0.0;
    float checksum = 0.0f;
    for (int rep = 0; rep < 3; rep++) {
        double t0 = now_s();
        for (size_t it = 0; it < ITERS; it++) {
            for (int h = 0; h < HEADS; h++) {
                uint32_t row = ids[it * HEADS + h];
                float *dst = out + h * WIDTH;
                if (mode == 0) decode_bf16(bf16_table, row, dst);
                else if (mode == 1) decode_pq8(pq_table, pq_cb, row, dst);
                else if (mode == 2) decode_scaled_pq8(pq_table, scales, pq_cb, row, dst);
                else if (mode == 3) decode_scaled_pq8_sparse8(pq_table, scales, pq_cb, sparse_idx, sparse_val, row, dst);
                else if (mode == 4) decode_rvq4(rvq_table, rvq_cb, row, dst);
                else if (mode == 5) decode_scaled_rvq4(rvq_table, scales, rvq_cb, row, dst);
                else if (mode == 6) decode_sensitivity_pq8(pq_table, pq_cb, inv_matrix, row, dst);
                else if (mode == 7) decode_pq4_k1024(pq10_table, pq4_cb, row, dst);
                else if (mode == 8) decode_scaled_pq4_k1024(pq10_table, scales, pq4_cb, row, dst);
                else if (mode == 9) decode_scaled_pq4_k1024_sparse4(pq10_table, scales, pq4_cb, sparse_idx, sparse_val, row, dst);
                else if (mode == 10) decode_scaled_pq4_k1024_sparse8(pq10_table, scales, pq4_cb, sparse_idx, sparse_val, row, dst);
                else if (mode == 11) decode_interleaved_scaled_pq4_k1024_sparse8(interleaved_table, pq4_cb, row, dst);
                else if (mode == 12) decode_scalar_affine_row4(scalar68_table, row, dst);
                else if (mode == 13) decode_scalar_affine_g32_b4(scalar80_table, row, dst);
                else if (mode == 14) decode_scalar_cb_affine_row4(scalar68_table, scalar_cb, row, dst);
                else decode_adaptive_scalar4_recurrent_exact(row, dst);
            }
        }
        acc += now_s() - t0;
        checksum += out[0] + out[WIDTH * HEADS - 1];
    }
    *elapsed = acc / 3.0;
    printf("%s,%.6f,%.3f,%.1f,%.2f,checksum %.6e\n", name, *elapsed, (*elapsed) * 1e9 / ((double)ITERS * HEADS * WIDTH), 1.0 / ((*elapsed) / ITERS), bpr, checksum);
}

int main(void) {
    uint64_t rng = 12345;
    bf16_table = aligned_alloc(64, (size_t)ROWS * WIDTH * 2);
    pq_table = aligned_alloc(64, (size_t)ROWS * 16);
    pq10_table = aligned_alloc(64, (size_t)ROWS * 40 + 64);
    interleaved_table = aligned_alloc(64, (size_t)ROWS * 66 + 64);
    scalar68_table = aligned_alloc(64, (size_t)ROWS * 68 + 64);
    scalar80_table = aligned_alloc(64, (size_t)ROWS * 80 + 64);
    adapt_cold_table = aligned_alloc(64, (size_t)ROWS * 68 + 64);
    adapt_hot_table = aligned_alloc(64, (size_t)ADAPT_HOT * WIDTH * 2 + 64);
    rvq_table = aligned_alloc(64, (size_t)ROWS * 4);
    scales = aligned_alloc(64, (size_t)ROWS * 2);
    sparse_idx = aligned_alloc(64, (size_t)ROWS * 8);
    sparse_val = aligned_alloc(64, (size_t)ROWS * 8 * 2);
    pq_cb = aligned_alloc(64, 16 * 256 * 8 * sizeof(float));
    pq4_cb = aligned_alloc(64, 32 * 1024 * 4 * sizeof(float));
    scalar_cb = aligned_alloc(64, 16 * sizeof(float));
    rvq_cb = aligned_alloc(64, 4 * 256 * WIDTH * sizeof(float));
    inv_matrix = aligned_alloc(64, WIDTH * WIDTH * sizeof(float));
    out = aligned_alloc(64, HEADS * WIDTH * sizeof(float));
    if (!bf16_table || !pq_table || !pq10_table || !interleaved_table || !scalar68_table || !scalar80_table || !adapt_cold_table || !adapt_hot_table || !rvq_table || !scales || !sparse_idx || !sparse_val || !pq_cb || !pq4_cb || !scalar_cb || !rvq_cb || !inv_matrix || !out) return 2;
    for (size_t i = 0; i < (size_t)ROWS * WIDTH * 2; i++) bf16_table[i] = (uint8_t)splitmix64(&rng);
    for (size_t i = 0; i < (size_t)ROWS * 16; i++) pq_table[i] = (uint8_t)splitmix64(&rng);
    for (size_t i = 0; i < (size_t)ROWS * 40; i++) pq10_table[i] = (uint8_t)splitmix64(&rng);
    for (size_t i = 0; i < (size_t)ROWS * 66; i++) interleaved_table[i] = (uint8_t)splitmix64(&rng);
    for (size_t row = 0; row < ROWS; row++) {
        for (int k = 0; k < 8; k++) interleaved_table[row * 66 + 42 + k] %= WIDTH;
    }
    for (size_t i = 0; i < (size_t)ROWS * 68; i++) scalar68_table[i] = (uint8_t)splitmix64(&rng);
    for (size_t i = 0; i < (size_t)ROWS * 80; i++) scalar80_table[i] = (uint8_t)splitmix64(&rng);
    for (size_t i = 0; i < (size_t)ROWS * 68; i++) adapt_cold_table[i] = (uint8_t)splitmix64(&rng);
    for (size_t i = 0; i < (size_t)ADAPT_HOT * WIDTH * 2; i++) adapt_hot_table[i] = (uint8_t)splitmix64(&rng);
    for (int i = 0; i < ADAPT_HOT; i++) adapt_hot_ids[i] = (uint32_t)((uint64_t)i * ROWS / ADAPT_HOT);
    for (size_t i = 0; i < (size_t)ROWS * 4; i++) rvq_table[i] = (uint8_t)splitmix64(&rng);
    for (size_t i = 0; i < (size_t)ROWS; i++) scales[i] = 0x3f80;
    for (size_t i = 0; i < (size_t)ROWS * 8; i++) sparse_idx[i] = (uint8_t)(splitmix64(&rng) % WIDTH);
    for (size_t i = 0; i < (size_t)ROWS * 8; i++) sparse_val[i] = 0x3f80;
    for (size_t i = 0; i < 16 * 256 * 8; i++) pq_cb[i] = (float)((int)(splitmix64(&rng) % 200) - 100) / 100.0f;
    for (size_t i = 0; i < 32 * 1024 * 4; i++) pq4_cb[i] = (float)((int)(splitmix64(&rng) % 200) - 100) / 100.0f;
    for (int i = 0; i < 16; i++) scalar_cb[i] = (float)i / 15.0f;
    for (size_t i = 0; i < 4 * 256 * WIDTH; i++) rvq_cb[i] = (float)((int)(splitmix64(&rng) % 200) - 100) / 100.0f;
    memset(inv_matrix, 0, WIDTH * WIDTH * sizeof(float));
    for (int i = 0; i < WIDTH; i++) inv_matrix[i * WIDTH + i] = 1.0f;
    uint32_t *ids = malloc((size_t)ITERS * HEADS * sizeof(uint32_t));
    for (size_t i = 0; i < (size_t)ITERS * HEADS; i++) ids[i] = (uint32_t)(splitmix64(&rng) % ROWS);

    printf("method,total_s,ns_per_component,decode_tokens_per_s,bytes_per_row,checksum\n");
    double t;
    run_method("bf16_copy_convert", 0, 256.0, ids, &t);
    run_method("pq8_k256", 1, 16.0, ids, &t);
    run_method("scaled_pq8_k256", 2, 18.0, ids, &t);
    run_method("scaled_pq8_sparse8", 3, 42.0, ids, &t);
    run_method("rvq4_k256", 4, 4.0, ids, &t);
    run_method("scaled_rvq4_k256", 5, 6.0, ids, &t);
    run_method("sensitivity_pq8_identity_decode", 6, 16.0, ids, &t);
    run_method("pq4_k1024", 7, 40.0, ids, &t);
    run_method("scaled_pq4_k1024", 8, 42.0, ids, &t);
    run_method("scaled_pq4_k1024_sparse4", 9, 54.0, ids, &t);
    run_method("scaled_pq4_k1024_sparse8_split_arrays", 10, 66.0, ids, &t);
    run_method("scaled_pq4_k1024_sparse8_interleaved", 11, 66.0, ids, &t);
    run_method("scalar_affine_row4_interleaved", 12, 68.0, ids, &t);
    run_method("scalar_affine_g32_b4_interleaved", 13, 80.0, ids, &t);
    run_method("scalar_cb_affine_row4_interleaved", 14, 68.0, ids, &t);
    run_method("adaptive_scalar4_recurrent_exact", 15, 68.011, ids, &t);
    free(ids);
    return 0;
}
