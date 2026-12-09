// Synthetic in-memory decode microbenchmark for Phase 4 hybrid PLE layouts.
// Measures arithmetic/addressing cost only; it is not model decode tok/s and not disk latency.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define WIDTH 128
#define REFS 65536
#define NROWS 1048576
#define ITERS 1000000

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline float bf16_to_f32(uint16_t x) {
    uint32_t u = ((uint32_t)x) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint32_t xorshift(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static inline uint16_t read_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static void fill_refs(uint16_t *refs) {
    uint32_t st = 123456789u;
    for (size_t i = 0; i < (size_t)REFS * WIDTH; i++) {
        uint32_t x = xorshift(&st);
        refs[i] = (uint16_t)(0x3c00 + (x & 0xff)); // small positive BF16-like values
    }
}

static double bench_scalar1(size_t lookups, float *out, double *checksum) {
    size_t row_bytes = 18;
    uint8_t *table = aligned_alloc(64, (NROWS * row_bytes + 63) / 64 * 64);
    for (size_t row = 0; row < NROWS; row++) {
        uint8_t *rec0 = table + row * row_bytes;
        for (int j = 0; j < 16; j++) rec0[j] = (uint8_t)(row * 131u + j * 17u);
        uint16_t one = 0x3f80;
        memcpy(rec0 + 16, &one, 2);
    }
    uint32_t rng = 99u;
    double sum = 0.0;
    double t0 = now_s();
    for (size_t it = 0; it < lookups; it++) {
        size_t row = xorshift(&rng) % NROWS;
        const uint8_t *rec = table + row * row_bytes;
        float scale = bf16_to_f32(read_u16(rec + 16));
        float mag = 0.7969827055931091f * scale;
        for (int j = 0; j < WIDTH; j++) {
            int bit = (rec[j / 8] >> (j % 8)) & 1;
            out[j] = bit ? mag : -mag;
        }
        sum += out[it % WIDTH];
    }
    double dt = now_s() - t0;
    free(table);
    *checksum = sum;
    return dt;
}

static double bench_hybrid(size_t lookups, int k, int coefficients, float *out, double *checksum) {
    uint16_t *refs = aligned_alloc(64, (size_t)REFS * WIDTH * 2);
    fill_refs(refs);
    size_t stride = (size_t)k * (coefficients ? 4 : 2);
    uint8_t *table = aligned_alloc(64, (NROWS * stride + 63) / 64 * 64);
    uint32_t st = 20261209u;
    for (size_t row = 0; row < NROWS; row++) {
        uint8_t *rec0 = table + row * stride;
        for (int c0 = 0; c0 < k; c0++) {
            uint16_t v = (uint16_t)(xorshift(&st) % REFS);
            memcpy(rec0 + 2 * c0, &v, 2);
        }
        if (coefficients) {
            for (int c0 = 0; c0 < k; c0++) {
                uint16_t v = (uint16_t)(0x3f80 + (xorshift(&st) & 0xff)); // finite positive BF16 near 1.0
                memcpy(rec0 + 2 * k + 2 * c0, &v, 2);
            }
        }
    }
    uint32_t rng = 42u;
    double sum = 0.0;
    double t0 = now_s();
    for (size_t it = 0; it < lookups; it++) {
        size_t row = xorshift(&rng) % NROWS;
        const uint8_t *rec = table + row * stride;
        for (int j = 0; j < WIDTH; j++) out[j] = 0.0f;
        for (int c = 0; c < k; c++) {
            uint16_t rid = read_u16(rec + 2 * c);
            float coeff = coefficients ? bf16_to_f32(read_u16(rec + 2 * k + 2 * c)) : 1.0f / (float)k;
            const uint16_t *ref = refs + (size_t)rid * WIDTH;
            for (int j = 0; j < WIDTH; j++) out[j] += bf16_to_f32(ref[j]) * coeff;
        }
        sum += out[it % WIDTH];
    }
    double dt = now_s() - t0;
    free(table);
    free(refs);
    *checksum = sum;
    return dt;
}

int main(void) {
    float *out = aligned_alloc(64, WIDTH * sizeof(float));
    printf("method,k,coefficients,lookups,total_s,ns_per_lookup,lookups_per_s,checksum\n");
    struct { const char *name; int k; int coeff; } cases[] = {
        {"hybrid_nearest_uniform", 1, 0}, {"hybrid_nearest_uniform", 2, 0}, {"hybrid_nearest_uniform", 3, 0},
        {"hybrid_locally_linear", 1, 1}, {"hybrid_locally_linear", 2, 1}, {"hybrid_locally_linear", 3, 1},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        double checksum = 0.0;
        double dt = bench_hybrid(ITERS, cases[i].k, cases[i].coeff, out, &checksum);
        printf("%s,%d,%d,%d,%.6f,%.3f,%.1f,%.6e\n", cases[i].name, cases[i].k, cases[i].coeff, ITERS, dt, dt * 1e9 / ITERS, ITERS / dt, checksum);
    }
    double checksum = 0.0;
    double dt = bench_scalar1(ITERS, out, &checksum);
    printf("scalar_lloyd_1bit_rms,1,0,%d,%.6f,%.3f,%.1f,%.6e\n", ITERS, dt, dt * 1e9 / ITERS, ITERS / dt, checksum);
    free(out);
    return 0;
}
