// Bounded decode/indexing microbenchmark for compressed PLE rows.
// Uses synthetic packed tables because decode cost is data-independent; quality is measured separately.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

#define ROWS 65536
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

int main(void) {
    const float cb2[4] = {-1.35f, -0.35f, 0.35f, 1.35f};
    uint8_t *bf16_rows = aligned_alloc(64, ROWS * WIDTH * 2);
    uint8_t *q2_rows = aligned_alloc(64, ROWS * 32);
    uint16_t *q2_scales = aligned_alloc(64, ROWS * 2);
    float *pq_cb = aligned_alloc(64, 256 * 4 * sizeof(float));
    uint8_t *pq_rows = aligned_alloc(64, ROWS * 32);
    float *out = aligned_alloc(64, HEADS * WIDTH * sizeof(float));
    uint64_t rng = 12345;
    for (size_t i = 0; i < ROWS * WIDTH * 2; i++) bf16_rows[i] = (uint8_t)splitmix64(&rng);
    for (size_t i = 0; i < ROWS * 32; i++) q2_rows[i] = (uint8_t)splitmix64(&rng);
    for (size_t i = 0; i < ROWS; i++) q2_scales[i] = 0x3f80;
    for (size_t i = 0; i < 256 * 4; i++) pq_cb[i] = (float)((int)(splitmix64(&rng) % 200) - 100) / 100.0f;
    for (size_t i = 0; i < ROWS * 32; i++) pq_rows[i] = (uint8_t)splitmix64(&rng);
    uint32_t *ids = malloc(ITERS * HEADS * sizeof(uint32_t));
    for (size_t i = 0; i < ITERS * HEADS; i++) ids[i] = (uint32_t)(splitmix64(&rng) % ROWS);

    double times[3] = {0, 0, 0};
    float checksum = 0.0f;
    for (int rep = 0; rep < 3; rep++) {
        double t0 = now_s();
        for (size_t it = 0; it < ITERS; it++) {
            for (int h = 0; h < HEADS; h++) {
                const uint8_t *src = bf16_rows + (size_t)ids[it * HEADS + h] * WIDTH * 2;
                float *dst = out + h * WIDTH;
                for (int j = 0; j < WIDTH; j++) {
                    uint32_t x = ((const uint16_t *)src)[j];
                    uint32_t bits = x << 16;
                    memcpy(&dst[j], &bits, 4);
                }
            }
        }
        double t1 = now_s();
        times[0] += t1 - t0;
        for (int j = 0; j < 32; j++) checksum += out[j];
    }
    for (int rep = 0; rep < 3; rep++) {
        double t0 = now_s();
        for (size_t it = 0; it < ITERS; it++) {
            for (int h = 0; h < HEADS; h++) {
                uint32_t row = ids[it * HEADS + h];
                const uint8_t *src = q2_rows + (size_t)row * 32;
                uint32_t su16 = q2_scales[row];
                uint32_t scale_bits = su16 << 16;
                float scale;
                memcpy(&scale, &scale_bits, 4);
                float *dst = out + h * WIDTH;
                for (int j = 0; j < 32; j++) {
                    uint8_t v = src[j];
                    dst[4*j+0] = scale * cb2[v & 3];
                    dst[4*j+1] = scale * cb2[(v >> 2) & 3];
                    dst[4*j+2] = scale * cb2[(v >> 4) & 3];
                    dst[4*j+3] = scale * cb2[v >> 6];
                }
            }
        }
        double t1 = now_s();
        times[1] += t1 - t0;
        for (int j = 0; j < 32; j++) checksum += out[j];
    }
    for (int rep = 0; rep < 3; rep++) {
        double t0 = now_s();
        for (size_t it = 0; it < ITERS; it++) {
            for (int h = 0; h < HEADS; h++) {
                const uint8_t *src = pq_rows + (size_t)ids[it * HEADS + h] * 32;
                float *dst = out + h * WIDTH;
                for (int j = 0; j < 32; j++) {
                    memcpy(dst + 4*j, pq_cb + 4*src[j], 16);
                }
            }
        }
        double t1 = now_s();
        times[2] += t1 - t0;
        for (int j = 0; j < 32; j++) checksum += out[j];
    }
    double vals = (double)ITERS * HEADS * WIDTH;
    printf("method,total_s,ns_per_component,decode_tokens_per_s,compressed_bytes_per_token\n");
    printf("bf16_copy_convert,%.6f,%.3f,%.1f,%d\n", times[0]/3, times[0]*1e9/vals/3, 1.0/(times[0]/3/ITERS), HEADS*WIDTH*2);
    printf("scalar2bit_lloyd,%.6f,%.3f,%.1f,%d\n", times[1]/3, times[1]*1e9/vals/3, 1.0/(times[1]/3/ITERS), HEADS*34);
    printf("pq_subdim4_k256,%.6f,%.3f,%.1f,%d\n", times[2]/3, times[2]*1e9/vals/3, 1.0/(times[2]/3/ITERS), HEADS*32);
    printf("checksum,%.8f\n", checksum);
    return 0;
}
