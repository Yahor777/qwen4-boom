// Exact scalar quantization semantics copied from PR27 qwen4exp_ple_codec_op.
// Input: rows*128 float32. Output: rows*256 float32 as [scalar1 row, scalar2 row].
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static float bf16_round(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    const uint32_t lsb = (u >> 16) & 1U;
    u += 0x7fffU + lsb;
    u &= 0xffff0000U;
    memcpy(&x, &u, 4);
    return x;
}

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    const int rows = atoi(argv[3]);
    FILE *fi = fopen(argv[1], "rb");
    FILE *fo = fopen(argv[2], "wb");
    if (!fi || !fo) return 3;
    float *x = malloc((size_t)rows * 128 * sizeof(float));
    float *out = malloc((size_t)rows * 256 * sizeof(float));
    if (fread(x, sizeof(float), (size_t)rows * 128, fi) != (size_t)rows * 128) return 4;
    static const float centers1[2] = {-0.8020263314247131f, 0.7969827055931091f};
    static const float centers2[4] = {-1.5098345279693604f, -0.4535883367061615f, 0.4509848952293396f, 1.4992868900299072f};
    for (int rrow = 0; rrow < rows; ++rrow) {
        for (int mode = 0; mode < 2; ++mode) {
            float *r = out + ((size_t)rrow * 2 + mode) * 128;
            memcpy(r, x + (size_t)rrow * 128, 128 * sizeof(float));
            double ss = 0.0;
            for (int j = 0; j < 128; ++j) ss += (double)r[j] * r[j];
            const float scale = bf16_round((float)sqrt(ss / 128.0) + 1e-20f);
            if (mode == 0) {
                const float boundary = (centers1[0] + centers1[1]) * 0.5f;
                for (int j = 0; j < 128; ++j) {
                    const int idx = r[j] / scale >= boundary ? 1 : 0;
                    r[j] = bf16_round(centers1[idx] * scale);
                }
            } else {
                const float b0 = (centers2[0] + centers2[1]) * 0.5f;
                const float b1 = (centers2[1] + centers2[2]) * 0.5f;
                const float b2 = (centers2[2] + centers2[3]) * 0.5f;
                for (int j = 0; j < 128; ++j) {
                    const float y = r[j] / scale;
                    const int idx = (y >= b0) + (y >= b1) + (y >= b2);
                    r[j] = bf16_round(centers2[idx] * scale);
                }
            }
        }
    }
    fwrite(out, sizeof(float), (size_t)rows * 256, fo);
    fclose(fi); fclose(fo); free(x); free(out);
    return 0;
}
