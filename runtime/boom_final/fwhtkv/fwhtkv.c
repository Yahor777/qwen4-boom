// FWHT-rotation scalar-quantized KV prototype (TurboQuant-style), CPU reference.
// Exact deterministic arithmetic. Validation harness: roundtrip + attention-score error.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdint.h>

static const float LM3[8] = {-2.15194570f,-1.34390928f,-0.75600528f,-0.24509418f,0.24509418f,0.75600528f,1.34390928f,2.15194570f};
static const float LM4[16] = {-2.73257611f,-2.06900201f,-1.61803086f,-1.25621657f,-0.94232780f,-0.65674936f,-0.38804214f,-0.12839293f,0.12839293f,0.38804214f,0.65674936f,0.94232780f,1.25621657f,1.61803086f,2.06900201f,2.73257611f};

// normalized FWHT, self-inverse (H/sqrt(n) is orthogonal symmetric)
static void fwht(float * x, int n) {
    for (int h = 1; h < n; h *= 2) {
        for (int i = 0; i < n; i += 2*h) {
            for (int j = i; j < i+h; j++) {
                float a = x[j], b = x[j+h];
                x[j]   = a + b;
                x[j+h] = a - b;
            }
        }
    }
    float s = 1.0f / sqrtf((float) n);
    for (int i = 0; i < n; i++) x[i] *= s;
}

// encode one 128-block: rotate, store fp32 scale=norm/sqrt(128) (fp16 in production) + packed indices
static int nearest_idx(float v, const float * cb, int ncb) {
    int best = 0; float bd = 1e30f;
    for (int i = 0; i < ncb; i++) { float d = fabsf(v - cb[i]); if (d < bd) { bd = d; best = i; } }
    return best;
}

static void encode_block(const float * x, float * scale_out, uint8_t * idx_out, int bits) {
    float r[128];
    memcpy(r, x, 128*sizeof(float));
    fwht(r, 128);
    double n2 = 0;
    for (int i = 0; i < 128; i++) n2 += (double) r[i]*r[i];
    float norm = sqrtf((float) n2);
    float scale = norm / sqrtf(128.0f);
    *scale_out = scale;
    const float * cb = bits == 3 ? LM3 : LM4;
    int ncb = bits == 3 ? 8 : 16;
    float inv = scale > 0 ? 1.0f/scale : 0.0f;
    for (int i = 0; i < 128; i++) idx_out[i] = (uint8_t) nearest_idx(r[i]*inv, cb, ncb);
}

static void decode_block(float * x, float scale, const uint8_t * idx, int bits) {
    const float * cb = bits == 3 ? LM3 : LM4;
    for (int i = 0; i < 128; i++) x[i] = cb[idx[i]] * scale;
    fwht(x, 128); // self-inverse
}

static double frand(unsigned * st) { *st = *st*1664525u + 1013904223u; return (*st >> 8) / 16777216.0; }
static double grand(unsigned * st) {
    double u1 = frand(st)+1e-12, u2 = frand(st);
    return sqrt(-2*log(u1))*cos(2*M_PI*u2);
}

int main(int argc, char ** argv) {
    int bits = argc > 1 ? atoi(argv[1]) : 3;
    int nvec = argc > 2 ? atoi(argv[2]) : 4096;
    unsigned st = 12345;

    // distribution modes: 0=gaussian, 1=outlier-channel heavy-tail (realistic KV)
    for (int mode = 0; mode < 2; mode++) {
        double mse_sum=0, ref2_sum=0, cosmin=1e9, cosmean=0;
        double dq_maxerr=0, dq_errsum=0, dq_refsum=0; int dq_n=0;
        double worst_rel_logit = 0;
        for (int v = 0; v < nvec; v++) {
            float x[128], xr[128];
            // fixed random outlier channels per mode, magnitudes 10-50x
            for (int i = 0; i < 128; i++) {
                double val = grand(&st);
                if (mode == 1) {
                    int ch = i % 8; // a few hot channels
                    if (ch < 2) val *= 10.0 + 40.0*frand(&st);
                }
                x[i] = (float) val;
            }
            float scale; uint8_t idx[128];
            encode_block(x, &scale, idx, bits);
            decode_block(xr, scale, idx, bits);
            double mse=0, ref2=0, dot=0, na=0, nb=0;
            for (int i = 0; i < 128; i++) {
                double d = x[i]-xr[i];
                mse += d*d; ref2 += (double)x[i]*x[i];
                dot += (double)x[i]*xr[i]; na += (double)x[i]*x[i]; nb += (double)xr[i]*xr[i];
            }
            mse_sum += mse; ref2_sum += ref2;
            double cs = dot/(sqrt(na)*sqrt(nb)+1e-12);
            cosmean += cs; if (cs < cosmin) cosmin = cs;
            // attention-score error: 64 random unit-ish queries
            for (int qq = 0; qq < 64; qq++) {
                float q[128];
                for (int i = 0; i < 128; i++) q[i] = (float) grand(&st);
                double la=0, lb=0;
                for (int i = 0; i < 128; i++) { la += (double) q[i]*x[i]; lb += (double) q[i]*xr[i]; }
                double err = fabs(la-lb);
                dq_maxerr = err > dq_maxerr ? err : dq_maxerr;
                dq_errsum += err; dq_refsum += fabs(la); dq_n++;
                double rel = err/(fabs(la)+1.0);
                worst_rel_logit = rel > worst_rel_logit ? rel : worst_rel_logit;
            }
        }
        printf("mode=%s bits=%d vecs=%d  relFroMSE=%.6f  cosmean=%.6f cosmin=%.6f  logiterr_maxabs=%.4f logiterr_meanabs=%.4f logitref_meanabs=%.4f worstrel=%.4f\n",
            mode==0?"gauss":"outlier", bits, nvec, mse_sum/(ref2_sum+1e-12), cosmean/nvec, cosmin,
            dq_maxerr, dq_errsum/dq_n, dq_refsum/dq_n, worst_rel_logit);
    }
    return 0;
}
