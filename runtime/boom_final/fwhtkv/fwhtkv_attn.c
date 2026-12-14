// attention-output error proxy: cache of N keys/values, softmax(q.k/sqrt(d)).V exact vs compressed
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

static const float LM3[8] = {-2.15194570f,-1.34390928f,-0.75600528f,-0.24509418f,0.24509418f,0.75600528f,1.34390928f,2.15194570f};
static const float LM4[16] = {-2.73257611f,-2.06900201f,-1.61803086f,-1.25621657f,-0.94232780f,-0.65674936f,-0.38804214f,-0.12839293f,0.12839293f,0.38804214f,0.65674936f,0.94232780f,1.25621657f,1.61803086f,2.06900201f,2.73257611f};

static void fwht(float * x, int n) {
    for (int h = 1; h < n; h *= 2)
        for (int i = 0; i < n; i += 2*h)
            for (int j = i; j < i+h; j++) {
                float a = x[j], b = x[j+h];
                x[j] = a+b; x[j+h] = a-b;
            }
    float s = 1.0f/sqrtf((float)n);
    for (int i = 0; i < n; i++) x[i] *= s;
}
static int nearest_idx(float v, const float * cb, int ncb) {
    int best=0; float bd=1e30f;
    for (int i = 0; i < ncb; i++) { float d=fabsf(v-cb[i]); if (d<bd){bd=d;best=i;} }
    return best;
}
static void enc(const float * x, float * sc, uint8_t * ix, int bits) {
    float r[128]; memcpy(r,x,512); fwht(r,128);
    double n2=0; for (int i=0;i<128;i++) n2+=(double)r[i]*r[i];
    float scale = sqrtf((float)n2)/sqrtf(128.0f);
    *sc=scale;
    const float * cb = bits==3?LM3:LM4; int ncb = bits==3?8:16;
    float inv = scale>0?1.0f/scale:0;
    for (int i=0;i<128;i++) ix[i]=(uint8_t)nearest_idx(r[i]*inv,cb,ncb);
}
static void dec(float * x, float scale, const uint8_t * ix, int bits) {
    const float * cb = bits==3?LM3:LM4;
    for (int i=0;i<128;i++) x[i]=cb[ix[i]]*scale;
    fwht(x,128);
}
static double frand(unsigned * st){*st=*st*1664525u+1013904223u;return(*st>>8)/16777216.0;}
static double grand(unsigned * st){double u1=frand(st)+1e-12,u2=frand(st);return sqrt(-2*log(u1))*cos(2*M_PI*u2);}

int main(int argc, char ** argv) {
    int bits = argc>1?atoi(argv[1]):3;
    int N = argc>2?atoi(argv[2]):2048;   // keys per cache (QSA selection size)
    int trials = argc>3?atoi(argv[3]):200;
    unsigned st=999;
    static float keys[4096][128], vals[4096][128];
    static float keysr[4096][128], valsr[4096][128];

    double out_rel_err_sum=0, out_cos_sum=0, maxw_rel_err_sum=0;
    for (int t = 0; t < trials; t++) {
        // one shared outlier-channel structure per trial, magnitudes per-channel random
        float chmag[128];
        for (int i = 0; i < 128; i++) chmag[i] = (i%8<2) ? (float)(8.0+30.0*frand(&st)) : 1.0f;
        for (int k = 0; k < N; k++) {
            float x[128], v[128];
            double n2x=0;
            for (int i = 0; i < 128; i++) {
                x[i] = (float)(grand(&st)*chmag[i]);
                v[i] = (float) grand(&st);
                n2x += (double)x[i]*x[i];
            }
            {
                float scn = sqrtf(128.0f/(float)n2x); // attn_k_norm RMS-normalizes keys per head
                for (int i = 0; i < 128; i++) x[i] *= scn;
            }
            float sc; uint8_t ix[128];
            enc(x,&sc,ix,bits); dec(keysr[k],sc,ix,bits);
            enc(v,&sc,ix,bits); dec(valsr[k],sc,ix,bits);
            memcpy(keys[k],x,512); memcpy(vals[k],v,512);
        }
        float q[128];
        {
            double n2q=0;
            for (int i = 0; i < 128; i++) { q[i] = (float) grand(&st); n2q += (double)q[i]*q[i]; }
            float sc = sqrtf(128.0f/(float)n2q); // qk-norm: RMS-normalize to unit RMS like real heads
            for (int i = 0; i < 128; i++) q[i] *= sc;
        }
        double la[4096], lb[4096], mx_a=-1e30, mx_b=-1e30;
        double inv_d = 1.0/sqrt(128.0);
        for (int k = 0; k < N; k++) {
            double a=0,b=0;
            for (int i = 0; i < 128; i++) { a += (double)q[i]*keys[k][i]; b += (double)q[i]*keysr[k][i]; }
            la[k]=a*inv_d; lb[k]=b*inv_d;
            if (la[k]>mx_a)mx_a=la[k]; if (lb[k]>mx_b)mx_b=lb[k];
        }
        double sa=0,sb=0, wa[4096], wb[4096];
        for (int k = 0; k < N; k++) { wa[k]=exp(la[k]-mx_a); wb[k]=exp(lb[k]-mx_b); sa+=wa[k]; sb+=wb[k]; }
        double oa[128]={0}, ob[128]={0};
        double mw_err=0, mw_ref=0;
        for (int k = 0; k < N; k++) {
            wa[k]/=sa; wb[k]/=sb;
            mw_err += fabs(wa[k]-wb[k]); mw_ref += wa[k];
            for (int i = 0; i < 128; i++) { oa[i]+=wa[k]*vals[k][i]; ob[i]+=wb[k]*valsr[k][i]; }
        }
        double dd=0,na=0,nb=0,dot=0;
        for (int i = 0; i < 128; i++) {
            double d=oa[i]-ob[i]; dd+=d*d; na+=oa[i]*oa[i]; nb+=ob[i]*ob[i]; dot+=oa[i]*ob[i];
        }
        out_rel_err_sum += sqrt(dd/(na+1e-12));
        out_cos_sum += dot/(sqrt(na)*sqrt(nb)+1e-12);
        maxw_rel_err_sum += mw_err/(mw_ref+1e-12);
    }
    printf("bits=%d N=%d trials=%d  attnout_relL2=%.5f  attnout_cos=%.5f  weight_L1_rel=%.5f\n",
        bits, N, trials, out_rel_err_sum/trials, out_cos_sum/trials, maxw_rel_err_sum/trials);
    return 0;
}
