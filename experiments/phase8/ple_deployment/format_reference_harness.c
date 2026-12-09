
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#define QK 64
#define GGML_VQ3_G (8.6373016238e-03f)
static const int8_t ggml_vq3_cb[128][3] = {
  {-24,-19,-24},
  {-37,-20,-123},
  {-41,-18,18},
  {23,-6,27},
  {29,-15,-65},
  {-3,4,0},
  {-59,-25,72},
  {-68,-13,-66},
  {11,-54,-122},
  {-84,-5,30},
  {35,-51,51},
  {-19,8,50},
  {54,9,62},
  {12,-74,-55},
  {-41,-73,-34},
  {16,46,19},
  {-62,-70,-111},
  {69,-14,116},
  {-65,-73,20},
  {70,11,12},
  {75,-2,-40},
  {55,43,-65},
  {-6,62,-121},
  {-47,32,16},
  {73,-64,65},
  {-22,67,121},
  {62,61,-9},
  {5,80,-18},
  {-123,-46,55},
  {-119,-58,-56},
  {-24,-120,-122},
  {-57,48,-72},
  {-125,-52,-3},
  {-30,77,27},
  {-19,-126,-11},
  {43,-118,-118},
  {-56,69,-22},
  {52,-122,119},
  {120,6,-116},
  {123,-22,-59},
  {124,-26,115},
  {127,4,-10},
  {-97,-121,-34},
  {119,46,-48},
  {117,54,-115},
  {7,117,76},
  {9,120,26},
  {-122,-113,102},
  {-123,-114,19},
  {5,124,-58},
  {51,122,-8},
  {100,-123,51},
  {114,-111,-62},
  {62,123,52},
  {-56,119,-59},
  {-122,6,-31},
  {-123,8,120},
  {-121,40,-121},
  {122,-120,-3},
  {-127,1,15},
  {114,114,111},
  {121,114,28},
  {-114,97,118},
  {-119,116,48},
  {5,-19,75},
  {16,-14,126},
  {10,8,-122},
  {-18,-41,-70},
  {18,-35,-16},
  {-13,-51,18},
  {-37,-47,123},
  {29,16,-25},
  {-15,8,-63},
  {-15,14,120},
  {-19,-71,69},
  {-75,-42,-18},
  {31,-64,121},
  {60,-2,-118},
  {-15,37,-26},
  {1,49,66},
  {20,-81,0},
  {43,42,120},
  {66,-41,8},
  {63,-53,-98},
  {4,58,-67},
  {63,-62,-38},
  {-115,-30,-124},
  {-108,-47,118},
  {53,59,-124},
  {-54,31,-125},
  {58,65,56},
  {-62,19,123},
  {-5,-119,115},
  {-66,13,-23},
  {-24,-121,38},
  {-31,-120,-66},
  {-61,-113,118},
  {-63,46,65},
  {30,-121,48},
  {35,-124,-54},
  {118,-18,34},
  {-76,-122,46},
  {56,-122,-4},
  {118,26,62},
  {122,-48,-117},
  {115,44,120},
  {122,-56,-12},
  {38,112,124},
  {-113,-115,-109},
  {124,-70,44},
  {121,55,14},
  {63,110,-59},
  {25,123,-120},
  {-47,113,-121},
  {-24,124,-9},
  {116,-106,119},
  {-51,117,60},
  {-40,124,122},
  {114,-118,-124},
  {-115,55,13},
  {-124,4,-76},
  {-124,26,64},
  {-74,117,8},
  {-119,59,-46},
  {110,120,-115},
  {121,116,-38},
  {-115,114,-106},
  {-122,121,-25}
};

static uint16_t fp32_to_fp16_bits(float f) {
    // portable enough for finite nonnegative scales here: use software round-to-nearest-even
    uint32_t x; memcpy(&x,&f,4);
    uint32_t sign=(x>>16)&0x8000U;
    int exp=((x>>23)&0xff)-127+15;
    uint32_t mant=x&0x7fffffU;
    if (exp<=0) {
        if (exp<-10) return sign;
        mant |= 0x800000U;
        int shift=14-exp;
        uint32_t half=(mant>>shift);
        uint32_t rem=mant&((1U<<shift)-1U);
        uint32_t halfway=1U<<(shift-1);
        if (rem>halfway || (rem==halfway && (half&1))) half++;
        return sign|half;
    }
    if (exp>=31) return sign|0x7c00U;
    uint32_t half=(exp<<10)|(mant>>13);
    uint32_t rem=mant&0x1fffU;
    if (rem>0x1000U || (rem==0x1000U && (half&1))) half++;
    return sign|half;
}
static float fp16_bits_to_fp32(uint16_t h) {
    uint32_t sign=(h&0x8000U)<<16;
    uint32_t exp=(h>>10)&0x1f;
    uint32_t mant=h&0x3ffU;
    uint32_t out;
    if (exp==0) {
        if (!mant) out=sign;
        else {
            exp=1;
            while (!(mant&0x400U)) { mant<<=1; exp--; }
            mant &= 0x3ffU;
            out=sign|((exp+127-15)<<23)|(mant<<13);
        }
    } else if (exp==31) out=sign|0x7f800000U|(mant<<13);
    else out=sign|((exp+127-15)<<23)|(mant<<13);
    float f; memcpy(&f,&out,4); return f;
}

typedef struct { uint16_t d; uint8_t qs[16]; } block_q2_0;
typedef struct { uint16_t d; uint8_t qs[22]; } block_vq3_64;

void quantize_q2(const float *x, block_q2_0 *y, int k) {
 int nb=k/QK;
 for(int i=0;i<nb;i++){
  float amax=0.0f;
  for(int j=0;j<QK;j++){float a=fabsf(x[i*QK+j]); if(a>amax)amax=a;}
  float d=amax; float id=d>0.0f?1.0f/d:0.0f;
  y[i].d=fp32_to_fp16_bits(d);
  memset(y[i].qs,0,QK/4);
  for(int j=0;j<QK;j++){
   float w=x[i*QK+j];
   int q=(int)roundf(w*id)+1;
   if(q<0)q=0;if(q>3)q=3;
   y[i].qs[j/4]|=((uint8_t)q)<<((j%4)*2);
  }
 }
}
void dequant_q2(const block_q2_0 *x,float*y,int k){
 int nb=k/QK;
 for(int i=0;i<nb;i++){
  float d=fp16_bits_to_fp32(x[i].d);
  for(int j=0;j<QK;j++){
   int q=(x[i].qs[j/4]>>((j%4)*2))&3;
   y[i*QK+j]=(q-1)*d;
  }
 }
}

void quantize_vq3(const float * x, block_vq3_64 * y, int64_t k) {
    const int64_t nb = k / QK;
    float cb_q[128][3];
    float cb_c2[128][3];
    for (int c = 0; c < 128; ++c) for (int j = 0; j < 3; ++j) {
        const float v = (float)ggml_vq3_cb[c][j] * GGML_VQ3_G;
        cb_q[c][j] = v; cb_c2[c][j] = v*v;
    }
    for (int64_t b = 0; b < nb; ++b) {
        const float * xb = x + b * 64;
        float sub_amax[8]; float blk_amax = 0.0f;
        for (int s = 0; s < 8; ++s) {
            float amax = 0.0f;
            for (int j = 0; j < 8; ++j) { const float av = fabsf(xb[s*8+j]); if(av>amax)amax=av; }
            sub_amax[s] = amax * 0.88f;
            if (sub_amax[s] > blk_amax) blk_amax = sub_amax[s];
        }
        const uint16_t d_h = (blk_amax > 0.0f) ? fp32_to_fp16_bits(blk_amax/9.0f) : 0;
        const float d = fp16_bits_to_fp32(d_h);
        if (d <= 1e-30f) { y[b].d=0; memset(y[b].qs,0,22); continue; }
        float m[8];
        for(int s=0;s<8;s++){ float mr=roundf(sub_amax[s]/d); if(mr<2)mr=2;if(mr>9)mr=9;m[s]=mr; }
        uint8_t idx22[22]; float w_rec[64];
        for(int iter=0;iter<3;iter++){
            float eff_s[64];
            for(int s=0;s<8;s++){const float es=d*m[s];for(int j=0;j<8;j++)eff_s[s*8+j]=es;}
            for(int j=0;j<20;j++){
                const float w0=xb[j],s0=eff_s[j],s02=s0*s0,ws0=w0*s0;
                const float w1=xb[j+22],s1=eff_s[j+22],s12=s1*s1,ws1=w1*s1;
                const float w2=xb[j+44],s2=eff_s[j+44],s22=s2*s2,ws2=w2*s2;
                float best_d=1e30f;int best_c=0;
                for(int c=0;c<128;c++){
                    const float dist=(s02*cb_c2[c][0]+s12*cb_c2[c][1]+s22*cb_c2[c][2])-2.0f*(ws0*cb_q[c][0]+ws1*cb_q[c][1]+ws2*cb_q[c][2]);
                    if(dist<best_d){best_d=dist;best_c=c;}
                }
                idx22[j]=(uint8_t)best_c;w_rec[j]=cb_q[best_c][0];w_rec[j+22]=cb_q[best_c][1];w_rec[j+44]=cb_q[best_c][2];
            }
            const int s7_u3=((int)roundf(m[7]-2.0f))&0x7;
            for(int u=0;u<2;u++){
                const int j=20+u;const int bit_half=(s7_u3>>(u+1))&1;
                const int c_start=bit_half?64:0;const int c_end=bit_half?128:64;
                const float w0=xb[j],s0=eff_s[j],s02=s0*s0,ws0=w0*s0;
                const float w1=xb[j+22],s1=eff_s[j+22],s12=s1*s1,ws1=w1*s1;
                float best_d=1e30f;int best_c=c_start;
                for(int c=c_start;c<c_end;c++){
                    const float dist=(s02*cb_c2[c][0]+s12*cb_c2[c][1])-2.0f*(ws0*cb_q[c][0]+ws1*cb_q[c][1]);
                    if(dist<best_d){best_d=dist;best_c=c;}
                }
                idx22[j]=(uint8_t)best_c;w_rec[j]=cb_q[best_c][0];w_rec[j+22]=cb_q[best_c][1];
            }
            if(iter<2){
                for(int s=0;s<8;s++){
                    float wq=0,qq=0;
                    for(int j=0;j<8;j++){const float wv=xb[s*8+j];const float qv=w_rec[s*8+j];wq+=wv*qv;qq+=qv*qv;}
                    if(qq>0){float mo=roundf(wq/fmaxf(d*qq,1e-30f));if(mo<2)mo=2;if(mo>9)mo=9;m[s]=mo;}
                }
            }
        }
        uint32_t s24=0;
        for(int s=0;s<8;s++){const uint32_t sv=((uint32_t)roundf(m[s]-2.0f))&0x7U;s24|=(sv<<(3*s));}
        y[b].d=d_h;
        for(int k_i=0;k_i<22;k_i++){const uint8_t msb=(uint8_t)((s24>>k_i)&1U);y[b].qs[k_i]=(uint8_t)((idx22[k_i]&0x7FU)|(msb<<7));}
    }
}

void dequant_vq3(const block_vq3_64 *x,float*y,int64_t k){
 const int64_t nb=k/QK;
 for(int64_t b=0;b<nb;b++){
  const float d=fp16_bits_to_fp32(x[b].d)*GGML_VQ3_G;
  uint32_t s24=0;
  for(int j=0;j<22;j++) if(x[b].qs[j]&0x80U)s24|=(1U<<j);
  s24|=(((uint32_t)(x[b].qs[20]>>6)&1U)<<22);
  s24|=(((uint32_t)(x[b].qs[21]>>6)&1U)<<23);
  float eff_s[64];
  for(int s=0;s<8;s++){const float ms=(float)(((s24>>(3*s))&0x7U)+2U);for(int j=0;j<8;j++)eff_s[s*8+j]=d*ms;}
  float *yb=y+b*64;
  for(int j=0;j<20;j++){const int c=x[b].qs[j]&0x7F;yb[j]=(float)ggml_vq3_cb[c][0]*eff_s[j];yb[j+22]=(float)ggml_vq3_cb[c][1]*eff_s[j+22];yb[j+44]=(float)ggml_vq3_cb[c][2]*eff_s[j+44];}
  for(int j=20;j<22;j++){const int c=x[b].qs[j]&0x7F;yb[j]=(float)ggml_vq3_cb[c][0]*eff_s[j];yb[j+22]=(float)ggml_vq3_cb[c][1]*eff_s[j+22];}
 }
}

int main(int argc,char**argv){
 if(argc<4)return 2;
 int rows=atoi(argv[3]);
 FILE*f=fopen(argv[1],"rb");float*x=malloc((size_t)rows*128*4);fread(x,4,(size_t)rows*128,f);fclose(f);
 FILE*o=fopen(argv[2],"wb");
 for(int r=0;r<rows;r++){
  block_q2_0 q2[2];float dq2[128];quantize_q2(x+r*128,q2,128);dequant_q2(q2,dq2,128);
  fwrite(q2,1,sizeof(q2),o);fwrite(dq2,4,128,o);
  block_vq3_64 vq[2];float dvq[128];quantize_vq3(x+r*128,vq,128);dequant_vq3(vq,dvq,128);
  fwrite(vq,1,sizeof(vq),o);fwrite(dvq,4,128,o);
 }
 fclose(o);return 0;
}
