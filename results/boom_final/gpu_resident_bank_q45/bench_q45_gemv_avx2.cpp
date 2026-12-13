#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

constexpr int GROUP=32, PACK_BYTES=16, GROUP_BYTES=18;
static uint16_t f32_to_f16(float x){uint32_t b;memcpy(&b,&x,4);uint32_t sign=(b>>16)&0x8000;int e=(int)((b>>23)&255)-127+15;uint32_t f=b&0x7fffff;if(e<=0)return sign;if(e>=31)return sign|0x7c00;return sign|(e<<10)|(f>>13);}
static float f16_to_f32(uint16_t h){uint32_t sign=(h&0x8000u)<<16,e=(h>>10)&31,f=h&1023,bits;if(e==0){if(!f)bits=sign;else{e=1;while(!(f&1024)){f<<=1;e--;}f&=1023;bits=sign|((e+112)<<23)|(f<<13);}}else if(e==31)bits=sign|0x7f800000|(f<<13);else bits=sign|((e+112)<<23)|(f<<13);float x;memcpy(&x,&bits,4);return x;}
static inline float hsum8(__m256 v){__m128 lo=_mm256_castps256_ps128(v),hi=_mm256_extractf128_ps(v,1);__m128 s=_mm_add_ps(lo,hi);s=_mm_add_ps(s,_mm_movehl_ps(s,s));s=_mm_add_ss(s,_mm_movehdup_ps(s));return _mm_cvtss_f32(s);}
static inline void gemv_row_avx2(const unsigned char*rowp,const float*x,float*out,int nin,int batch){
    const int groups=nin/GROUP;
    const unsigned char*nibs=rowp,*scales=rowp+groups*PACK_BYTES;
    __m256 accv[4][4];
    for(int b=0;b<4;b++)for(int j=0;j<4;j++)accv[b][j]=_mm256_setzero_ps();
    const __m128i mask=_mm_set1_epi8(0x0f),eight=_mm_set1_epi8(8);
    for(int g=0;g<groups;g++){
        __m128i packed=_mm_loadu_si128((const __m128i*)(nibs+g*PACK_BYTES));
        __m128i lo=_mm_and_si128(packed,mask);
        __m128i hi=_mm_and_si128(_mm_srli_epi16(packed,4),mask);
        __m128i q01=_mm_sub_epi8(_mm_unpacklo_epi8(lo,hi),eight);
        __m128i q23=_mm_sub_epi8(_mm_unpackhi_epi8(lo,hi),eight);
        uint16_t hs;memcpy(&hs,scales+g*2,2);float scale=f16_to_f32(hs);
        __m256 sv=_mm256_set1_ps(scale);
        __m128i qs[4]={q01,_mm_srli_si128(q01,8),q23,_mm_srli_si128(q23,8)};
        for(int b=0;b<batch;b++){
            const float*xb=x+(size_t)b*nin+g*GROUP;
            for(int j=0;j<4;j++){
                __m256 qf=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qs[j]));
                __m256 xv=_mm256_loadu_ps(xb+j*8);
                accv[b][j]=_mm256_fmadd_ps(_mm256_mul_ps(qf,xv),sv,accv[b][j]);
            }
        }
    }
    for(int b=0;b<batch;b++){
        float sum=0;for(int j=0;j<4;j++)sum+=hsum8(accv[b][j]);out[b]=sum;
    }
}
int main(int argc,char**argv){
    if(argc<7){fprintf(stderr,"usage: %s nin nout batch reps iters threads\n",argv[0]);return 2;}
    int nin=atoi(argv[1]),nout=atoi(argv[2]),batch=atoi(argv[3]),reps=atoi(argv[4]),iters=atoi(argv[5]),threads=atoi(argv[6]);
    const int groups=nin/GROUP;const size_t rb=(size_t)groups*GROUP_BYTES,qmat=rb*nout,qtotal=qmat*reps,xn=(size_t)nin*batch;
    std::vector<unsigned char> w(qtotal);std::vector<float>x(xn),wr((size_t)nin*nout),y((size_t)reps*nout*batch);
    std::mt19937 rng(1234);std::uniform_real_distribution<float>d(-1,1);for(float&v:x)v=d(rng);for(float&v:wr)v=d(rng)*0.2f;
    for(int m=0;m<reps;m++)for(int r=0;r<nout;r++){
        unsigned char*rowp=w.data()+(size_t)m*qmat+(size_t)r*rb;unsigned char*nibs=rowp,*scales=rowp+groups*PACK_BYTES;
        for(int g=0;g<groups;g++){
            float mx=0;for(int i=0;i<GROUP;i++)mx=std::max(mx,std::fabs(wr[(size_t)r*nin+g*GROUP+i]));float sc=mx/7;if(sc==0)sc=1e-6f;uint16_t h=f32_to_f16(sc);memcpy(scales+g*2,&h,2);
            for(int i=0;i<GROUP/2;i++){int idx=g*GROUP+2*i;int q0=std::max(0,std::min(15,(int)lrintf(wr[(size_t)r*nin+idx]/sc)+8)),q1=std::max(0,std::min(15,(int)lrintf(wr[(size_t)r*nin+idx+1]/sc)+8));nibs[g*PACK_BYTES+i]=(unsigned char)(q0|(q1<<4));}
        }
    }
    omp_set_num_threads(threads);
    auto run=[&](){
      #pragma omp parallel for schedule(static)
      for(int m=0;m<reps;m++)for(int r=0;r<nout;r++)gemv_row_avx2(w.data()+(size_t)m*qmat+(size_t)r*rb,x.data(),y.data()+((size_t)m*nout+r)*batch,nin,batch);
    };
    run();double best=1e100,total=0;
    for(int round=0;round<3;round++){auto t0=std::chrono::steady_clock::now();for(int it=0;it<iters;it++)run();auto t1=std::chrono::steady_clock::now();double s=std::chrono::duration<double>(t1-t0).count()/iters;best=std::min(best,s);total+=s;}
    double ref=0;{unsigned char*rowp=w.data();unsigned char*nibs=rowp,*scales=rowp+groups*PACK_BYTES;for(int g=0;g<groups;g++){uint16_t hs;memcpy(&hs,scales+g*2,2);float sc=f16_to_f32(hs);for(int i=0;i<GROUP/2;i++){unsigned char bytev=nibs[g*PACK_BYTES+i];int idx=g*GROUP+2*i;ref+=((int)(bytev&15)-8)*sc*x[idx]+((int)(bytev>>4)-8)*sc*x[idx+1];}}}
    double abserr=std::fabs(ref-y[0]),bytes=(double)qtotal,flops=2.0*nin*nout*(double)batch*reps;
    printf("{\"kernel\":\"q45_group32_avx2_fp32\",\"input\":%d,\"output\":%d,\"batch\":%d,\"reps\":%d,\"threads\":%d,\"seconds_best_per_scan\":%.9f,\"seconds_mean_per_scan\":%.9f,\"us_per_matrix\":%.3f,\"effective_packed_gbps\":%.3f,\"gflops\":%.3f,\"row0_abs_err\":%.6g,\"weight_bytes_per_matrix\":%zu}\n",nin,nout,batch,reps,threads,best,total/3,best*1e6/reps,bytes/best/1e9,flops/best/1e9,abserr,qmat);
    return 0;
}
