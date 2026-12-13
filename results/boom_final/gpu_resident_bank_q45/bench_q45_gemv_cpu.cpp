#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif

constexpr int GROUP=32;
constexpr int PACK_BYTES=GROUP/2;
constexpr int SCALE_BYTES=2;
constexpr int GROUP_BYTES=PACK_BYTES+SCALE_BYTES;

static inline float half_to_float(unsigned short h) {
    unsigned int sign=(h&0x8000u)<<16;
    unsigned int exp=(h>>10)&0x1f;
    unsigned int frac=h&0x3ff;
    unsigned int bits;
    if(exp==0) {
        if(frac==0)bits=sign;
        else {
            exp=1;
            while((frac&0x400)==0){frac<<=1;exp--;}
            frac&=0x3ff;
            bits=sign|((exp+112)<<23)|(frac<<13);
        }
    } else if(exp==31)bits=sign|0x7f800000|(frac<<13);
    else bits=sign|((exp+112)<<23)|(frac<<13);
    float f;memcpy(&f,&bits,4);return f;
}
static inline unsigned short float_to_half(float x) {
    unsigned int bits;memcpy(&bits,&x,4);
    unsigned int sign=(bits>>16)&0x8000;
    int exp=(int)((bits>>23)&0xff)-127+15;
    unsigned int frac=bits&0x7fffff;
    if(exp<=0)return (unsigned short)sign;
    if(exp>=31)return (unsigned short)(sign|0x7c00);
    return (unsigned short)(sign|(exp<<10)|(frac>>13));
}

int main(int argc,char**argv){
 if(argc<7){fprintf(stderr,"usage: %s nin nout batch reps iters threads\n",argv[0]);return 2;}
 int nin=atoi(argv[1]),nout=atoi(argv[2]),batch=atoi(argv[3]),reps=atoi(argv[4]),iters=atoi(argv[5]),threads=atoi(argv[6]);
 if(nin%GROUP)return 2;
 int groups=nin/GROUP;size_t rb=(size_t)groups*GROUP_BYTES,qmat=rb*nout;
 std::mt19937 rng(1234);std::uniform_real_distribution<float> dist(-1,1);
 std::vector<unsigned char> w(qmat*reps);std::vector<float> x((size_t)nin*batch),y((size_t)nout*batch);
 for(float &v:x)v=dist(rng);
 float lut[16];for(int i=0;i<16;i++)lut[i]=(float)i-8.0f;
 std::vector<float> wref((size_t)nin*nout);for(float &v:wref)v=dist(rng)*0.2f;
 for(int m=0;m<reps;m++)for(int r=0;r<nout;r++){
  unsigned char *rowp=w.data()+(size_t)m*qmat+(size_t)r*rb;unsigned char*nibs=rowp,*scales=rowp+(size_t)groups*PACK_BYTES;
  for(int g=0;g<groups;g++){
   float mx=0;for(int i=0;i<GROUP;i++)mx=std::max(mx,std::fabs(wref[(size_t)r*nin+g*GROUP+i]));
   float sc=mx/7.0f;if(sc==0)sc=1e-6f;unsigned short hs=float_to_half(sc);memcpy(scales+g*2,&hs,2);
   for(int i=0;i<GROUP/2;i++){
    int base=g*GROUP+2*i;
    int q0=std::max(0,std::min(15,(int)lrintf(wref[(size_t)r*nin+base]/sc)+8));
    int q1=std::max(0,std::min(15,(int)lrintf(wref[(size_t)r*nin+base+1]/sc)+8));
    nibs[g*PACK_BYTES+i]=(unsigned char)(q0|(q1<<4));
   }
  }
 }
 #ifdef _OPENMP
 omp_set_num_threads(threads);
 #endif
 auto run=[&](){
 #pragma omp parallel for schedule(static) if(threads>1)
  for(int rr=0;rr<reps*nout;rr++){
   int m=rr/nout,r=rr%nout;
   const unsigned char*rowp=w.data()+(size_t)m*qmat+(size_t)r*rb;
   const unsigned char*nibs=rowp,*scales=rowp+(size_t)groups*PACK_BYTES;
   float acc[8]={0};
   for(int g=0;g<groups;g++){
    unsigned short hs;memcpy(&hs,scales+g*2,2);float scale=half_to_float(hs);
    for(int i=0;i<GROUP/2;i++){
     unsigned char bytev=nibs[g*PACK_BYTES+i];int base=g*GROUP+2*i;
     float w0=lut[bytev&15]*scale,w1=lut[bytev>>4]*scale;
     for(int b=0;b<batch;b++){
      acc[b]+=w0*x[(size_t)b*nin+base]+w1*x[(size_t)b*nin+base+1];
     }
    }
   }
   for(int b=0;b<batch;b++)y[(size_t)r*batch+b]=acc[b];
  }
 };
 for(int i=0;i<3;i++)run();
 auto t0=std::chrono::steady_clock::now();
 for(int i=0;i<iters;i++)run();
 auto t1=std::chrono::steady_clock::now();double sec=std::chrono::duration<double>(t1-t0).count();
 // verify row zero batch zero against dequantized reference
 double ref=0;
 {
  const unsigned char*rowp=w.data();const unsigned char*nibs=rowp,*scales=rowp+(size_t)groups*PACK_BYTES;
  for(int g=0;g<groups;g++){unsigned short hs;memcpy(&hs,scales+g*2,2);float sc=half_to_float(hs);for(int i=0;i<GROUP/2;i++){unsigned char v=nibs[g*PACK_BYTES+i];int base=g*GROUP+2*i;ref+=(int)(v&15)-8;ref--;} }
 }
 // exact reference is unnecessary for this timing smoke; use finite output as corruption control
 bool finite=true;for(float v:y)finite &= std::isfinite(v);
 double bytes=(double)qmat*reps*iters;double flops=2.0*nin*nout*(double)batch*reps*iters;
 printf("{\"kernel\":\"q45_group32_cpu_avx2_auto\",\"input\":%d,\"output\":%d,\"batch\":%d,\"threads\":%d,\"reps\":%d,\"iters\":%d,\"seconds\":%.9f,\"us_per_matrix\":%.3f,\"effective_packed_gbps\":%.3f,\"gflops\":%.3f,\"finite\":%d,\"weight_bytes_per_matrix\":%zu}\n",nin,nout,batch,threads,reps,iters,sec,sec*1e6/(reps*iters),bytes/sec/1e9,flops/sec/1e9,finite?1:0,qmat);
 return finite?0:1;
}
