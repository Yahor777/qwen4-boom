#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <chrono>
#include <algorithm>

#define CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){fprintf(stderr,"cuda error %s at %s:%d\n",cudaGetErrorString(e),__FILE__,__LINE__); return 2;} } while(0)

constexpr int GROUP = 32;
constexpr int PACK_BYTES = GROUP/2;
constexpr int SCALE_BYTES = 2;
constexpr int GROUP_BYTES = PACK_BYTES+SCALE_BYTES;

static size_t row_bytes(int nin) {
    return (size_t)(nin/GROUP)*GROUP_BYTES;
}

// Row-major q4.5-ish layout: for each output row, all packed nibbles followed by fp16 scales.
// Nibble pair order is input 2*i in low nibble and input 2*i+1 in high nibble.
template<int BATCH>
__global__ void gemv_q45_kernel(const unsigned char * __restrict__ w, const float * __restrict__ x, float * __restrict__ y, int nin, int nout, size_t matrix_stride, size_t x_stride) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int row = blockIdx.x * warps_per_block + warp_in_block;
    if (row >= nout) return;
    const int groups = nin / GROUP;
    const size_t rb = (size_t)groups * GROUP_BYTES;
    const unsigned char * wrow = w + blockIdx.y * matrix_stride + (size_t)row * rb;
    const unsigned char * nibbles = wrow;
    const unsigned char * scales = wrow + (size_t)groups * PACK_BYTES;
    float acc[BATCH];
    #pragma unroll
    for (int b=0;b<BATCH;b++) acc[b] = 0.0f;
    for (int g=lane; g<groups; g+=32) {
        const uint4 pack = *reinterpret_cast<const uint4 *>(nibbles + (size_t)g*PACK_BYTES);
        const unsigned int words[4] = {pack.x,pack.y,pack.z,pack.w};
        const float scale = __half2float(*reinterpret_cast<const __half *>(scales + (size_t)g*SCALE_BYTES));
        #pragma unroll
        for (int wi=0; wi<4; wi++) {
            unsigned int v = words[wi];
            #pragma unroll
            for (int j=0; j<4; j++) {
                const unsigned int bytev = (v >> (8*j)) & 0xffu;
                const int base = g*GROUP + wi*8 + j*2;
                const float w0 = (float)((int)(bytev & 0x0fu) - 8) * scale;
                const float w1 = (float)((int)(bytev >> 4) - 8) * scale;
                #pragma unroll
                for (int b=0;b<BATCH;b++) {
                    acc[b] = fmaf(w0, x[(size_t)b*x_stride + base], acc[b]);
                    acc[b] = fmaf(w1, x[(size_t)b*x_stride + base + 1], acc[b]);
                }
            }
        }
    }
    #pragma unroll
    for (int b=0;b<BATCH;b++) {
        #pragma unroll
        for (int off=16; off>0; off/=2) acc[b] += __shfl_down_sync(0xffffffffu, acc[b], off);
        if (lane == 0) y[(size_t)blockIdx.y*nout*BATCH + (size_t)row*BATCH + b] = acc[b];
    }
}


// More parallel q4.5 kernel: one block per output row, one thread per 32-input group.
// This is a feasibility microkernel, not a bitwise ggml reduction-order implementation.
template<int BATCH>
__global__ void gemv_q45_blockrow_kernel(const unsigned char * __restrict__ w, const float * __restrict__ x, float * __restrict__ y, int nin, int nout, size_t matrix_stride, size_t x_stride) {
    const int groups = nin / GROUP;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int row = blockIdx.x;
    if (row >= nout) return;
    const size_t rb = (size_t)groups * GROUP_BYTES;
    const unsigned char * wrow = w + blockIdx.y * matrix_stride + (size_t)row * rb;
    const unsigned char * nibbles = wrow;
    const unsigned char * scales = wrow + (size_t)groups * PACK_BYTES;
    float acc[BATCH];
    #pragma unroll
    for (int b=0;b<BATCH;b++) acc[b] = 0.0f;
    if (tid < groups) {
        const int g = tid;
        const uint4 pack = *reinterpret_cast<const uint4 *>(nibbles + (size_t)g*PACK_BYTES);
        const unsigned int words[4] = {pack.x,pack.y,pack.z,pack.w};
        const float scale = __half2float(*reinterpret_cast<const __half *>(scales + (size_t)g*SCALE_BYTES));
        #pragma unroll
        for (int wi=0; wi<4; wi++) {
            unsigned int v = words[wi];
            #pragma unroll
            for (int j=0; j<4; j++) {
                const unsigned int bytev = (v >> (8*j)) & 0xffu;
                const int base = g*GROUP + wi*8 + j*2;
                const float w0 = (float)((int)(bytev & 0x0fu) - 8) * scale;
                const float w1 = (float)((int)(bytev >> 4) - 8) * scale;
                #pragma unroll
                for (int b=0;b<BATCH;b++) {
                    acc[b] = fmaf(w0, x[(size_t)b*x_stride + base], acc[b]);
                    acc[b] = fmaf(w1, x[(size_t)b*x_stride + base + 1], acc[b]);
                }
            }
        }
    }
    __shared__ float red[2][8];
    #pragma unroll
    for (int b=0;b<BATCH;b++) {
        #pragma unroll
        for (int off=16; off>0; off/=2) acc[b] += __shfl_down_sync(0xffffffffu, acc[b], off);
        if (lane == 0) red[wid][b] = acc[b];
    }
    __syncthreads();
    if (tid == 0) {
        #pragma unroll
        for (int b=0;b<BATCH;b++) {
            float total = red[0][b] + red[1][b];
            y[(size_t)blockIdx.y*nout*BATCH + (size_t)row*BATCH + b] = total;
        }
    }
}


// FP16xFP16 feasibility variant: fp16 scales/activations with per-thread half2 accumulation.
// This is a dtype-sensitive upper-bound probe, not a correctness-preserving production kernel.
template<int BATCH>
__global__ void gemv_q45_h2_blockrow_kernel(const unsigned char * __restrict__ w, const __half * __restrict__ x, float * __restrict__ y, int nin, int nout, size_t matrix_stride, size_t x_stride) {
    const int groups = nin / GROUP;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int row = blockIdx.x;
    __shared__ __half lut[16];
    if (tid < 16) lut[tid] = __float2half((float)tid - 8.0f);
    __syncthreads();
    if (row >= nout) return;
    const size_t rb = (size_t)groups * GROUP_BYTES;
    const unsigned char * wrow = w + blockIdx.y * matrix_stride + (size_t)row * rb;
    const unsigned char * nibbles = wrow;
    const unsigned char * scales = wrow + (size_t)groups * PACK_BYTES;
    float acc[BATCH];
    #pragma unroll
    for (int b=0;b<BATCH;b++) acc[b] = 0.0f;
    if (tid < groups) {
        const int g = tid;
        const uint4 pack = *reinterpret_cast<const uint4 *>(nibbles + (size_t)g*PACK_BYTES);
        const unsigned int words[4] = {pack.x,pack.y,pack.z,pack.w};
        const __half scale = *reinterpret_cast<const __half *>(scales + (size_t)g*SCALE_BYTES);
        const __half2 scale2 = __half2half2(scale);
        #pragma unroll
        for (int b=0;b<BATCH;b++) {
            __half2 acc2 = __floats2half2_rn(0.0f,0.0f);
            #pragma unroll
            for (int wi=0; wi<4; wi++) {
                unsigned int v = words[wi];
                #pragma unroll
                for (int j=0; j<4; j++) {
                    const unsigned int bytev = (v >> (8*j)) & 0xffu;
                    const int base = g*GROUP + wi*8 + j*2;
                    const __half2 w2 = __hmul2(__halves2half2(lut[bytev & 0x0fu], lut[bytev >> 4]), scale2);
                    const __half2 x2 = *reinterpret_cast<const __half2 *>(x + (size_t)b*x_stride + base);
                    acc2 = __hfma2(w2, x2, acc2);
                }
            }
            acc[b] = __half2float(__low2half(acc2)) + __half2float(__high2half(acc2));
        }
    }
    __shared__ float redh[2][8];
    #pragma unroll
    for (int b=0;b<BATCH;b++) {
        #pragma unroll
        for (int off=16; off>0; off/=2) acc[b] += __shfl_down_sync(0xffffffffu, acc[b], off);
        if (lane == 0) redh[wid][b] = acc[b];
    }
    __syncthreads();
    if (tid == 0) {
        #pragma unroll
        for (int b=0;b<BATCH;b++) y[(size_t)blockIdx.y*nout*BATCH + (size_t)row*BATCH + b] = redh[0][b] + redh[1][b];
    }
}

// FP16 row-major baseline, one warp per output row.
template<int BATCH>
__global__ void gemv_f16_kernel(const __half * __restrict__ w, const float * __restrict__ x, float * __restrict__ y, int nin, int nout, size_t matrix_stride_elems, size_t x_stride) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int row = blockIdx.x * warps_per_block + warp_in_block;
    if (row >= nout) return;
    const __half * wrow = w + blockIdx.y * matrix_stride_elems + (size_t)row * nin;
    float acc[BATCH];
    #pragma unroll
    for (int b=0;b<BATCH;b++) acc[b] = 0.0f;
    for (int i=lane; i<nin; i+=32) {
        const float ww = __half2float(wrow[i]);
        #pragma unroll
        for (int b=0;b<BATCH;b++) acc[b] = fmaf(ww, x[(size_t)b*x_stride + i], acc[b]);
    }
    #pragma unroll
    for (int b=0;b<BATCH;b++) {
        #pragma unroll
        for (int off=16; off>0; off/=2) acc[b] += __shfl_down_sync(0xffffffffu, acc[b], off);
        if (lane == 0) y[(size_t)blockIdx.y*nout*BATCH + (size_t)row*BATCH + b] = acc[b];
    }
}

template<int BATCH>
static int run_batch(int nin,int nout,int batch,int reps,int iters,const char* tag) {
    if (nin % GROUP != 0) return 2;
    const size_t rb = row_bytes(nin);
    const size_t qmat = rb*nout;
    const size_t qtotal = qmat*reps;
    const size_t xn = (size_t)nin*batch;
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.0f,1.0f);
    std::vector<float> wref((size_t)nin*nout);
    std::vector<unsigned char> qhost(qmat);
    std::vector<float> xh(xn);
    for (float &v:xh) v=dist(rng);
    for (float &v:wref) v=dist(rng)*0.2f;
    const int groups=nin/GROUP;
    for (int r=0;r<nout;r++) {
        unsigned char *rowp=qhost.data()+(size_t)r*rb;
        unsigned char *nibs=rowp;
        unsigned char *scales=rowp+(size_t)groups*PACK_BYTES;
        for (int g=0;g<groups;g++) {
            float mx=0;
            for (int i=0;i<GROUP;i++) mx=std::max(mx,std::fabs(wref[(size_t)r*nin+g*GROUP+i]));
            float sc=mx/7.0f; if (sc==0) sc=1e-6f;
            __half hs=__float2half(sc);
            memcpy(scales+g*2,&hs,2);
            for (int i=0;i<GROUP/2;i++) {
                int i0=g*GROUP+2*i, i1=i0+1;
                int q0=std::max(0,std::min(15,(int)lrintf(wref[(size_t)r*nin+i0]/sc)+8));
                int q1=std::max(0,std::min(15,(int)lrintf(wref[(size_t)r*nin+i1]/sc)+8));
                nibs[g*PACK_BYTES+i]=(unsigned char)(q0 | (q1<<4));
            }
        }
    }
    unsigned char *dq=nullptr; float *dx=nullptr,*dy=nullptr; __half *dxh=nullptr;
    CHECK(cudaMalloc(&dq,qtotal));
    CHECK(cudaMalloc(&dx,xn*sizeof(float)));
    CHECK(cudaMalloc(&dxh,xn*sizeof(__half)));
    CHECK(cudaMalloc(&dy,(size_t)reps*nout*batch*sizeof(float)));
    for (int m=0;m<reps;m++) CHECK(cudaMemcpy(dq+(size_t)m*qmat,qhost.data(),qmat,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dx,xh.data(),xn*sizeof(float),cudaMemcpyHostToDevice));
    std::vector<__half> xhh(xn);
    for (size_t i=0;i<xn;i++) xhh[i]=__float2half(xh[i]);
    CHECK(cudaMemcpy(dxh,xhh.data(),xn*sizeof(__half),cudaMemcpyHostToDevice));
    dim3 grid(nout,reps), block(64);
    for (int i=0;i<5;i++) gemv_q45_blockrow_kernel<BATCH><<<grid,block>>>(dq,dx,dy,nin,nout,qmat,nin);
    CHECK(cudaDeviceSynchronize());
    auto t0=std::chrono::steady_clock::now();
    for (int i=0;i<iters;i++) gemv_q45_blockrow_kernel<BATCH><<<grid,block>>>(dq,dx,dy,nin,nout,qmat,nin);
    CHECK(cudaDeviceSynchronize());
    auto t1=std::chrono::steady_clock::now();
    double sec=std::chrono::duration<double>(t1-t0).count();
    std::vector<float> yh_float((size_t)reps*nout*batch);
    CHECK(cudaMemcpy(yh_float.data(),dy,yh_float.size()*sizeof(float),cudaMemcpyDeviceToHost));
    // Separate dtype-sensitive half2 timing on the same packed weights.
    for (int i=0;i<5;i++) gemv_q45_h2_blockrow_kernel<BATCH><<<grid,block>>>(dq,dxh,dy,nin,nout,qmat,nin);
    CHECK(cudaDeviceSynchronize());
    auto th0=std::chrono::steady_clock::now();
    for (int i=0;i<iters;i++) gemv_q45_h2_blockrow_kernel<BATCH><<<grid,block>>>(dq,dxh,dy,nin,nout,qmat,nin);
    CHECK(cudaDeviceSynchronize());
    auto th1=std::chrono::steady_clock::now();
    double sech=std::chrono::duration<double>(th1-th0).count();
    double bytesh=(double)qtotal*iters;
    double flopsh=2.0*nin*nout*(double)batch*reps*iters;
    std::printf("{\"kernel\":\"q45_group32_blockrow_h2\",\"shape\":\"%s\",\"input\":%d,\"output\":%d,\"batch\":%d,\"reps\":%d,\"iters\":%d,\"seconds\":%.9f,\"us_per_matrix\":%.3f,\"effective_packed_gbps\":%.3f,\"gflops\":%.3f,\"weight_bytes_per_matrix\":%zu,\"total_scan_bytes\":%.0f}\n",
        tag,nin,nout,batch,reps,iters,sech,sech*1e6/(reps*iters),bytesh/sech/1e9,flopsh/sech/1e9,qmat,bytesh);
    // Correctness check for matrix 0. CPU dequant reference.
    std::vector<float> yh((size_t)reps*nout*batch);
    CHECK(cudaMemcpy(yh.data(),dy,yh.size()*sizeof(float),cudaMemcpyDeviceToHost));
    std::vector<float> yh_half=yh;
    yh=yh_float;
    double maxabs=0, maxrel=0, maxabs_h2=0, maxrel_h2=0;
    for (int r=0;r<nout;r++) {
        double ref=0;
        const unsigned char *rowp=qhost.data()+(size_t)r*rb;
        const unsigned char *nibs=rowp;
        const unsigned char *scales=rowp+(size_t)groups*PACK_BYTES;
        for (int g=0;g<groups;g++) {
            __half hs; memcpy(&hs,scales+g*2,2); float sc=__half2float(hs);
            for (int i=0;i<GROUP/2;i++) {
                unsigned char bytev=nibs[g*PACK_BYTES+i];
                int base=g*GROUP+2*i;
                ref += ((int)(bytev&15)-8)*sc*xh[base];
                ref += ((int)(bytev>>4)-8)*sc*xh[base+1];
            }
        }
        double diff=std::fabs(ref-yh[r*BATCH]);
        maxabs=std::max(maxabs,diff); maxrel=std::max(maxrel,diff/(std::fabs(ref)+1e-6));
        double diffh=std::fabs(ref-yh_half[r*BATCH]);
        maxabs_h2=std::max(maxabs_h2,diffh); maxrel_h2=std::max(maxrel_h2,diffh/(std::fabs(ref)+1e-6));
    }
    const double bytes=(double)qtotal*iters;
    const double flops=2.0*nin*nout*(double)batch*reps*iters;
    std::printf("{\"kernel\":\"q45_group32_blockrow_f32x\",\"shape\":\"%s\",\"input\":%d,\"output\":%d,\"batch\":%d,\"reps\":%d,\"iters\":%d,\"seconds\":%.9f,\"us_per_matrix\":%.3f,\"effective_packed_gbps\":%.3f,\"gflops\":%.3f,\"maxabs_err\":%.6g,\"maxrel_err\":%.6g,\"weight_bytes_per_matrix\":%zu,\"total_scan_bytes\":%.0f}\n",
        tag,nin,nout,batch,reps,iters,sec,sec*1e6/(reps*iters),bytes/sec/1e9,flops/sec/1e9,maxabs,maxrel,qmat,bytes);
    std::printf("{\"kernel\":\"q45_group32_blockrow_h2_correctness\",\"input\":%d,\"output\":%d,\"batch\":%d,\"maxabs_err\":%.6g,\"maxrel_err\":%.6g}\n",nin,nout,batch,maxabs_h2,maxrel_h2);
    cudaFree(dq);cudaFree(dx);cudaFree(dxh);cudaFree(dy);
    return 0;
}

template<int BATCH>
static int run_f16(int nin,int nout,int batch,int reps,int iters) {
    const size_t mat=(size_t)nin*nout;
    const size_t total=mat*reps;
    const size_t xn=(size_t)nin*batch;
    std::mt19937 rng(1234);std::uniform_real_distribution<float> dist(-1,1);
    std::vector<__half> wh(mat);std::vector<float> xh(xn);
    for (auto &v:wh)v=__float2half(dist(rng)*0.2f);
    for (auto &v:xh)v=dist(rng);
    __half *dw;float *dx,*dy;
    CHECK(cudaMalloc(&dw,total*sizeof(__half)));CHECK(cudaMalloc(&dx,xn*sizeof(float)));CHECK(cudaMalloc(&dy,(size_t)reps*nout*batch*sizeof(float)));
    for(int m=0;m<reps;m++)CHECK(cudaMemcpy(dw+(size_t)m*mat,wh.data(),mat*sizeof(__half),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dx,xh.data(),xn*sizeof(float),cudaMemcpyHostToDevice));
    const int warps=4;dim3 grid((nout+warps-1)/warps,reps),block(warps*32);
    for(int i=0;i<5;i++)gemv_f16_kernel<BATCH><<<grid,block>>>(dw,dx,dy,nin,nout,mat,nin);
    CHECK(cudaDeviceSynchronize());
    auto t0=std::chrono::steady_clock::now();
    for(int i=0;i<iters;i++)gemv_f16_kernel<BATCH><<<grid,block>>>(dw,dx,dy,nin,nout,mat,nin);
    CHECK(cudaDeviceSynchronize());
    auto t1=std::chrono::steady_clock::now();double sec=std::chrono::duration<double>(t1-t0).count();
    double bytes=(double)total*sizeof(__half)*iters;double flops=2.0*nin*nout*(double)batch*reps*iters;
    std::printf("{\"kernel\":\"f16_rowmajor\",\"shape\":\"baseline\",\"input\":%d,\"output\":%d,\"batch\":%d,\"reps\":%d,\"iters\":%d,\"seconds\":%.9f,\"us_per_matrix\":%.3f,\"effective_packed_gbps\":%.3f,\"gflops\":%.3f,\"weight_bytes_per_matrix\":%zu,\"total_scan_bytes\":%.0f}\n",nin,nout,batch,reps,iters,sec,sec*1e6/(reps*iters),bytes/sec/1e9,flops/sec/1e9,mat*sizeof(__half),bytes);
    cudaFree(dw);cudaFree(dx);cudaFree(dy);return 0;
}

int main(int argc,char**argv) {
    if (argc<6) {fprintf(stderr,"usage: %s q45|f16 nin nout batch reps [iters]\n",argv[0]);return 2;}
    int nin=atoi(argv[2]),nout=atoi(argv[3]),batch=atoi(argv[4]),reps=atoi(argv[5]),iters=argc>6?atoi(argv[6]):100;
    if (!strcmp(argv[1],"q45")) {
        if(batch==1)return run_batch<1>(nin,nout,batch,reps,iters,"up_or_gate_candidate");
        if(batch==2)return run_batch<2>(nin,nout,batch,reps,iters,"up_or_gate_candidate");
        if(batch==4)return run_batch<4>(nin,nout,batch,reps,iters,"up_or_gate_candidate");
        if(batch==8)return run_batch<8>(nin,nout,batch,reps,iters,"up_or_gate_candidate");
    } else if (!strcmp(argv[1],"f16")) {
        if(batch==1)return run_f16<1>(nin,nout,batch,reps,iters);
        if(batch==2)return run_f16<2>(nin,nout,batch,reps,iters);
        if(batch==4)return run_f16<4>(nin,nout,batch,reps,iters);
        if(batch==8)return run_f16<8>(nin,nout,batch,reps,iters);
    }
    return 2;
}
