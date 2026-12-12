#include "ggml-cpu/repack.h"
#include "ggml-quants.h"
#include "ggml-common.h"
#include "ggml-cpu/quants.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <fstream>
#include <algorithm>


static block_q4_Kx8 make_q4kx8_test(block_q4_K * in, unsigned int blck_size_interleave) {
    block_q4_Kx8 out;
    for (int i = 0; i < 8; i++) out.d[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
    for (int i = 0; i < 8; i++) out.dmin[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
    const int end = QK_K * 4 / blck_size_interleave;
    for (int i = 0; i < end; ++i) {
        int src_id = i % 8;
        int src_offset = (i / 8) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;
        uint64_t elems;
        memcpy(&elems, &in[src_id].qs[src_offset], blck_size_interleave);
        memcpy(&out.qs[dst_offset], &elems, blck_size_interleave);
    }
    uint8_t s[8], m[8];
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) { s[j] = in[j].scales[i] & 63; m[j] = in[j].scales[i + 4] & 63; }
        out.scales[i * 12]      = (s[0] & 63) + ((s[4] & 48) << 2);
        out.scales[i * 12 + 1]  = (s[1] & 63) + ((s[5] & 48) << 2);
        out.scales[i * 12 + 2]  = (s[2] & 63) + ((s[6] & 48) << 2);
        out.scales[i * 12 + 3]  = (s[3] & 63) + ((s[7] & 48) << 2);
        out.scales[i * 12 + 4]  = (m[0] & 63) + ((m[4] & 48) << 2);
        out.scales[i * 12 + 5]  = (m[1] & 63) + ((m[5] & 48) << 2);
        out.scales[i * 12 + 6]  = (m[2] & 63) + ((m[6] & 48) << 2);
        out.scales[i * 12 + 7]  = (m[3] & 63) + ((m[7] & 48) << 2);
        out.scales[i * 12 + 8]  = (s[4] & 15) + ((m[4] & 15) << 4);
        out.scales[i * 12 + 9]  = (s[5] & 15) + ((m[5] & 15) << 4);
        out.scales[i * 12 + 10] = (s[6] & 15) + ((m[6] & 15) << 4);
        out.scales[i * 12 + 11] = (s[7] & 15) + ((m[7] & 15) << 4);
    }
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) { s[j] = ((in[j].scales[i] & 192) >> 2) | (in[j].scales[i+8] & 15); m[j] = ((in[j].scales[i + 4] & 192) >> 2) | ((in[j].scales[i+8] & 240) >> 4); }
        out.scales[i * 12 + 48] = (s[0] & 63) + ((s[4] & 48) << 2);
        out.scales[i * 12 + 49] = (s[1] & 63) + ((s[5] & 48) << 2);
        out.scales[i * 12 + 50] = (s[2] & 63) + ((s[6] & 48) << 2);
        out.scales[i * 12 + 51] = (s[3] & 63) + ((s[7] & 48) << 2);
        out.scales[i * 12 + 52] = (m[0] & 63) + ((m[4] & 48) << 2);
        out.scales[i * 12 + 53] = (m[1] & 63) + ((m[5] & 48) << 2);
        out.scales[i * 12 + 54] = (m[2] & 63) + ((m[6] & 48) << 2);
        out.scales[i * 12 + 55] = (m[3] & 63) + ((m[7] & 48) << 2);
        out.scales[i * 12 + 56] = (s[4] & 15) + ((m[4] & 15) << 4);
        out.scales[i * 12 + 57] = (s[5] & 15) + ((m[5] & 15) << 4);
        out.scales[i * 12 + 58] = (s[6] & 15) + ((m[6] & 15) << 4);
        out.scales[i * 12 + 59] = (s[7] & 15) + ((m[7] & 15) << 4);
    }
    return out;
}

static float xval(int row,int k){return sinf(0.0013f*(k+19*row))+0.13f*cosf(0.0041f*(k+7*row))+0.001f*(row-2);}

int main(int argc,char**argv){
 const int K=2048,M=128;
 std::vector<char> raw((size_t)M*(K/256)*sizeof(block_q4_K));
 const char * weight_path = argc > 1 ? argv[1] : "/home/ubuntu/boom-speed-artifacts/q4k_qkvz_full.bin";
 std::ifstream f(weight_path,std::ios::binary);
 f.read(raw.data(),raw.size());
 if((size_t)f.gcount()!=raw.size()){fprintf(stderr,"weight read fail\n");return 2;}
 const int nb=K/256;
 std::vector<block_q4_Kx8> repacked((size_t)(M/8)*nb);
 const block_q4_K *src=(const block_q4_K*)raw.data();
 block_q4_K tmp[8];block_q4_Kx8 *dst=repacked.data();
 for(int base=0;base<M;base+=8){
  for(int x=0;x<nb;x++){
   for(int r=0;r<8;r++)tmp[r]=src[(size_t)(base+r)*nb+x];
   *dst++=make_q4kx8_test(tmp,8);
  }
 }
 const size_t q8row=(size_t)nb*sizeof(block_q8_K);
 bool all=true;
 for(int B:{4,8,16}){
  std::vector<float> x((size_t)B*K);
  for(int r=0;r<B;r++)for(int k=0;k<K;k++)x[(size_t)r*K+k]=xval(r,k);
  std::vector<char> qx(q8row*B);
  for(int g=0;g<B;g+=4)ggml_quantize_mat_q8_K_4x8(x.data()+(size_t)g*K,qx.data()+q8row*g,K);
  std::vector<float> outm((size_t)B*M,0);
  ggml_gemm_q4_K_8x8_q8_K(K,outm.data(),M,repacked.data(),qx.data(),B-(B%4),M);
  for(int row=0;row<4;row++){
   std::vector<char> q1(q8row);
   quantize_row_q8_K(x.data()+(size_t)row*K,(block_q8_K*)q1.data(),K);
   std::vector<float> outv(M,0);
   ggml_gemv_q4_K_8x8_q8_K(K,outv.data(),M,repacked.data(),q1.data(),1,M);
   size_t nd=0;float md=0;
   for(int c=0;c<M;c++){unsigned a,b;memcpy(&a,&outm[(size_t)row*M+c],4);memcpy(&b,&outv[c],4);if(a!=b)nd++;md=std::max(md,fabsf(outm[(size_t)row*M+c]-outv[c]));}
   printf("B%d row%d nd %zu/%d max %.9g eq%d\n",B,row,nd,M,md,nd==0);
   all &= nd==0;
  }
 }
 return all?0:1;
}
