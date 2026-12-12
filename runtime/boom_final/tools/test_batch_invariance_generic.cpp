#include "ggml.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cmath>
#include <string>

static void readfile(const char*p,void*d,size_t n){FILE*f=fopen(p,"rb");if(!f){fprintf(stderr,"open fail\n");exit(2);}if(fread(d,1,n,f)!=n){fprintf(stderr,"read fail\n");exit(2);}fclose(f);}
static ggml_type parse(const char*s){
 if(!strcmp(s,"q2_K"))return GGML_TYPE_Q2_K;if(!strcmp(s,"q3_K"))return GGML_TYPE_Q3_K;if(!strcmp(s,"q4_K"))return GGML_TYPE_Q4_K;
 if(!strcmp(s,"q5_K"))return GGML_TYPE_Q5_K;if(!strcmp(s,"q6_K"))return GGML_TYPE_Q6_K;if(!strcmp(s,"q8_0"))return GGML_TYPE_Q8_0;
 fprintf(stderr,"bad type\n");exit(2);
}
static std::vector<float> run(int batch,int threads,ggml_type type,const char*path){
 const int K=2048,M=512;
 ggml_init_params params{(size_t)512*1024*1024,nullptr,false};
 ggml_context*ctx=ggml_init(params);
 ggml_cgraph*gf=ggml_new_graph(ctx);
 ggml_tensor*w=ggml_new_tensor_2d(ctx,type,K,M);
 size_t nbytes=ggml_nbytes(w);readfile(path,w->data,nbytes);
 ggml_tensor*x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,K,batch);
 float*xf=(float*)x->data;
 for(int b=0;b<batch;b++)for(int k=0;k<K;k++)xf[b*K+k]=sinf(0.001f*(k+17*b))+0.1f*cosf(0.003f*(k+31*b));
 ggml_tensor*y=ggml_mul_mat(ctx,w,x);
 ggml_build_forward_expand(gf,y);
 ggml_threadpool_params tpp=ggml_threadpool_params_default(threads);
 ggml_threadpool*tp=ggml_threadpool_new(&tpp);
 ggml_cplan cp=ggml_graph_plan(gf,threads,tp);
 std::vector<uint8_t>work(cp.work_size);cp.work_data=work.data();
 ggml_graph_compute(gf,&cp);
 std::vector<float>out(M);memcpy(out.data(),y->data,M*sizeof(float));
 ggml_threadpool_free(tp);ggml_free(ctx);return out;
}
int main(int argc,char**argv){
 if(argc<3){fprintf(stderr,"usage: type packed\n");return 2;}ggml_type type=parse(argv[1]);
 for(int th:{1,8}){
  auto a=run(1,th,type,argv[2]),b=run(2,th,type,argv[2]),c=run(4,th,type,argv[2]);
  double d12=0,d14=0;int ne12=0,ne14=0;
  for(int i=0;i<512;i++){d12=std::max(d12,(double)fabs(a[i]-b[i]));d14=std::max(d14,(double)fabs(a[i]-c[i]));ne12+=(a[i]!=b[i]);ne14+=(a[i]!=c[i]);}
  printf("%s threads%d batch1-vs2 maxdiff %.9g ndiff %d bitwise_equal %d; batch1-vs4 maxdiff %.9g ndiff %d bitwise_equal %d\n",argv[1],th,d12,ne12,ne12==0,d14,ne14,ne14==0);
 }
}
