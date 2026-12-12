#include "ggml.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <cstdint>
#include <algorithm>

static float frand(uint32_t & x){x=x*1664525u+1013904223u;return ((x>>8)&0xffffff)/float(0x800000)-1.0f;}
int main(){
 const int dk=128,dv=128,nh=16,nkh=2,nt=4,nkv=256,nsel=32;
 ggml_init_params params={256u*1024*1024,nullptr,false};
 ggml_context*ctx=ggml_init(params);
 ggml_tensor*q0=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,dk,nh,nt);
 ggml_tensor*k0=ggml_new_tensor_4d(ctx,GGML_TYPE_F16,dk,nkh,nkv,1);
 ggml_tensor*v0=ggml_new_tensor_4d(ctx,GGML_TYPE_F16,dv,nkh,nkv,1);
 ggml_tensor*sel=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,nsel,nt);
 uint32_t rng=1;
 float*qd=(float*)q0->data;
 for(int i=0;i<dk*nh*nt;i++)qd[i]=frand(rng);
 ggml_fp16_t*kd=(ggml_fp16_t*)k0->data,*vd=(ggml_fp16_t*)v0->data;
 for(int i=0;i<dk*nkh*nkv;i++)kd[i]=ggml_fp32_to_fp16(frand(rng));
 for(int i=0;i<dv*nkh*nkv;i++)vd[i]=ggml_fp32_to_fp16(frand(rng));
 int32_t*sd=(int32_t*)sel->data;
 for(int t=0;t<nt;t++)for(int i=0;i<nsel;i++)sd[t*nsel+i]=(t*17+i*5)%nkv;
 // packed custom op consumes unpermuted q/k/v
 ggml_tensor*args[]={q0,k0,v0,sel};
 ggml_tensor*custom=ggml_custom_4d(ctx,GGML_TYPE_F32,dv*nh,nt,1,1,args,4,nullptr,GGML_N_TASKS_MAX,const_cast<char*>("ggml_internal_qsa_attention"));
 float scale=1.0f/sqrtf((float)dk);memcpy(&custom->op_params[GGML_INTERNAL_OP_PARAMS],&scale,sizeof(scale));
 // dense flash path mirrors build_attn_mha permutations
 ggml_tensor*qp=ggml_permute(ctx,q0,0,2,1,3);
 ggml_tensor*kp=ggml_permute(ctx,k0,0,2,1,3);
 ggml_tensor*vp=ggml_permute(ctx,v0,0,2,1,3);
 ggml_tensor*mask=ggml_new_tensor_4d(ctx,GGML_TYPE_F16,nkv,nt,1,1);
 ggml_fp16_t*md=(ggml_fp16_t*)mask->data;
 for(int i=0;i<nkv*nt;i++)md[i]=ggml_fp32_to_fp16(-INFINITY);
 for(int t=0;t<nt;t++)for(int i=0;i<nsel;i++)md[t*nkv+sd[t*nsel+i]]=ggml_fp32_to_fp16(0.0f);
 ggml_tensor*fa=ggml_flash_attn_ext(ctx,qp,kp,vp,mask,scale,0.0f,0.0f);
 ggml_prec_set_acc(fa,GGML_PREC_F32);
 ggml_tensor*dense=ggml_reshape_2d(ctx,fa,fa->ne[0]*fa->ne[1],fa->ne[2]*fa->ne[3]);
 ggml_tensor*diff=ggml_sub(ctx,custom,dense);
 ggml_cgraph*gf=ggml_new_graph(ctx);
 ggml_build_forward_expand(gf,custom);ggml_build_forward_expand(gf,dense);ggml_build_forward_expand(gf,diff);
 ggml_graph_compute_with_ctx(ctx,gf,4);
 float*cd=(float*)custom->data,*dd=(float*)dense->data,*xd=(float*)diff->data;
 double maxabs=0,mean=0;int bit=0,n=dv*nh*nt;
 for(int i=0;i<n;i++){double d=fabs((double)cd[i]-dd[i]);maxabs=std::max(maxabs,d);mean+=d;bit+=cd[i]!=dd[i];}
 mean/=n;
 printf("flash_compare bitdiff=%d/%d maxabs=%.9g mean=%.9g first c %.8g d %.8g\n",bit,n,maxabs,mean,cd[0],dd[0]);
 ggml_free(ctx);
 return maxabs<2e-5?0:1;
}
