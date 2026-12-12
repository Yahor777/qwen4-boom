#include "ggml.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdint>

static bool test_select_order() {
    ggml_init_params params = { 1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * q      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 1, 1);
    ggml_tensor * keys   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 1, 5);
    ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1);
    ggml_tensor * mask   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 5, 1);
    ggml_tensor * blocks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 5);
    ggml_tensor * tail   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 1);
    ((float *) q->data)[0] = 1.0f;
    const float ks[5] = {1,5,3,4,0.1f};
    for (int i=0;i<5;i++) { ((float*)keys->data)[i]=ks[i]; ((ggml_fp16_t*)mask->data)[i]=ggml_fp32_to_fp16(0.0f); }
    ((float*)weight->data)[0]=1.0f;
    for(int p=0;p<5;p++){((int32_t*)blocks->data)[p*2]=2*p;((int32_t*)blocks->data)[p*2+1]=2*p+1;}
    ((int32_t*)tail->data)[0]=9;
    ggml_tensor * args[]={q,keys,weight,mask,blocks,tail};
    ggml_tensor * out=ggml_custom_4d(ctx,GGML_TYPE_I32,5,1,1,1,args,6,nullptr,GGML_N_TASKS_MAX,const_cast<char*>("ggml_internal_qsa_select"));
    int32_t n_kv=10;memcpy(&out->op_params[GGML_INTERNAL_OP_PARAMS],&n_kv,sizeof(n_kv));
    ggml_cgraph * gf=ggml_new_graph(ctx);ggml_build_forward_expand(gf,out);ggml_graph_compute_with_ctx(ctx,gf,1);
    const int32_t expected[5]={2,3,6,7,9};
    bool ok=!memcmp(out->data,expected,sizeof(expected));
    printf("select_order %s got",ok?"PASS":"FAIL");for(int i=0;i<5;i++)printf(" %d",((int32_t*)out->data)[i]);printf(" expected 2 3 6 7 9\n");
    ggml_free(ctx);return ok;
}

static bool test_attention_multihead() {
    ggml_init_params params={1024*1024,nullptr,false};
    ggml_context*ctx=ggml_init(params);
    const int dk=2,nh=2,nt=1,nkh=1,nkv=4,dv=2,ns=2;
    ggml_tensor*q=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,dk,nh,nt);
    ggml_tensor*k=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,dk,nkh,nkv,1);
    ggml_tensor*v=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,dv,nkh,nkv,1);
    ggml_tensor*sel=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,ns,nt);
    float*qd=(float*)q->data,*kd=(float*)k->data,*vd=(float*)v->data;
    // q head0 [1,0], head1 [0,1]
    qd[0]=1;qd[1]=0; qd[2]=0;qd[3]=1;
    // k cells: c0 zero, c1 [1,0], c2 [0,2], c3 [1,1]
    kd[0]=0;kd[1]=0; kd[2]=1;kd[3]=0; kd[4]=0;kd[5]=2; kd[6]=1;kd[7]=1;
    // v c1 [2,4], c3 [6,8]
    vd[0]=0;vd[1]=0; vd[2]=2;vd[3]=4; vd[4]=0;vd[5]=0; vd[6]=6;vd[7]=8;
    ((int32_t*)sel->data)[0]=1;((int32_t*)sel->data)[1]=3;
    ggml_tensor*args[]={q,k,v,sel};
    ggml_tensor*out=ggml_custom_4d(ctx,GGML_TYPE_F32,dv*nh,nt,1,1,args,4,nullptr,GGML_N_TASKS_MAX,const_cast<char*>("ggml_internal_qsa_attention"));
    float scale=1.0f;memcpy(&out->op_params[GGML_INTERNAL_OP_PARAMS],&scale,sizeof(scale));
    ggml_cgraph*gf=ggml_new_graph(ctx);ggml_build_forward_expand(gf,out);ggml_graph_compute_with_ctx(ctx,gf,1);
    // h0 scores 1 and1 tie => average [4,6]; h1 scores 0 and1 => only c3 nonzero after softmax but c1 also p: exp0/(exp0+exp1)
    double p1=exp(0.0)/(exp(0.0)+exp(1.0)),p3=exp(1.0)/(exp(0.0)+exp(1.0));
    double e[4]={4,6,p1*2+p3*6,p1*4+p3*8};
    bool ok=true;for(int i=0;i<4;i++)ok &= fabs(((float*)out->data)[i]-e[i])<1e-6;
    printf("attention_multihead %s got",ok?"PASS":"FAIL");for(int i=0;i<4;i++)printf(" %.8g",((float*)out->data)[i]);printf(" expected %.8g %.8g %.8g %.8g\n",e[0],e[1],e[2],e[3]);
    ggml_free(ctx);return ok;
}

static bool test_attention_transposed_v() {
    ggml_init_params params={1024*1024,nullptr,false};
    ggml_context*ctx=ggml_init(params);
    const int dk=2,nh=2,nt=1,nkh=1,nkv=4,dv=2,ns=2;
    ggml_tensor*q=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,dk,nh,nt);
    ggml_tensor*k=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,dk,nkh,nkv,1);
    ggml_tensor*v=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,nkv,nkh,dv,1); // transposed V cache layout
    ggml_tensor*sel=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,ns,nt);
    float*qd=(float*)q->data,*kd=(float*)k->data,*vd=(float*)v->data;
    qd[0]=1;qd[1]=0; qd[2]=0;qd[3]=1;
    kd[0]=0;kd[1]=0; kd[2]=1;kd[3]=0; kd[4]=0;kd[5]=2; kd[6]=1;kd[7]=1;
    // logical v[c][d]: c1 [2,4], c3 [6,8], layout index c + nkv*d
    vd[0]=0;vd[1]=2;vd[2]=0;vd[3]=6;
    vd[4]=0;vd[5]=4;vd[6]=0;vd[7]=8;
    ((int32_t*)sel->data)[0]=1;((int32_t*)sel->data)[1]=3;
    ggml_tensor*args[]={q,k,v,sel};
    ggml_tensor*out=ggml_custom_4d(ctx,GGML_TYPE_F32,dv*nh,nt,1,1,args,4,nullptr,GGML_N_TASKS_MAX,const_cast<char*>("ggml_internal_qsa_attention"));
    float scale=1.0f;memcpy(&out->op_params[GGML_INTERNAL_OP_PARAMS],&scale,sizeof(scale));
    ggml_cgraph*gf=ggml_new_graph(ctx);ggml_build_forward_expand(gf,out);ggml_graph_compute_with_ctx(ctx,gf,1);
    double p1=exp(0.0)/(exp(0.0)+exp(1.0)),p3=exp(1.0)/(exp(0.0)+exp(1.0));
    double e[4]={4,6,p1*2+p3*6,p1*4+p3*8};
    bool ok=true;for(int i=0;i<4;i++)ok &= fabs(((float*)out->data)[i]-e[i])<1e-6;
    printf("attention_transposed_v %s got",ok?"PASS":"FAIL");for(int i=0;i<4;i++)printf(" %.8g",((float*)out->data)[i]);printf(" expected %.8g %.8g %.8g %.8g\n",e[0],e[1],e[2],e[3]);
    ggml_free(ctx);return ok;
}


static bool test_attention_multitoken() {
    ggml_init_params params={2048*1024,nullptr,false};
    ggml_context*ctx=ggml_init(params);
    const int dk=2,nh=2,nt=2,nkh=1,nkv=4,dv=2,ns=2;
    ggml_tensor*q=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,dk,nh,nt);
    ggml_tensor*k=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,dk,nkh,nkv,1);
    ggml_tensor*v=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,dv,nkh,nkv,1);
    ggml_tensor*sel=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,ns,nt);
    float*qd=(float*)q->data,*kd=(float*)k->data,*vd=(float*)v->data;
    // t0 heads same as prior; t1 heads swapped. layout d + dk*h + dk*nh*t
    qd[0]=1;qd[1]=0; qd[2]=0;qd[3]=1;
    qd[4]=0;qd[5]=1; qd[6]=1;qd[7]=0;
    kd[0]=0;kd[1]=0; kd[2]=1;kd[3]=0; kd[4]=0;kd[5]=2; kd[6]=1;kd[7]=1;
    vd[0]=0;vd[1]=0; vd[2]=2;vd[3]=4; vd[4]=0;vd[5]=0; vd[6]=6;vd[7]=8;
    int32_t*sd=(int32_t*)sel->data; sd[0]=1;sd[1]=3; sd[2]=1;sd[3]=3;
    ggml_tensor*args[]={q,k,v,sel};
    ggml_tensor*out=ggml_custom_4d(ctx,GGML_TYPE_F32,dv*nh,nt,1,1,args,4,nullptr,GGML_N_TASKS_MAX,const_cast<char*>("ggml_internal_qsa_attention"));
    float scale=1.0f;memcpy(&out->op_params[GGML_INTERNAL_OP_PARAMS],&scale,sizeof(scale));
    ggml_cgraph*gf=ggml_new_graph(ctx);ggml_build_forward_expand(gf,out);ggml_graph_compute_with_ctx(ctx,gf,1);
    double p1=exp(0.0)/(exp(0.0)+exp(1.0)),p3=exp(1.0)/(exp(0.0)+exp(1.0));
    double e0[4]={4,6,p1*2+p3*6,p1*4+p3*8};
    double e1[4]={p1*2+p3*6,p1*4+p3*8,4,6};
    bool ok=true;for(int i=0;i<4;i++)ok &= fabs(((float*)out->data)[i]-e0[i])<1e-6;
    for(int i=0;i<4;i++)ok &= fabs(((float*)out->data)[4+i]-e1[i])<1e-6;
    printf("attention_multitoken %s\n",ok?"PASS":"FAIL");
    ggml_free(ctx);return ok;
}

int main(){bool a=test_select_order();bool b=test_attention_multihead();bool c=test_attention_transposed_v();bool d=test_attention_multitoken();return a&&b&&c&&d?0:1;}
