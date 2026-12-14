#include "llama.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>

static std::vector<llama_token> fixed_tokens(){
 std::vector<llama_token> p={3710,369,220,16,22,2942,220,17,18,30,21134,440,1132,279,1534,1324,13};
 std::vector<llama_token> s={271,18,24,16,13,3437,369,220,16,22,2942,220,17,18,30,220,18,24,16,13,59670,1445,763,328,38,9221,23,42,487,328,7593,763};
 p.insert(p.end(),s.begin(),s.end());return p;
}

static bool decode_range(llama_context*ctx,llama_batch_ext*b,const std::vector<llama_token>&t,int begin,int end,bool logits){
 llama_batch_ext_clear(b);
 for(int i=begin;i<end;i++){
  int idx=llama_batch_ext_add_token(b,0,t[i]);
  llama_pos pos=i;
  if(idx<0||!llama_batch_ext_set_pos(b,idx,&pos))return false;
  if(!llama_batch_ext_set_output_logits(b,idx,logits&&i==end-1))return false;
 }
 int rc=llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,b);
 if(rc!=0)fprintf(stderr,"decode rc %d range %d..%d\n",rc,begin,end);
 return rc==0;
}
static std::vector<float> logits_last(llama_context*ctx,int idx){
 float*p=llama_get_logits_ith(ctx,idx);std::vector<float> v;if(!p)return v;int n=llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));v.assign(p,p+n);return v;
}
static void cmp(const char*name,const std::vector<float>&a,const std::vector<float>&b){
 if(a.empty()||b.empty()){printf("%s missing\n",name);return;}size_t nd=0;double md=0;int aa=0,bb=0;for(size_t i=0;i<a.size();i++){unsigned ua,ub;memcpy(&ua,&a[i],4);memcpy(&ub,&b[i],4);if(ua!=ub)nd++;md=std::max(md,(double)fabsf(a[i]-b[i]));if(a[i]>a[aa])aa=i;if(b[i]>b[bb])bb=i;}printf("%s nd %zu/%zu maxdiff %.9g arg %d/%d eq%d\n",name,nd,a.size(),md,aa,bb,nd==0);
}
int main(){
 const char*mp="/home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf";
 llama_backend_init();
 llama_model_params mpd=llama_model_default_params();mpd.n_gpu_layers=0;
 llama_model*model=llama_model_load_from_file(mp,mpd);if(!model){fprintf(stderr,"load fail\n");return 2;}
 auto t=fixed_tokens();
 auto run=[&](const std::vector<std::pair<int,int>>& parts){
  llama_context_params cp=llama_context_default_params();
  cp.n_ctx=256;cp.n_batch=64;cp.n_ubatch=64;cp.n_seq_max=1;cp.n_threads=atoi(getenv("NTH")?getenv("NTH"):"8");cp.n_threads_batch=cp.n_threads;cp.no_perf=true;cp.n_rs_seq=atoi(getenv("RSSEQ")?getenv("RSSEQ"):"0");
  llama_context*ctx=llama_init_from_model(model,cp);if(!ctx){fprintf(stderr,"ctx fail\n");exit(2);}
  llama_batch_ext*b=llama_batch_ext_init(ctx);
  bool ok=true;
  for(size_t pi=0;pi<parts.size()&&ok;pi++)ok=decode_range(ctx,b,t,parts[pi].first,parts[pi].second,pi+1==parts.size());
  std::vector<float> out;
  if(ok)out=logits_last(ctx,parts.back().second-parts.back().first-1);
  llama_batch_ext_free(b);llama_free(ctx);
  if(!ok)exit(3);
  return out;
 };
 std::vector<std::pair<int,int>> onechunks;for(int i=0;i<49;i++)onechunks.push_back({i,i+1});
 auto full=run({{0,49}});
 auto full2=run({{0,49}});
 if(getenv("SPLIT")){int bnd=atoi(getenv("SPLIT"));auto x=run({{0,bnd},{bnd,49}});char nm[64];snprintf(nm,sizeof(nm),"fresh49 vs %d+%d",bnd,49-bnd);cmp(nm,full,x);llama_model_free(model);llama_backend_free();return 0;}
 auto half=run({{0,17},{17,49}});
 auto oneby=run(onechunks);
 auto chunks=run({{0,13},{13,17},{17,49}});
 cmp("fresh49 vs fresh49 again",full,full2);
 cmp("fresh49 vs 17+32",full,half);
 cmp("fresh49 vs onebyone",full,oneby);
 cmp("fresh49 vs 13+4+32",full,chunks);
 cmp("17+32 vs onebyone",half,oneby);
 if(getenv("SCAN")){
  for(int bnd:{1,2,3,4,5,8,12,16,20,24,28,32,36,40,44,48}){
   auto x=run({{0,bnd},{bnd,49}});char nm[64];snprintf(nm,sizeof(nm),"fresh49 vs %d+%d",bnd,49-bnd);cmp(nm,full,x);
  }
 }
 llama_model_free(model);llama_backend_free();
}
