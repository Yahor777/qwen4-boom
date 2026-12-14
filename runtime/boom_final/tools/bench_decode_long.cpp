
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <chrono>
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static bool decode(llama_context*ctx,llama_batch_ext*b,const std::vector<llama_token>&t,int begin,int end){
 llama_batch_ext_clear(b);
 for(int i=begin;i<end;i++){int idx=llama_batch_ext_add_token(b,0,t[i]);llama_pos pos=i;if(idx<0||!llama_batch_ext_set_pos(b,idx,&pos))return false;llama_batch_ext_set_output_logits(b,idx,false);}
 return llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,b)==0;
}
int main(){
 const char*mp="/home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf";
 std::vector<llama_token> t={3710,369,220,16,22,2942,220,17,18,30,21134,440,1132,279,1534,1324,13,271,18,24,16,13,3437,369,220,16,22,2942,220,17,18,30,220,18,24,16,13,59670,1445,763,328,38,9221,23,42,487,328,7593,763};
 llama_backend_init();llama_model_params mpd=llama_model_default_params();mpd.n_gpu_layers=0;
 llama_model*model=llama_model_load_from_file(mp,mpd);if(!model)return 2;
 int nth=atoi(getenv("NTH")?getenv("NTH"):"8");
 std::vector<llama_token> base=t;t.clear();while((int)t.size()<768)t.insert(t.end(),base.begin(),base.end());t.resize(768);
 std::vector<double> pre,dec;
 for(int rep=0;rep<1;rep++){
  llama_context_params cp=llama_context_default_params();cp.n_ctx=1024;cp.n_batch=64;cp.n_ubatch=64;cp.n_seq_max=1;cp.n_threads=nth;cp.n_threads_batch=nth;cp.no_perf=true;
  llama_context*ctx=llama_init_from_model(model,cp);llama_batch_ext*b=llama_batch_ext_init(ctx);
  double t0=now();for(int pp=0;pp<768;pp+=64){if(!decode(ctx,b,t,pp,pp+64))return 3;}double t1=now();pre.push_back(t1-t0);
  double d0=now();
  for(int z=0;z<32;z++){std::vector<llama_token> x={763};int pos=768+z;llama_batch_ext_clear(b);int idx=llama_batch_ext_add_token(b,0,x[0]);llama_batch_ext_set_pos(b,idx,&pos);llama_batch_ext_set_output_logits(b,idx,false);if(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,b)!=0)return 4;}
  double d1=now();dec.push_back((d1-d0)/32);
  llama_batch_ext_free(b);llama_free(ctx);
 }
 std::sort(pre.begin(),pre.end());std::sort(dec.begin(),dec.end());
 printf("prefill768_s %.6f decode1_med_ms %.6f\n",pre[0],dec[0]*1000);
 llama_model_free(model);llama_backend_free();
}
