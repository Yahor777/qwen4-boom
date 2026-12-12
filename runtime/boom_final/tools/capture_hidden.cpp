// Diagnostic exporter for final hidden rows and logits at greedy generation positions.
#include "llama.h"
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <locale>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>

using ids=std::vector<int32_t>;
static void check(bool ok,const char *why){if(!ok)throw std::runtime_error(why);}
static int number(const std::string &s,int max){int v=0;auto p=std::from_chars(s.data(),s.data()+s.size(),v);check(!s.empty()&&p.ec==std::errc()&&p.ptr==s.data()+s.size()&&v>=0&&v<=max,"bad integer");return v;}
static ids parse(const std::string &s){ids r;for(size_t j=0;;){size_t k=s.find(',',j);r.push_back(number(s.substr(j,k-j),299999));if(k==std::string::npos)break;j=k+1;}return r;}
static void emitf(const std::vector<float> &v){std::cout<<'[';for(size_t i=0;i<v.size();++i)std::cout<<(i?",":"")<<v[i];std::cout<<']';}
struct Backend{Backend(){llama_backend_init();}~Backend(){llama_backend_free();}};
int main(int argc,char **argv){
 try{
  check(argc==5,"usage: capture_hidden MODEL hostcache|eager INPUT_IDS STEPS");
  const std::string mode=argv[2];const ids input=parse(argv[3]);const int steps=number(argv[4],128);
  check((mode=="hostcache"||mode=="eager")&&!input.empty()&&steps>0,"bad args");
  setenv("LLAMA_BOOM_STREAM_EXPERTS","0",1);setenv("LLAMA_BOOM_IO_FAIL_CLOSED","1",1);
  Backend be;
  auto mp=llama_model_default_params();mp.load_mode=LLAMA_LOAD_MODE_DIRECT_IO;mp.lazy_mode=LLAMA_LAZY_MODE_ON;mp.n_gpu_layers=-1;mp.load_mtp=false;mp.progress_callback=nullptr;
  static const std::string moe_cpu_pattern="blk\\.\\d+\\.ffn_(up|down|gate_up|gate)_(ch|)exps";
  static const llama_model_tensor_buft_override moe_cpu_overrides[]={{moe_cpu_pattern.c_str(),ggml_backend_cpu_buffer_type()},{nullptr,nullptr}};
  if(mode=="hostcache")mp.tensor_buft_overrides=moe_cpu_overrides;
  std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);check(model!=nullptr,"model load failed");
  auto cp=llama_context_default_params();cp.n_ctx=512;cp.n_batch=64;cp.n_ubatch=32;cp.n_seq_max=1;cp.n_threads=cp.n_threads_batch=1;cp.samplers=nullptr;cp.n_samplers=0;cp.embeddings=false;cp.moe_cache_size=1024*1024*1024;cp.moe_cache_cpu_share=0;
  std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);check(ctx!=nullptr,"context init failed");
  std::unique_ptr<llama_batch_ext,decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx.get()),llama_batch_ext_free);check(batch!=nullptr,"batch init failed");
  auto add=[&](int tok,int pos,bool out){int n=llama_batch_ext_add_token(batch.get(),0,tok);llama_pos p=pos;check(n>=0&&llama_batch_ext_set_pos(batch.get(),n,&p)&&llama_batch_ext_set_output_logits(batch.get(),n,out),"batch add");};
  auto decode=[&]{int rc=llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch.get());check(rc==0,"decode failed");};
  auto vocab=llama_model_get_vocab(model.get());const int nv=llama_vocab_n_tokens(vocab);const int ne=llama_model_n_embd(model.get());
  std::vector<std::vector<float>> hidden,logits;std::vector<int32_t> generated;
  auto capture=[&](int idx){
    const float *h=llama_get_embeddings(ctx.get());const float *l=llama_get_logits_ith(ctx.get(),idx);
    check(h&&l,"missing hidden/logits");hidden.emplace_back(h,h+ne);logits.emplace_back(l,l+nv);
    generated.push_back(int(std::max_element(l,l+nv)-l));
  };
  llama_batch_ext_clear(batch.get());for(size_t i=0;i+1<input.size();++i)add(input[i],int(i),false);decode();
  llama_set_embeddings(ctx.get(),true);
  llama_batch_ext_clear(batch.get());add(input.back(),int(input.size())-1,true);decode();capture(0);
  for(int j=1;j<steps;++j){llama_batch_ext_clear(batch.get());add(generated.back(),int(input.size())+j-1,true);decode();capture(0);}
  std::cout.imbue(std::locale::classic());std::cout<<std::setprecision(9);
  std::cout<<"{\"schema\":\"qwen4boom.hidden-capture.v1\",\"mode\":\""<<mode<<"\",\"vocab\":"<<nv<<",\"n_embd\":"<<ne<<",\"input_ids\":[";
  for(size_t i=0;i<input.size();++i)std::cout<<(i?",":"")<<input[i];
  std::cout<<"],\"generated_ids\":[";
  for(size_t i=0;i<generated.size();++i)std::cout<<(i?",":"")<<generated[i];
  std::cout<<"],\"rows\":[";
  for(size_t r=0;r<hidden.size();++r){
    std::cout<<(r?",":"")<<"{\"step\":"<<r<<",\"hidden\":";emitf(hidden[r]);std::cout<<",\"logit_argmax\":"<<generated[r]<<",\"logit_max\":"<<logits[r][generated[r]]<<"}";
  }
  std::cout<<"]}\n";
  return 0;
 }catch(const std::exception &e){std::cerr<<"rejected: "<<e.what()<<'\n';return 2;}
}
