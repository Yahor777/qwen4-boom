// A1: diagnostic-only fixed-token full-vocabulary exporter. No weights or sampler in the test backend.
// Pinned llama.cpp 59b716523f1ba73be12a9f0f51eb4c072b7fa523 plus project streaming patch.
// Build a Linux executable. This is not a resource guard, launcher or benchmark.
#include "llama.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using ids = std::vector<int32_t>;
static void check(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
static int number(const std::string &s, int max) {
    int v = 0;
    const auto parsed = std::from_chars(s.data(), s.data() + s.size(), v);
    check(!s.empty() && s[0] >= '0' && s[0] <= '9' && parsed.ec == std::errc() &&
          parsed.ptr == s.data() + s.size() && v >= 0 && v <= max, "invalid integer");
    return v;
}
static ids parse(const std::string &s, size_t max_len) {
    ids r;
    for (size_t j=0;;) {
        const size_t k = s.find(',',j);
        check(r.size() < max_len, "list too long");
        r.push_back(number(s.substr(j,k-j),299999));
        if (k == std::string::npos) break;
        j = k+1;
    }
    return r;
}
template<class T> static void emit(const std::vector<T> &s) {
    std::cout << '[';
    for (size_t i=0;i<s.size();++i) std::cout << (i?",":"") << s[i];
    std::cout << ']';
}
struct Backend {
    Backend() { llama_backend_init(); }
    ~Backend() { llama_backend_free(); }
};
struct Session {
    std::unique_ptr<llama_context,decltype(&llama_free)> c;
    std::unique_ptr<llama_batch_ext,decltype(&llama_batch_ext_free)> b;
    explicit Session(llama_model *m,llama_context_params cp) :
        c(llama_init_from_model(m,cp),llama_free),
        b(c ? llama_batch_ext_init(c.get()) : nullptr,llama_batch_ext_free) {
        check(c && b,"context or batch allocation failed");
        check(llama_n_ctx(c.get()) >= cp.n_ctx && llama_n_batch(c.get()) == cp.n_batch &&
              llama_n_ubatch(c.get()) == cp.n_ubatch && llama_get_causal_attn(c.get()),
              "unexpected context/batch/causal mode");
    }
    void add(int i, int pos, int tok, bool output) {
        const int n=llama_batch_ext_add_token(b.get(),0,tok);
        llama_pos p=pos;
        check(n==i && llama_batch_ext_set_pos(b.get(),n,&p) &&
              llama_batch_ext_set_output_logits(b.get(),n,output),"token/position/logits mask error");
    }
    void decode() {
        int rc=llama_process(c.get(),LLAMA_PROCESS_TYPE_DECODE,b.get());
        if (rc) throw std::runtime_error("llama_process rc="+std::to_string(rc));
    }
    void prefill(const ids &input,const ids &pos) {
        llama_batch_ext_clear(b.get());
        for (int i=0;i<(int)input.size();++i)
            add(i,i,input[i],std::binary_search(pos.begin(),pos.end(),i));
        decode();
    }
    void step(int p,int tok) {
        llama_batch_ext_clear(b.get()); add(0,p,tok,true); decode();
    }
    const float *row(int batch_index,int nv) {
        // Positive index is the input slot, not the ordinal in the packed output array.
        const float *v=llama_get_logits_ith(c.get(),batch_index);
        check(v && std::all_of(v,v+nv,[](float a){return std::isfinite(a);}),"missing/nonfinite logits");
        return v;
    }
};
static int run(int argc,char **argv) {
#ifndef __linux__
    throw std::runtime_error("Linux cloud-only diagnostic");
#else
    check(argc==11,"usage: exporter eager|streamed|hostcache MODEL CACHE_MiB cpu|all UBATCH off|on INPUT_IDS FORCED_IDS POSITIONS STEPS");
    const std::string mode(argv[1]),device(argv[4]),lazy(argv[6]);
    const bool streamed=mode=="streamed";
    const bool hostcache=mode=="hostcache";
    const int cache=number(argv[3],4096),ub=number(argv[5],128),steps=number(argv[10],256);
    const ids in=parse(argv[7],256), forced=parse(argv[8],256), positions=parse(argv[9],16);
    const int end=int(in.size())-1;
    check(((streamed || hostcache) && cache>0) || (mode=="eager" && cache==0),"mode/cache mismatch");
    check((device=="cpu" || device=="all") && (lazy=="on" || lazy=="off"),"device/lazy mismatch");
    check(ub>0 && steps>0 && std::is_sorted(positions.begin(),positions.end()) &&
          std::adjacent_find(positions.begin(),positions.end())==positions.end() &&
          std::binary_search(positions.begin(),positions.end(),end) &&
          positions.back() < int(in.size()+forced.size()),"bad geometry/position list; include final input position");
    const char *preflight=std::getenv("A1_CLOUD_PREFLIGHT");
    check(preflight && !std::strcmp(preflight,"budget-and-build-verified"),"missing coordinator preflight");
    const char *ledger=std::getenv("LLAMA_BOOM_IO_LEDGER");
    check(ledger && *ledger && !std::filesystem::exists(ledger),"need a fresh loader ledger path");
    check(setenv("LLAMA_BOOM_STREAM_EXPERTS",streamed?"1":"0",1)==0 &&
          setenv("LLAMA_BOOM_IO_FAIL_CLOSED","1",1)==0,"could not fix mode");
    Backend be;
    auto mp=llama_model_default_params();
    mp.load_mode=LLAMA_LOAD_MODE_DIRECT_IO;
    mp.lazy_mode=lazy=="off"?LLAMA_LAZY_MODE_OFF:LLAMA_LAZY_MODE_ON;
    mp.n_gpu_layers=device=="cpu"?0:-1;
    static const std::string moe_cpu_pattern = "blk\\.\\d+\\.ffn_(up|down|gate_up|gate)_(ch|)exps";
    static const llama_model_tensor_buft_override moe_cpu_overrides[] = {
        { moe_cpu_pattern.c_str(), ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };
    const bool host_experts=std::getenv("A1_HOST_EXPERTS")!=nullptr && std::string(std::getenv("A1_HOST_EXPERTS"))=="1";
    if (host_experts || hostcache) {
        mp.tensor_buft_overrides=moe_cpu_overrides;
    }
    mp.load_mtp=false;mp.progress_callback=nullptr;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> m(llama_model_load_from_file(argv[2],mp),llama_model_free);
    check(m && std::filesystem::is_regular_file(ledger) && std::filesystem::file_size(ledger)>0,"no verified loader ledger");
    auto *vocab=llama_model_get_vocab(m.get()); check(vocab!=nullptr,"no vocabulary");
    const int nv=llama_vocab_n_tokens(vocab);
    check(nv>0 && nv<=300000 && *std::max_element(in.begin(),in.end())<nv &&
          *std::max_element(forced.begin(),forced.end())<nv,"out-of-range token or vocabulary");
    auto cp=llama_context_default_params();
    cp.n_ctx=512;cp.n_batch=std::max(int(in.size()),ub);cp.n_ubatch=ub;cp.n_seq_max=1;
    cp.n_threads=cp.n_threads_batch=1;
    cp.samplers=nullptr;cp.n_samplers=0;cp.embeddings=false;
    cp.moe_cache_size=size_t(cache)*1024*1024;cp.moe_cache_cpu_share=0;
    cp.n_outputs_max=std::min(uint32_t(positions.size()),cp.n_batch);
    cp.n_outputs_max_per_seq=cp.n_outputs_max;
    std::vector<std::vector<float>> values;
    ids generated;
    {
        Session a(m.get(),cp);
        a.prefill(in,positions);
        auto save=[&](int i) {
            const float *row=a.row(i,nv); values.emplace_back(row,row+nv);
        };
        for (int p:positions) if (p<=end) save(p);
        for (int j=0;j<int(forced.size());++j) {
            const int p=end+1+j;
            a.step(p,forced[j]);
            if (std::binary_search(positions.begin(),positions.end(),p)) save(0);
        }
        check(values.size()==positions.size(),"missing rows");
    }
    {
        // Fresh context, no sampler state or prefix-cache sharing. Same prompt mask.
        Session b(m.get(),cp);b.prefill(in,positions);
        for (int j=0;j<steps;++j) {
            if (j) b.step(end+j,generated.back());
            const float *r=b.row(j?0:end,nv);
            const int arg=int(std::max_element(r,r+nv)-r);
            check(j+1==steps || !llama_vocab_is_eog(vocab,arg),"early EOG; incomplete greedy trace");
            generated.push_back(arg);
        }
    }
    std::cout.imbue(std::locale::classic());
    std::cout<<std::setprecision(std::numeric_limits<float>::max_digits10);
    std::cout<<"{\"schema\":\"a1.raw.v1\",\"execution\":\""<<mode<<"\",\"device_requested\":\""<<device
             <<"\",\"lazy\":\""<<lazy<<"\",\"host_experts\":"<<((host_experts || hostcache)?"true":"false")<<",\"cache_mib\":"<<cache<<",\"ubatch\":"<<ub
             <<",\"batch\":"<<cp.n_batch<<",\"vocab_size\":"<<nv<<",\"case\":{\"input_ids\":";
    emit(in); std::cout<<",\"forced_ids\":";emit(forced);std::cout<<",\"generated_ids\":";emit(generated);
    std::cout<<",\"logits\":[";
    for (size_t i=0;i<positions.size();++i) {
        std::cout << (i?",":"") << "{\"position\":"<<positions[i]<<",\"values\":";
        emit(values[i]);std::cout << '}';
    }
    std::cout << "]}}\n" << std::flush;
    check(std::cout.good(),"output write failed");
    return 0;
#endif
}
int main(int argc,char **argv) {
    try {return run(argc,argv);}
    catch(const std::exception &e) {std::cerr<<"rejected: "<<e.what()<<'\n';return 2;}
}
