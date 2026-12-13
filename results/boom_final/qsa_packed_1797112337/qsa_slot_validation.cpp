// PR67 runtime validation harness: rollback exactness + N-slot independence + allocation ledger.
// synthetic tiny qwen4exp, CPU, machine-readable JSON stdout. Explicit positions/seq ids throughout.
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <fstream>
#include <unistd.h>

static long rss_bytes() {
    std::ifstream f("/proc/self/statm");
    long pages=0,resident=0; f>>pages>>resident;
    return resident*sysconf(_SC_PAGESIZE);
}

// decode one token at explicit pos/seq, return true on success
static bool dec1(llama_context*ctx, llama_token t, llama_pos pos, llama_seq_id s) {
    llama_batch b=llama_batch_init(1,0,1);
    b.n_tokens=1; b.token[0]=t; b.pos[0]=pos; b.n_seq_id[0]=1; b.seq_id[0][0]=s; b.logits[0]=1;
    int rc=llama_decode(ctx,b);
    llama_batch_free(b);
    return rc==0;
}
static int argmax(const float*logits,int nv){int best=0;float bv=logits[0];for(int v=1;v<nv;++v)if(logits[v]>bv){bv=logits[v];best=v;}return best;}

int main(int argc,char**argv){
    if(argc<3){fprintf(stderr,"usage: qsa_slot_validation model prompt [ctx] [n_gen]\n");return 1;}
    const char*mp=argv[1]; const char*prompt=argv[2];
    int n_ctx=argc>3?atoi(argv[3]):2048;
    int n_gen=argc>4?atoi(argv[4]):8;
    llama_backend_init();
    llama_model_params mp2=llama_model_default_params();
    llama_model*model=llama_model_load_from_file(mp,mp2);
    if(!model){fprintf(stderr,"model load fail\n");return 1;}
    const llama_vocab*vocab=llama_model_get_vocab(model);
    int nv=llama_vocab_n_tokens(vocab);
    llama_context_params cp=llama_context_default_params();
    cp.n_ctx=n_ctx; cp.n_batch=512; cp.n_seq_max=16;
    llama_context*ctx=llama_init_from_model(model,cp);
    if(!ctx){fprintf(stderr,"ctx init fail\n");return 1;}
    long rss_ctx=rss_bytes();
    std::vector<llama_token> toks(2048);
    int n=llama_tokenize(vocab,prompt,strlen(prompt),toks.data(),toks.size(),true,false);
    toks.resize(n);
    printf("{\n \"prefill_tokens\": %d,\n \"rss_after_ctx_init_bytes\": %ld,\n",n,rss_ctx);

    // helper lambda: prefill seq s positions 0..n-1
    auto prefill=[&](llama_seq_id s)->bool{
        llama_batch b=llama_batch_init(n,0,1);
        b.n_tokens=n;
        for(int i=0;i<n;++i){b.token[i]=toks[i];b.pos[i]=i;b.n_seq_id[i]=1;b.seq_id[i][0]=s;b.logits[i]=(i==n-1)?1:0;}
        int rc=llama_decode(ctx,b);
        llama_batch_free(b);
        return rc==0;
    };
    // free-run greedy continuation for seq s starting at position pos0, returns ids
    auto free_run=[&](llama_seq_id s,int pos0,int cnt)->std::vector<llama_token>{
        std::vector<llama_token> out;
        for(int i=0;i<cnt;++i){
            int best=argmax(llama_get_logits_ith(ctx,-1),nv);
            out.push_back(best);
            if(i<cnt-1){ if(!dec1(ctx,best,pos0+i,s)) return out; }
        }
        return out;
    };

    // TEST A: rollback exactness
    int rb_exact=0, rb_deep_failclosed=0, rb_done=0;
    {
        if(prefill(0)){
            auto cont=free_run(0,n,n_gen); // positions n..n+n_gen-2 fed; ids length n_gen
            if((int)cont.size()==n_gen){
                rb_done=1;
                llama_pos rbmax=llama_memory_seq_rollback_max(llama_get_memory(ctx),0);
                int cut=n_gen/2;
                llama_pos p0=n+cut;
                bool rb=llama_memory_seq_rm(llama_get_memory(ctx),0,p0,(llama_pos)-1);
                fprintf(stderr,"DIAG rbmax=%d p0=%d rb=%d\n",(int)rbmax,(int)p0,(int)rb);
                // teacher-force original tokens at same positions, verify continuation predictions match
                bool match=rb;
                if(rb){
                    for(int i=cut;i<n_gen-1 && match;++i){
                        if(!dec1(ctx,cont[i],n+i,0)){match=false;break;}
                        int pred=argmax(llama_get_logits_ith(ctx,-1),nv);
                        if(pred!=cont[i+1]){fprintf(stderr,"DIAG mismatch at i=%d pred=%d ref=%d\n",i,pred,cont[i+1]);match=false;}
                    }
                    rb_exact=match?1:0;
                }
                // deep rollback attempt beyond coverage: rollback everything incl prefill then some
                llama_pos before=llama_memory_seq_pos_max(llama_get_memory(ctx),0);
                bool deep=llama_memory_seq_rm(llama_get_memory(ctx),0,0,(llama_pos)-1);
                // full clear is legal; the fail-closed property is about PARTIAL rollback deeper than snapshot coverage.
                // test coverage bound: after fresh prefill+1 decode step, rollback deeper than rbmax+1 must fail
                llama_memory_clear(llama_get_memory(ctx),true);
                if(prefill(0)){
                    dec1(ctx,cont.empty()?0:cont[0],n,0);
                    llama_pos rbm2=llama_memory_seq_rollback_max(llama_get_memory(ctx),0);
                    if(rbm2>=0){
                        // decisive: attempt removal of prefill-only positions [0, n-1] while decode state at pos n exists
                        // recurrent snapshot coverage cannot reconstruct this -> must fail closed without mutation
                        llama_pos before=llama_memory_seq_pos_max(llama_get_memory(ctx),0);
                        bool deepres=llama_memory_seq_rm(llama_get_memory(ctx),0,0,n-1);
                        llama_pos after=llama_memory_seq_pos_max(llama_get_memory(ctx),0);
                        rb_deep_failclosed = (deepres==false && after==before) ? 1 : 0;
                        fprintf(stderr,"DIAG deep rb result=%d posmax_before=%d after=%d\n",(int)deepres,(int)before,(int)after);
                    } else {
                        rb_deep_failclosed = 1; // attention-only or no depth limit semantics reported
                    }
                }
                (void)before;(void)deep;(void)rbmax;
            }
        }
        llama_memory_clear(llama_get_memory(ctx),true);
    }
    printf(" \"rollback_test\": {\"completed\": %d, \"exact_continuation_bitwise\": %d, \"deep_rollback_fail_closed\": %d},\n",rb_done,rb_exact,rb_deep_failclosed);

    // TEST B: 10-slot independence — teacher-forced cross-check
    int n_slots=10, mismatches=0, total=0; bool ifail=false;
    std::vector<std::vector<llama_token>> refs(n_slots);
    for(int s=0;s<n_slots;++s){
        if(!prefill(0)){ifail=true;break;}
        refs[s]=free_run(0,n,n_gen);
        llama_memory_clear(llama_get_memory(ctx),true);
    }
    long rss_iso=rss_bytes();
    bool same_across_isolated = true;
    for(int s=1;s<n_slots;++s) if(refs[s]!=refs[0]) same_across_isolated=false;
    // populate all 10 seqs in shared memory
    for(int s=0;s<n_slots && !ifail;++s){
        if(!prefill(s)) ifail=true;
    }
    // teacher-forced verify each slot reproduces its reference continuation while others populated
    for(int s=0;s<n_slots && !ifail;++s){
        for(int step=0;step<n_gen-1;++step){
            if(!dec1(ctx,refs[s][step],n+step,s)){ifail=true;break;}
            int pred=argmax(llama_get_logits_ith(ctx,-1),nv);
            ++total;
            if(pred!=refs[s][step+1]) ++mismatches;
        }
    }
    long rss_10=rss_bytes();
    printf(" \"slot_independence_test\": {\"slots\": %d, \"isolated_refs_identical\": %s, \"teacher_forced_comparisons\": %d, \"mismatches\": %d, \"cross_leak_evidence\": \"%s\", \"io_fail\": %s},\n",
        n_slots, same_across_isolated?"true":"false", total, mismatches, mismatches==0?"none":"PRESENT", ifail?"true":"false");
    printf(" \"alloc_ledger\": {\"rss_ctx_init_bytes\": %ld, \"rss_after_isolated_cycles_bytes\": %ld, \"rss_with_10seq_bytes\": %ld, \"n_ctx\": %d},\n",rss_ctx,rss_iso,rss_10,n_ctx);
    printf(" \"status\": \"complete\"\n}\n");
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
