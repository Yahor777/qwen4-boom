// logits comparison harness: decode prompt tokens, print logits stats at final position
#include "llama.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <string>
int main(int argc,char**argv){
    if(argc<3){fprintf(stderr,"usage: logit_cmp model prompt\n");return 1;}
    llama_backend_init();
    auto mp=llama_model_default_params();
    llama_model* mdl=llama_model_load_from_file(argv[1],mp);
    if(!mdl){fprintf(stderr,"load fail\n");return 1;}
    auto cp=llama_context_default_params();
    cp.n_ctx=512; cp.n_ubatch=512; cp.n_batch=512;
    llama_context* ctx=llama_init_from_model(mdl,cp);
    if(!ctx){fprintf(stderr,"ctx fail\n");return 1;}
    const llama_vocab* v=llama_model_get_vocab(mdl);
    std::string text=argv[2];
    int nt=llama_tokenize(v,text.c_str(),text.size(),nullptr,0,true,true);
    if(nt<0)nt=-nt;
    std::vector<llama_token> toks(nt);
    llama_tokenize(v,text.c_str(),text.size(),toks.data(),nt,true,true);
    llama_tokenize(v,text.c_str(),text.size(),toks.data(),nt,true,true);
    llama_batch b=llama_batch_get_one(toks.data(),nt);
    if(llama_decode(ctx,b)!=0){fprintf(stderr,"decode fail\n");return 1;}
    float* lg=llama_get_logits(ctx);
    int nv=llama_vocab_n_tokens(v);
    int idx=(nt-1)*nv;
    printf("n_vocab %d\n",nv);
    // print all logits hex for exact comparison
    FILE* f=fopen(argv[3],"wb");
    fwrite(lg+idx,4,nv,f);
    fclose(f);
    // argmax
    int am=0; for(int i=1;i<nv;i++) if(lg[idx+i]>lg[idx+am]) am=i;
    printf("argmax %d val %f\n",am,lg[idx+am]);
    llama_free(ctx); llama_model_free(mdl); llama_backend_free();
    return 0;
}
