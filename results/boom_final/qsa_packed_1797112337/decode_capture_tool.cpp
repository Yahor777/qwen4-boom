// decode-time indexer selection capture: prefill a prompt then decode token-by-token
// with the qcap eval hook capturing indexer_score per decode step (dense path, packed disabled).
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>

#include "/tmp/qcap-hook.h"

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: decode_capture model prompt_text [n_decode]\n"); return 1; }
    const char * model_path = argv[1];
    const char * prompt = argv[2];
    int n_decode = argc > 3 ? atoi(argv[3]) : 64;

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 2048;
    cparams.n_batch = 512;
    cparams.cb_eval = qcap_eval_hook;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "ctx init failed\n"); return 1; }

    std::vector<llama_token> toks(4096);
    int n = llama_tokenize(vocab, prompt, strlen(prompt), toks.data(), toks.size(), true, false);
    toks.resize(n);
    fprintf(stderr, "prefill tokens %d\n", n);

    llama_batch batch = llama_batch_get_one(toks.data(), n);
    if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "prefill decode failed\n"); return 1; }

    // decode steps: greedy token-by-token, batch size 1 - acceptance-relevant locality
    int pos = n;
    for (int step = 0; step < n_decode; ++step) {
        // greedy: argmax over logits of last position
        float * logits = llama_get_logits(ctx);
        int nv = llama_vocab_n_tokens(vocab);
        int best = 0; float bv = logits[0];
        for (int v = 1; v < nv; ++v) if (logits[v] > bv) { bv = logits[v]; best = v; }
        llama_token next = best;
        llama_batch one = llama_batch_get_one(&next, 1);
        if (llama_decode(ctx, one) != 0) { fprintf(stderr, "decode step %d failed\n", step); return 1; }
        pos++;
    }
    fprintf(stderr, "decode complete %d steps\n", n_decode);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
