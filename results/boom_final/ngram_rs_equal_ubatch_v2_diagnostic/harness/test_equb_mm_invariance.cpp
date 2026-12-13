#include "llama-ext.h"
#include "llama.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static bool decode_tokens(llama_context * ctx, const std::vector<llama_token> & tokens, llama_pos pos0, llama_seq_id seq_id) {
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    for (size_t i = 0; i < tokens.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, seq_id, tokens[i]);
        if (idx < 0) {
            llama_batch_ext_free(batch);
            return false;
        }
        const llama_pos p = pos0 + (llama_pos) i;
        const llama_pos pos[4] = { p, p, p, 0 };
        if (!llama_batch_ext_set_pos(batch, idx, pos) || !llama_batch_ext_set_output_logits(batch, idx, i + 1 == tokens.size())) {
            llama_batch_ext_free(batch);
            return false;
        }
    }
    const int err = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_batch_ext_free(batch);
    return err == 0;
}

static bool decode_chunks(llama_context * ctx, const std::vector<llama_token> & tokens, const std::vector<int> & chunks) {
    size_t pos = 0;
    for (int chunk : chunks) {
        if (chunk <= 0 || pos + (size_t) chunk > tokens.size()) return false;
        std::vector<llama_token> part(tokens.begin() + pos, tokens.begin() + pos + chunk);
        if (!decode_tokens(ctx, part, (llama_pos) pos, 0)) return false;
        pos += chunk;
    }
    return pos == tokens.size();
}

static std::vector<float> logits_copy(llama_context * ctx, int n_vocab) {
    const float * src = llama_get_logits_ith(ctx, -1);
    if (!src) return {};
    std::vector<float> out(n_vocab);
    memcpy(out.data(), src, sizeof(float)*n_vocab);
    return out;
}

struct cmp_result {
    int bitwise = 0;
    int total = 0;
    int first = -1;
    double max_abs = -1.0;
    uint32_t ua = 0, ub = 0;
};

static cmp_result compare_logits(const std::vector<float> & a, const std::vector<float> & b) {
    cmp_result r;
    r.total = (int) std::min(a.size(), b.size());
    for (int i = 0; i < r.total; ++i) {
        uint32_t ua, ub;
        memcpy(&ua, &a[i], 4); memcpy(&ub, &b[i], 4);
        if (ua == ub) r.bitwise++;
        else if (r.first < 0) { r.first = i; r.ua = ua; r.ub = ub; }
        const double d = fabs((double) a[i] - (double) b[i]);
        if (d > r.max_abs) r.max_abs = d;
    }
    return r;
}

static void print_cmp(const char * name, const cmp_result & r) {
    std::printf("%s bitwise=%d/%d first_mismatch=%d max_abs=%.9g bits=%08x/%08x exact=%d\n",
        name, r.bitwise, r.total, r.first, r.max_abs, r.ua, r.ub, (int) (r.bitwise == r.total));
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s MODEL\n", argv[0]);
        return 2;
    }
    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = getenv("EQUB_NGL") ? atoi(getenv("EQUB_NGL")) : 999;
    if (getenv("EQUB_DIO")) mparams.load_mode = LLAMA_LOAD_MODE_DIRECT_IO;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (!model) return 1;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 64;
    cparams.n_batch = 2;
    cparams.n_ubatch = 2;
    cparams.n_seq_max = 1;
    cparams.n_rs_seq = 1;
    cparams.kv_unified = true;
    cparams.type_k = GGML_TYPE_F32;
    cparams.type_v = GGML_TYPE_F32;
    if (const char * env = getenv("EQUB_MOE_CACHE_MIB")) cparams.moe_cache_size = (size_t) atoi(env)*1024*1024;

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<llama_token> tokens(19);
    for (int i = 0; i < 19; ++i) tokens[i] = 1 + (i*7)%23;

    // reference production-normal composition at ub2: 2+2+...+1
    std::vector<int> ref_chunks;
    for (int n = 19; n > 2; n -= 2) ref_chunks.push_back(2);
    ref_chunks.push_back(1);
    // equality-trimmed composition: 1+2+...+2, the odd-prefill witness
    std::vector<int> trim_chunks(1, 1);
    for (int n = 18; n > 0; n -= 2) trim_chunks.push_back(2);

    llama_context * ref = llama_init_from_model(model, cparams);
    if (!ref) return 1;
    const bool ref_ok = decode_chunks(ref, tokens, ref_chunks);
    const std::vector<float> ref_logits = logits_copy(ref, n_vocab);
    std::printf("reference chunks=2+...+1 ok=%d vocab=%d\n", (int) ref_ok, n_vocab);

    // C1: pure batch-composition invariance, no rollback.
    {
        llama_context * ctx = llama_init_from_model(model, cparams);
        const bool ok = ctx && decode_chunks(ctx, tokens, trim_chunks);
        const std::vector<float> got = logits_copy(ctx, n_vocab);
        print_cmp("C1 composition len19 trim1+2s vs ref", compare_logits(ref_logits, got));
        std::printf("C1 ok=%d\n", (int) ok);
        if (ctx) llama_free(ctx);
    }

    // T1-style in-coverage rollback r=1 after trimmed composition; redecode final token.
    {
        llama_context * ctx = llama_init_from_model(model, cparams);
        bool ok = ctx && decode_chunks(ctx, tokens, trim_chunks);
        bool rm = false, redo = false;
        if (ok) {
            rm = llama_memory_seq_rm(llama_get_memory(ctx), 0, 18, -1);
            redo = rm && decode_tokens(ctx, {tokens[18]}, 18, 0);
        }
        const std::vector<float> got = logits_copy(ctx, n_vocab);
        print_cmp("T1 rollback r1 len19 trimmed vs ref", compare_logits(ref_logits, got));
        std::printf("T1 ok=%d rm=%d redecode=%d\n", (int) ok, (int) rm, (int) redo);
        if (ctx) llama_free(ctx);
    }

    // Owner-shaped exactly-K verification ubatch: process pos0..1 as one len2 batch, rollback r1, redecode pos1.
    {
        llama_context * ctx = llama_init_from_model(model, cparams);
        bool ok = ctx && decode_tokens(ctx, {tokens[0], tokens[1]}, 0, 0);
        const std::vector<float> before = logits_copy(ctx, n_vocab);
        bool rm = ok && llama_memory_seq_rm(llama_get_memory(ctx), 0, 1, -1);
        bool redo = rm && decode_tokens(ctx, {tokens[1]}, 1, 0);
        const std::vector<float> got = logits_copy(ctx, n_vocab);
        print_cmp("T1 exactK len2 rollback r1 self-repeat", compare_logits(before, got));
        std::printf("T1K ok=%d rm=%d redecode=%d\n", (int) ok, (int) rm, (int) redo);
        if (ctx) llama_free(ctx);
    }

    // T4-style outside-coverage control: after a len2 final ubatch, rollback r2 must fail closed.
    {
        llama_context * ctx = llama_init_from_model(model, cparams);
        bool ok = ctx && decode_chunks(ctx, tokens, trim_chunks);
        bool rm2 = ok && llama_memory_seq_rm(llama_get_memory(ctx), 0, 17, -1);
        std::printf("T4 rollback r2 outside depth1 coverage rm=%d expected_fail=%d\n", (int) rm2, (int) !rm2);
        if (ctx) llama_free(ctx);
    }

    llama_free(ref);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
