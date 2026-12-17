// cache-type quantization feasibility probe: per-logit deviation vs f16 baseline

#include "../src/llama-ext.h"

#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static bool decode_tokens(llama_context * ctx, const std::vector<llama_token> & tokens, llama_pos pos0, bool logits) {
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    for (size_t i = 0; i < tokens.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        if (idx < 0) { llama_batch_ext_free(batch); return false; }
        const llama_pos p = pos0 + (llama_pos) i;
        const llama_pos pos[4] = { p, p, p, 0 };
        if (!llama_batch_ext_set_pos(batch, idx, pos)) { llama_batch_ext_free(batch); return false; }
        if (!llama_batch_ext_set_output_logits(batch, idx, logits && i + 1 == tokens.size())) { llama_batch_ext_free(batch); return false; }
    }
    const int err = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_batch_ext_free(batch);
    return err == 0;
}

static ggml_type parse_type(const char * s) {
    if (!strcmp(s, "f16")) return GGML_TYPE_F16;
    if (!strcmp(s, "f32")) return GGML_TYPE_F32;
    if (!strcmp(s, "q8_0")) return GGML_TYPE_Q8_0;
    if (!strcmp(s, "q4_0")) return GGML_TYPE_Q4_0;
    if (!strcmp(s, "q4_1")) return GGML_TYPE_Q4_1;
    if (!strcmp(s, "q5_0")) return GGML_TYPE_Q5_0;
    if (!strcmp(s, "q5_1")) return GGML_TYPE_Q5_1;
    return GGML_TYPE_COUNT;
}

static bool run_ctx(llama_model * model, int ctx_tokens, ggml_type ctk, ggml_type ctv, std::vector<float> & out_logits) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = ctx_tokens + 32;
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    cparams.n_seq_max = 1;
    cparams.n_rs_seq = 32;
    cparams.kv_unified = true;
    cparams.n_threads = 8;
    cparams.n_threads_batch = 8;
    cparams.type_k = ctk;
    cparams.type_v = ctv;
    cparams.flash_attn_type = (ggml_is_quantized(ctk) || ggml_is_quantized(ctv)) ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        return false;
    }

    bool ok = true;
    for (int pos = 0; pos < ctx_tokens && ok; pos += 512) {
        const int len = std::min(512, ctx_tokens - pos);
        std::vector<llama_token> chunk(len);
        for (int i = 0; i < len; ++i) chunk[i] = 1 + ((pos + i)*17 + (pos+i)/7)%127;
        ok = decode_tokens(ctx, chunk, pos, pos + len >= ctx_tokens) && ok;
    }

    const float * lg = llama_get_logits_ith(ctx, -1);
    if (ok && lg) {
        const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
        out_logits.assign(lg, lg + nv);
    } else {
        ok = false;
    }
    llama_free(ctx);
    return ok;
}

int main(int argc, char ** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s MODEL CTX_TOKENS TYPE_K TYPE_V\n", argv[0]);
        return 2;
    }
    const int ctx_tokens = std::atoi(argv[2]);
    const ggml_type tk = parse_type(argv[3]);
    const ggml_type tv = parse_type(argv[4]);
    if (tk == GGML_TYPE_COUNT || tv == GGML_TYPE_COUNT) {
        return 2;
    }

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (!model) {
        return 1;
    }

    std::vector<float> base, mine;
    const bool ok_base = run_ctx(model, ctx_tokens, GGML_TYPE_F16, GGML_TYPE_F16, base);
    const bool ok_mine = run_ctx(model, ctx_tokens, tk, tv, mine);

    double max_abs = -1.0;
    double mean_abs = 0.0;
    int bitwise = 0;
    if (ok_base && ok_mine && base.size() == mine.size() && !base.empty()) {
        for (size_t i = 0; i < base.size(); ++i) {
            const double d = std::fabs((double) base[i] - mine[i]);
            if (d > max_abs) max_abs = d;
            mean_abs += d;
            if (base[i] == mine[i]) bitwise++;
        }
        mean_abs /= base.size();
    }

    std::printf("{\"type_k\":\"%s\",\"type_v\":\"%s\",\"baseline_ok\":%s,\"decode_ok\":%s,\"ctx_tokens\":%d,\"logits_max_abs_vs_f16\":%.9e,\"logits_mean_abs_vs_f16\":%.9e,\"logits_bitwise\":%d,\"logits_count\":%d}\n",
            argv[3], argv[4], ok_base ? "true" : "false", ok_mine ? "true" : "false", ctx_tokens, max_abs, mean_abs, bitwise, (int) base.size());

    llama_model_free(model);
    llama_backend_free();
    return (ok_base && ok_mine) ? 0 : 1;
}
