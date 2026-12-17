// minimal repro for qwen4exp rollback semantics: recurrent snapshot ring,
// seq_pos_max tracking and M-RoPE batch consistency, dense-vs-packed parity

#include "../src/llama-ext.h"

#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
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
        if (!llama_batch_ext_set_pos(batch, idx, pos)) {
            llama_batch_ext_free(batch);
            return false;
        }
        if (!llama_batch_ext_set_output_logits(batch, idx, i + 1 == tokens.size())) {
            llama_batch_ext_free(batch);
            return false;
        }
    }
    const int err = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_batch_ext_free(batch);
    return err == 0;
}

struct scenario {
    const char * name;
    int prefill;      // tokens decoded in the first batch
    int second;       // tokens decoded in a second batch (0 = single batch only)
    int rollback_to;  // position to roll back to (exclusive removal start)
};

static ggml_type g_type_k = GGML_TYPE_F32;
static ggml_type g_type_v = GGML_TYPE_F32;

static ggml_type parse_type_opt(const char * s) {
    if (!strcmp(s, "f16")) return GGML_TYPE_F16;
    if (!strcmp(s, "f32")) return GGML_TYPE_F32;
    if (!strcmp(s, "q8_0")) return GGML_TYPE_Q8_0;
    if (!strcmp(s, "q4_0")) return GGML_TYPE_Q4_0;
    return GGML_TYPE_COUNT;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s MODEL [TYPE_K TYPE_V]\n", argv[0]);
        return 2;
    }

    if (argc == 4) {
        g_type_k = parse_type_opt(argv[2]);
        g_type_v = parse_type_opt(argv[3]);
        if (g_type_k == GGML_TYPE_COUNT || g_type_v == GGML_TYPE_COUNT) {
            return 2;
        }
    }

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (!model) {
        return 1;
    }

    const scenario scenarios[] = {
        { "single-batch-32-rollback-16", 32, 0, 16 },
        { "two-batch-16+16-rollback-16", 16, 16, 16 },
        { "single-batch-32-rollback-24", 32, 0, 24 },
        { "two-batch-16+16-rollback-30", 16, 16, 30 },
    };

    for (int packed_mode = 0; packed_mode < 2; ++packed_mode) {
        if (packed_mode) {
            unsetenv("LLAMA_QSA_PACKED_DISABLE");
        } else {
            setenv("LLAMA_QSA_PACKED_DISABLE", "1", 1);
        }
        for (const auto & sc : scenarios) {
            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx = 128;
            cparams.n_batch = 64;
            cparams.n_ubatch = 64;
            cparams.n_seq_max = 1;
            cparams.n_rs_seq = 32;
            cparams.kv_unified = true;
            cparams.type_k = g_type_k;
            cparams.type_v = g_type_v;
            if (ggml_is_quantized(g_type_k) || ggml_is_quantized(g_type_v)) {
                cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            }
            llama_context * ctx = llama_init_from_model(model, cparams);
            if (!ctx) {
                std::printf("mode=%s scenario=%s ERROR no ctx\n", packed_mode ? "packed" : "dense", sc.name);
                continue;
            }

            std::vector<llama_token> tokens(32);
            for (int i = 0; i < 32; ++i) {
                tokens[i] = 1 + i%17;
            }

            bool ok1 = true;
            if (sc.second == 0) {
                ok1 = decode_tokens(ctx, tokens, 0, 0);
            } else {
                std::vector<llama_token> head_tokens(tokens.begin(), tokens.begin() + sc.prefill);
                std::vector<llama_token> tail_tokens(tokens.begin() + sc.prefill, tokens.end());
                ok1 = decode_tokens(ctx, head_tokens, 0, 0) && decode_tokens(ctx, tail_tokens, sc.prefill, 0);
            }

            const llama_pos pos_before = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
            const llama_pos rb_max = llama_memory_seq_rollback_max(llama_get_memory(ctx), 0);
            const bool rm_ok = llama_memory_seq_rm(llama_get_memory(ctx), 0, sc.rollback_to, -1);
            const llama_pos pos_after = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);

            std::vector<llama_token> redecode(tokens.begin() + sc.rollback_to, tokens.end());
            const bool redecode_ok = decode_tokens(ctx, redecode, sc.rollback_to, 0);
            const llama_pos pos_final = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);

            // correctness control: compare final logits with a straight-through context
            double max_abs = -1.0;
            int n_bitwise = 0;
            if (redecode_ok) {
                llama_context * ref = llama_init_from_model(model, cparams);
                if (ref && decode_tokens(ref, tokens, 0, 0)) {
                    const float * la = llama_get_logits(ctx);
                    const float * lb = llama_get_logits(ref);
                    max_abs = 0.0;
                    for (int i = 0; i < 128; ++i) {
                        const double d = std::fabs((double) la[i] - (double) lb[i]);
                        if (d > max_abs) {
                            max_abs = d;
                        }
                        if (la[i] == lb[i]) {
                            n_bitwise++;
                        }
                    }
                }
                if (ref) {
                    llama_free(ref);
                }
            }

            std::printf("mode=%s scenario=%s prefill_ok=%d pos_before=%d rollback_max=%d rm=%d pos_after_rm=%d redecode=%d pos_final=%d logits_vs_straight max_abs=%.9g bitwise=%d/128\n",
                    packed_mode ? "packed" : "dense", sc.name, (int) ok1, pos_before, rb_max, (int) rm_ok,
                    pos_after, (int) redecode_ok, pos_final, max_abs, n_bitwise);

            llama_free(ctx);
        }
    }

    llama_model_free(model);
    llama_backend_free();
    return 0;
}
