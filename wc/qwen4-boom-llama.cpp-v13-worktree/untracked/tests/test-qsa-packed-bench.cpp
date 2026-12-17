#include "../src/llama-ext.h"
#include "../src/llama-memory.h"

#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

static bool decode_tokens(llama_context * ctx, const std::vector<llama_token> & tokens, llama_pos pos0, llama_seq_id seq_id, bool logits) {
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    for (size_t i = 0; i < tokens.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, seq_id, tokens[i]);
        if (idx < 0) {
            llama_batch_ext_free(batch);
            return false;
        }
        const llama_pos p = pos0 + (llama_pos) i;
        const llama_pos pos[4] = { p, p, p, 0 };
        if (!llama_batch_ext_set_pos(batch, idx, pos) || !llama_batch_ext_set_output_logits(batch, idx, logits && i + 1 == tokens.size())) {
            llama_batch_ext_free(batch);
            return false;
        }
    }
    const int err = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_batch_ext_free(batch);
    return err == 0;
}

static double now_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char ** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s MODEL CTX_TOKENS DECODE_STEPS THREADS\n", argv[0]);
        return 2;
    }
    const int ctx_tokens = std::atoi(argv[2]);
    const int decode_steps = std::atoi(argv[3]);
    const int threads = std::atoi(argv[4]);
    if (ctx_tokens < 1024 || decode_steps <= 0 || threads <= 0) {
        return 2;
    }

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (!model) {
        return 1;
    }

    auto make_ctx = [&](bool packed) {
        if (packed) {
            unsetenv("LLAMA_QSA_PACKED_DISABLE");
        } else {
            setenv("LLAMA_QSA_PACKED_DISABLE", "1", 1);
        }
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = ctx_tokens + decode_steps + 16;
        cparams.n_batch = 512;
        cparams.n_ubatch = 512;
        cparams.n_seq_max = 1;
        cparams.n_rs_seq = 32;
        cparams.kv_unified = true;
        cparams.n_threads = threads;
        cparams.n_threads_batch = threads;
        return llama_init_from_model(model, cparams);
    };

    std::vector<llama_token> prompt(ctx_tokens);
    for (int i = 0; i < ctx_tokens; ++i) {
        prompt[i] = 1 + (i*17 + i/7)%127;
    }

    bool ok = true;
    double dense_prefill = 0.0;
    double packed_prefill = 0.0;
    std::vector<double> dense_times;
    std::vector<double> packed_times;

    for (int mode = 0; mode < 2; ++mode) {
        const bool packed = mode == 1;
        llama_context * ctx = make_ctx(packed);
        ok = ctx != nullptr && ok;
        const double t0 = now_seconds();
        for (int pos = 0; pos < ctx_tokens; pos += 512) {
            const int len = std::min(512, ctx_tokens - pos);
            std::vector<llama_token> chunk(prompt.begin() + pos, prompt.begin() + pos + len);
            ok = decode_tokens(ctx, chunk, pos, 0, false) && ok;
        }
        const double prefill = now_seconds() - t0;
        std::vector<double> times;
        for (int i = 0; i < decode_steps; ++i) {
            const llama_token tok = 1 + (i*19)%127;
            const double d0 = now_seconds();
            ok = decode_tokens(ctx, {tok}, ctx_tokens + i, 0, true) && ok;
            times.push_back(now_seconds() - d0);
        }
        if (packed) {
            packed_prefill = prefill;
            packed_times = times;
        } else {
            dense_prefill = prefill;
            dense_times = times;
        }
        llama_free(ctx);
    }

    auto summarize = [](std::vector<double> x) {
        std::sort(x.begin(), x.end());
        double sum = 0.0;
        for (double v : x) sum += v;
        return std::vector<double>{x.empty() ? 0.0 : sum/x.size(), x.empty() ? 0.0 : x[x.size()/2], x.empty() ? 0.0 : x.back()};
    };
    const auto ds = summarize(dense_times);
    const auto ps = summarize(packed_times);
    std::printf("{\"ctx_tokens\":%d,\"decode_steps\":%d,\"threads\":%d,\"dense\":{\"prefill_seconds\":%.6f,\"decode_mean_seconds\":%.9f,\"decode_median_seconds\":%.9f,\"decode_max_seconds\":%.9f},\"packed\":{\"prefill_seconds\":%.6f,\"decode_mean_seconds\":%.9f,\"decode_median_seconds\":%.9f,\"decode_max_seconds\":%.9f},\"ok\":%s}\n",
            ctx_tokens, decode_steps, threads, dense_prefill, ds[0], ds[1], ds[2], packed_prefill, ps[0], ps[1], ps[2], ok ? "true" : "false");

    llama_model_free(model);
    llama_backend_free();
    unsetenv("LLAMA_QSA_PACKED_DISABLE");
    return ok ? 0 : 1;
}
