// concurrent multi-sequence populated decode measurement: real execution, not allocation probe

#include "../src/llama-ext.h"

#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <vector>

static double now_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static long rss_bytes() {
    FILE * f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long v = -1;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "VmRSS: %ld kB", &v) == 1) { v *= 1024; break; }
    }
    fclose(f);
    return v;
}

static bool decode_tokens(llama_context * ctx, const std::vector<llama_token> & tokens, llama_pos pos0, llama_seq_id seq_id, bool logits) {
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    for (size_t i = 0; i < tokens.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, seq_id, tokens[i]);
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

// one decode step with one token per active sequence in a single batch
static bool decode_step_multi(llama_context * ctx, const std::vector<llama_token> & toks, llama_pos pos, bool logits) {
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    for (size_t s = 0; s < toks.size(); ++s) {
        const int32_t idx = llama_batch_ext_add_token(batch, (llama_seq_id) s, toks[s]);
        if (idx < 0) { llama_batch_ext_free(batch); return false; }
        const llama_pos pos4[4] = { pos, pos, pos, 0 };
        if (!llama_batch_ext_set_pos(batch, idx, pos4)) { llama_batch_ext_free(batch); return false; }
        if (!llama_batch_ext_set_output_logits(batch, idx, logits)) { llama_batch_ext_free(batch); return false; }
    }
    const int err = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_batch_ext_free(batch);
    return err == 0;
}

int main(int argc, char ** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "usage: %s MODEL CTX_TOKENS N_SEQ DECODE_STEPS THREADS\n", argv[0]);
        return 2;
    }
    const int ctx_tokens = std::atoi(argv[2]);
    const int n_seq = std::atoi(argv[3]);
    const int decode_steps = std::atoi(argv[4]);
    const int threads = std::atoi(argv[5]);
    if (ctx_tokens < 512 || n_seq <= 0 || decode_steps <= 0 || threads <= 0) {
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
        if (packed) { unsetenv("LLAMA_QSA_PACKED_DISABLE"); } else { setenv("LLAMA_QSA_PACKED_DISABLE", "1", 1); }
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = (ctx_tokens + decode_steps + 16)*n_seq;
        cparams.n_batch = 512;
        cparams.n_ubatch = 512;
        cparams.n_seq_max = n_seq;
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
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<std::vector<float>> dense_steps;
    std::vector<double> step_parity;
    std::vector<float> dense_logits;
    double parity_max_abs = -1.0;
    int parity_bitwise = 0;
    int parity_count = 0;
    std::printf("{");
    for (int mode = 0; mode < 2; ++mode) {
        const bool packed = mode == 1;
        llama_context * ctx = make_ctx(packed);
        ok = ctx != nullptr && ok;
        const long rss0 = rss_bytes();

        const double t0 = now_seconds();
        for (int s = 0; s < n_seq; ++s) {
            for (int pos = 0; pos < ctx_tokens; pos += 512) {
                const int len = std::min(512, ctx_tokens - pos);
                std::vector<llama_token> chunk(prompt.begin() + pos, prompt.begin() + pos + len);
                ok = decode_tokens(ctx, chunk, pos, s, false) && ok;
            }
        }
        const double prefill = now_seconds() - t0;
        const long rss_prefill = rss_bytes();

        std::vector<double> times;
        for (int i = 0; i < decode_steps; ++i) {
            std::vector<llama_token> toks(n_seq);
            for (int s = 0; s < n_seq; ++s) toks[s] = 1 + (i*19 + s*7)%127;
            const double d0 = now_seconds();
            ok = decode_step_multi(ctx, toks, ctx_tokens + i, true) && ok;
            times.push_back(now_seconds() - d0);
            std::vector<float> cur;
            double step_max = 0.0;
            for (int row = 0; row < n_seq; ++row) {
                const float * lg = llama_get_logits_ith(ctx, row);
                if (!lg) { ok = false; continue; }
                cur.insert(cur.end(), lg, lg + n_vocab);
            }
            if (!packed) {
                dense_steps.push_back(cur);
                step_parity.push_back(-1.0);
            } else if ((int) dense_steps.size() > i) {
                const auto & ref = dense_steps[i];
                for (size_t v = 0; v < cur.size() && v < ref.size(); ++v) {
                    const double d = std::fabs((double) cur[v] - ref[v]);
                    if (d > step_max) step_max = d;
                    if (d > parity_max_abs) parity_max_abs = d;
                    if (cur[v] == ref[v]) parity_bitwise++;
                    parity_count++;
                }
                step_parity.push_back(step_max);
            }
        }
        const long rss_decode = rss_bytes();

        std::sort(times.begin(), times.end());
        double sum = 0.0;
        for (double v : times) sum += v;
        const double mean = times.empty() ? 0.0 : sum/times.size();
        const double median = times.empty() ? 0.0 : times[times.size()/2];
        const double mx = times.empty() ? 0.0 : times.back();

        std::printf("%s\"%s\":{\"prefill_seconds\":%.6f,\"step_mean_seconds\":%.9f,\"step_median_seconds\":%.9f,\"step_max_seconds\":%.9f,\"rss_delta_prefill_bytes\":%ld,\"rss_delta_decode_bytes\":%ld,\"tokens_per_step\":%d}",
                mode ? "," : "", packed ? "packed" : "dense", prefill, mean, median, mx,
                rss_prefill - rss0, rss_decode - rss_prefill, n_seq);
        llama_free(ctx);
    }
    std::printf("\n");
    std::printf("{\"step_parity_max_abs\":[");
    bool first = true;
    for (size_t i = 0; i < step_parity.size(); ++i) {
        if (step_parity[i] < 0.0) continue;
        std::printf("%s%.9e", first ? "" : ",", step_parity[i]);
        first = false;
    }
    std::printf("],\"logits_parity_max_abs\":%.9e,\"logits_parity_bitwise\":%d,\"logits_parity_count\":%d,\"ctx_tokens\":%d,\"n_seq\":%d,\"decode_steps\":%d,\"threads\":%d,\"ok\":%s}\n",
            parity_max_abs, parity_bitwise, parity_count, ctx_tokens, n_seq, decode_steps, threads, ok ? "true" : "false");

    llama_model_free(model);
    llama_backend_free();
    unsetenv("LLAMA_QSA_PACKED_DISABLE");
    return ok ? 0 : 1;
}
