// Diagnostic logits probe: compare serial decode with multi-token verification-style batching.
// This is not a model quality test; it measures numerical/path sensitivity of identical committed tokens.

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

static void fill_batch(llama_batch & batch, const std::vector<llama_token> & tokens, int start_pos, bool all_logits) {
    batch.n_tokens = (int32_t) tokens.size();
    for (int i = 0; i < batch.n_tokens; i++) {
        batch.token[i] = tokens[i];
        batch.pos[i] = start_pos + i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = all_logits || i == batch.n_tokens - 1;
    }
}

static bool decode_tokens(llama_context * ctx, const std::vector<llama_token> & tokens, int start_pos, bool all_logits) {
    llama_batch batch = llama_batch_init((int32_t) tokens.size(), 0, 1);
    fill_batch(batch, tokens, start_pos, all_logits);
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        std::fprintf(stderr, "llama_decode failed: %d\n", rc);
        return false;
    }
    return true;
}

static bool prefill(llama_context * ctx, const std::vector<llama_token> & tokens, int chunk) {
    for (int start = 0; start < (int) tokens.size(); start += chunk) {
        const int n = std::min(chunk, (int) tokens.size() - start);
        std::vector<llama_token> part(tokens.begin() + start, tokens.begin() + start + n);
        if (!decode_tokens(ctx, part, start, false)) {
            return false;
        }
    }
    return true;
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text, bool special) {
    const int n = -llama_tokenize(vocab, text.c_str(), text.size(), nullptr, 0, special, true);
    if (n <= 0) {
        throw std::runtime_error("tokenization failed");
    }
    std::vector<llama_token> out(n);
    if (llama_tokenize(vocab, text.c_str(), text.size(), out.data(), out.size(), special, true) < 0) {
        throw std::runtime_error("tokenization failed");
    }
    return out;
}

static int argmax(const std::vector<float> & x, int * second_out = nullptr, float * margin_out = nullptr) {
    int best = 0;
    int second = -1;
    for (int i = 1; i < (int) x.size(); i++) {
        if (x[i] > x[best]) {
            second = best;
            best = i;
        } else if (second < 0 || x[i] > x[second]) {
            second = i;
        }
    }
    if (second_out) *second_out = second;
    if (margin_out) *margin_out = second >= 0 ? x[best] - x[second] : std::numeric_limits<float>::infinity();
    return best;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s model.gguf [continuation_tokens]\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    const int continuation_tokens = argc > 2 ? std::atoi(argv[2]) : 8;

    llama_backend_init();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, model_params);
    if (!model) {
        std::fprintf(stderr, "failed to load model\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    const std::string prompt = "Explain quantization in one short paragraph.";
    const std::string continuation = " Quantization is the process of mapping continuous values to a discrete set of values, typically by rounding them.";
    auto prompt_tokens = tokenize(vocab, prompt, true);
    auto cont_tokens_all = tokenize(vocab, continuation, false);
    if ((int) cont_tokens_all.size() < continuation_tokens) {
        std::fprintf(stderr, "continuation has only %d tokens\n", (int) cont_tokens_all.size());
        return 2;
    }
    std::vector<llama_token> cont_tokens(cont_tokens_all.begin(), cont_tokens_all.begin() + continuation_tokens);

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = (uint32_t) (prompt_tokens.size() + cont_tokens.size() + 16);
    ctx_params.n_batch = 32;
    ctx_params.n_threads = 8;
    ctx_params.n_threads_batch = 8;
    ctx_params.no_perf = true;

    llama_context * serial = llama_init_from_model(model, ctx_params);
    llama_context * batched = llama_init_from_model(model, ctx_params);
    if (!serial || !batched) {
        std::fprintf(stderr, "failed to create contexts\n");
        return 1;
    }
    if (!prefill(serial, prompt_tokens, 32) || !prefill(batched, prompt_tokens, 32)) {
        return 1;
    }

    std::vector<std::vector<float>> serial_logits;
    for (int i = 0; i < (int) cont_tokens.size(); i++) {
        if (!decode_tokens(serial, {cont_tokens[i]}, (int) prompt_tokens.size() + i, true)) {
            return 1;
        }
        const float * src = llama_get_logits_ith(serial, 0);
        serial_logits.emplace_back(src, src + n_vocab);
    }

    if (!decode_tokens(batched, cont_tokens, (int) prompt_tokens.size(), true)) {
        return 1;
    }
    std::vector<std::vector<float>> batch_logits;
    for (int i = 0; i < (int) cont_tokens.size(); i++) {
        const float * src = llama_get_logits_ith(batched, i);
        batch_logits.emplace_back(src, src + n_vocab);
    }

    int argmax_mismatches = 0;
    double max_abs_all = 0.0;
    std::printf("{\n  \"positions\": [");
    for (int i = 0; i < (int) cont_tokens.size(); i++) {
        double max_abs = 0.0;
        double sum_abs = 0.0;
        for (int j = 0; j < n_vocab; j++) {
            const double d = std::fabs((double) serial_logits[i][j] - (double) batch_logits[i][j]);
            max_abs = std::max(max_abs, d);
            sum_abs += d;
        }
        int bs = -1, bb = -1;
        float ms = 0, mb = 0;
        const int as = argmax(serial_logits[i], &bs, &ms);
        const int ab = argmax(batch_logits[i], &bb, &mb);
        argmax_mismatches += as != ab;
        max_abs_all = std::max(max_abs_all, max_abs);
        std::printf("%s{\"position\":%d,\"input_token\":%d,\"max_abs_diff\":%.9g,\"mean_abs_diff\":%.9g,\"serial_argmax\":%d,\"batch_argmax\":%d,\"serial_margin\":%.9g,\"batch_margin\":%.9g}",
                    i == 0 ? "" : ",", (int) prompt_tokens.size() + i, cont_tokens[i], max_abs, sum_abs / n_vocab, as, ab, ms, mb);
    }
    std::printf("],\n  \"argmax_mismatches\": %d,\n  \"max_abs_diff_all\": %.9g,\n  \"prompt_tokens\": %d,\n  \"continuation_tokens\": %d,\n  \"n_vocab\": %d\n}\n",
                argmax_mismatches, max_abs_all, (int) prompt_tokens.size(), (int) cont_tokens.size(), n_vocab);

    llama_free(serial);
    llama_free(batched);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
