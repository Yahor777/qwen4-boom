// Diagnostic logits probe: compare serial decode with multi-token verification-style batching.
// This is not a model quality test; it measures numerical/path sensitivity of identical committed tokens.

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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

static uint64_t fnv1a64(const std::vector<uint8_t> & data) {
    uint64_t h = 1469598103934665603ULL;
    for (uint8_t b : data) {
        h ^= b;
        h *= 1099511628211ULL;
    }
    return h;
}

static bool capture_state(llama_context * ctx, std::vector<uint8_t> & out, std::string & error) {
    const size_t size = llama_state_seq_get_size(ctx, 0);
    if (size == 0) {
        error = "llama_state_seq_get_size returned zero";
        return false;
    }
    out.resize(size);
    const size_t copied = llama_state_seq_get_data(ctx, out.data(), out.size(), 0);
    if (copied != size) {
        error = "llama_state_seq_get_data copied an unexpected size";
        return false;
    }
    return true;
}

static void compare_states(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b, const char * prefix) {
    const size_t common = std::min(a.size(), b.size());
    size_t mismatch_bytes = 0;
    size_t first_mismatch = common;
    for (size_t i = 0; i < common; i++) {
        if (a[i] != b[i]) {
            mismatch_bytes++;
            first_mismatch = std::min(first_mismatch, i);
        }
    }
    mismatch_bytes += a.size() > common ? a.size() - common : 0;
    mismatch_bytes += b.size() > common ? b.size() - common : 0;
    std::printf("  \"%s_sizes_equal\": %s,\n", prefix, a.size() == b.size() ? "true" : "false");
    std::printf("  \"%s_bytes_equal\": %s,\n", prefix, a == b ? "true" : "false");
    std::printf("  \"%s_mismatch_bytes\": %zu,\n", prefix, mismatch_bytes);
    if (first_mismatch == common) {
        std::printf("  \"%s_first_mismatch_byte\": null,\n", prefix);
    } else {
        std::printf("  \"%s_first_mismatch_byte\": %zu,\n", prefix, first_mismatch);
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s model.gguf [continuation_tokens] [state_output_prefix] [n_rs_seq]\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    const int continuation_tokens = argc > 2 ? std::atoi(argv[2]) : 8;
    const char * state_prefix = argc > 3 ? argv[3] : nullptr;
    const int n_rs_seq = argc > 4 ? std::atoi(argv[4]) : 0;
    if (continuation_tokens <= 0) {
        std::fprintf(stderr, "continuation_tokens must be positive, got %d\n", continuation_tokens);
        return 2;
    }
    if (n_rs_seq < 0) {
        std::fprintf(stderr, "n_rs_seq must be nonnegative, got %d\n", n_rs_seq);
        return 2;
    }

    llama_backend_init();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, model_params);
    if (!model) {
        std::fprintf(stderr, "failed to load model\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    const std::string prompt = "Explain quantization in one short paragraph.";
    const std::string continuation = " Quantization is the process of mapping continuous values to a discrete set of values, typically by rounding them.";
    auto prompt_tokens = tokenize(vocab, prompt, true);
    auto cont_tokens_all = tokenize(vocab, continuation, false);
    if ((int) cont_tokens_all.size() < continuation_tokens + (n_rs_seq > 0 ? 1 : 0)) {
        std::fprintf(stderr, "continuation has only %d tokens\n", (int) cont_tokens_all.size());
        return 2;
    }
    std::vector<llama_token> cont_tokens(cont_tokens_all.begin(), cont_tokens_all.begin() + continuation_tokens);

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = (uint32_t) (prompt_tokens.size() + cont_tokens.size() + 16);
    ctx_params.n_batch = 32;
    ctx_params.n_threads = 8;
    ctx_params.n_threads_batch = 8;
    ctx_params.n_rs_seq = (uint32_t) n_rs_seq;
    ctx_params.no_perf = true;

    llama_context * serial = llama_init_from_model(model, ctx_params);
    llama_context * serial_control = llama_init_from_model(model, ctx_params);
    llama_context * batched = llama_init_from_model(model, ctx_params);
    if (!serial || !serial_control || !batched) {
        std::fprintf(stderr, "failed to create contexts\n");
        return 1;
    }
    if (!prefill(serial, prompt_tokens, 32) || !prefill(serial_control, prompt_tokens, 32) || !prefill(batched, prompt_tokens, 32)) {
        return 1;
    }

    for (int i = 0; i < (int) cont_tokens.size(); i++) {
        if (!decode_tokens(serial, {cont_tokens[i]}, (int) prompt_tokens.size() + i, false) ||
            !decode_tokens(serial_control, {cont_tokens[i]}, (int) prompt_tokens.size() + i, false)) {
            return 1;
        }
    }
    if (!decode_tokens(batched, cont_tokens, (int) prompt_tokens.size(), false)) {
        return 1;
    }

    const bool rollback_flush = n_rs_seq > 0;
    if (rollback_flush) {
        const llama_token flush_token = cont_tokens_all[continuation_tokens];
        const int flush_pos = (int) prompt_tokens.size() + continuation_tokens;
        if (!decode_tokens(serial, {flush_token}, flush_pos, false) ||
            !decode_tokens(serial_control, {flush_token}, flush_pos, false) ||
            !decode_tokens(batched, {flush_token}, flush_pos, false)) {
            return 1;
        }
    }

    std::vector<uint8_t> serial_state, serial_control_state, batch_state;
    std::string error;
    if (!capture_state(serial, serial_state, error) || !capture_state(serial_control, serial_control_state, error) || !capture_state(batched, batch_state, error)) {
        std::fprintf(stderr, "state capture failed: %s\n", error.c_str());
        return 1;
    }

    if (state_prefix) {
        const std::string base(state_prefix);
        for (const auto & item : std::vector<std::pair<std::string, const std::vector<uint8_t> *>>{{"serial", &serial_state}, {"serial_control", &serial_control_state}, {"batch", &batch_state}}) {
            const std::string path = base + "." + item.first + ".bin";
            std::ofstream out(path, std::ios::binary);
            if (!out) {
                std::fprintf(stderr, "failed to open state dump %s\n", path.c_str());
                return 1;
            }
            out.write((const char *) item.second->data(), item.second->size());
            if (!out) {
                std::fprintf(stderr, "failed to write state dump %s\n", path.c_str());
                return 1;
            }
        }
    }

    std::printf("{\n");
    std::printf("  \"serial_state_bytes\": %zu,\n", serial_state.size());
    std::printf("  \"batch_state_bytes\": %zu,\n", batch_state.size());
    compare_states(serial_state, serial_control_state, "serial_control");
    compare_states(serial_state, batch_state, "serial_batch");
    std::printf("  \"serial_fnv1a64\": \"%016llx\",\n", (unsigned long long) fnv1a64(serial_state));
    std::printf("  \"serial_control_fnv1a64\": \"%016llx\",\n", (unsigned long long) fnv1a64(serial_control_state));
    std::printf("  \"batch_fnv1a64\": \"%016llx\",\n", (unsigned long long) fnv1a64(batch_state));
    std::printf("  \"prompt_tokens\": %d,\n", (int) prompt_tokens.size());
    std::printf("  \"continuation_tokens\": %d,\n", (int) cont_tokens.size());
    std::printf("  \"n_rs_seq\": %d,\n", n_rs_seq);
    std::printf("  \"rollback_flush_token\": %s,\n", rollback_flush ? "true" : "false");
    std::printf("  \"interpretation\": \"bitwise sequence-state comparison after identical committed tokens; serial_control establishes whether serialization is deterministic, while serial_batch mismatch alone does not distinguish nonassociative arithmetic, uninitialized serialized padding/layout effects, or a state rollback/replay defect\"\n");
    std::printf("}\n");

    llama_free(serial);
    llama_free(serial_control);
    llama_free(batched);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
