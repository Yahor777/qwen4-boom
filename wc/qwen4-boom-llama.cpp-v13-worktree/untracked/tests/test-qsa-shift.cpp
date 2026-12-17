#include "../src/llama-ext.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-kv-cache.h"

#include "llama.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static bool decode_tokens(llama_context * ctx, const std::vector<llama_token> & tokens, llama_pos pos0, llama_seq_id seq_id) {
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    for (size_t i = 0; i < tokens.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, seq_id, tokens[i]);
        if (idx < 0) {
            return false;
        }
        const llama_pos p = pos0 + (llama_pos) i;
        const llama_pos pos[4] = { p, p, p, 0 };
        if (!llama_batch_ext_set_pos(batch, idx, pos)) {
            return false;
        }
        if (!llama_batch_ext_set_output_logits(batch, idx, true)) {
            return false;
        }
    }
    const int err = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_batch_ext_free(batch);
    return err == 0;
}

static uint64_t fnv1a(const std::vector<uint8_t> & data) {
    uint64_t h = 14695981039346656037ull;
    for (uint8_t b : data) {
        h ^= b;
        h *= 1099511628211ull;
    }
    return h;
}

static std::vector<uint8_t> read_row(ggml_tensor * tensor, int64_t row) {
    const size_t row_size = ggml_row_size(tensor->type, tensor->ne[0]);
    std::vector<uint8_t> res(row_size);
    ggml_backend_tensor_get(tensor, res.data(), (size_t) row*tensor->nb[1], row_size);
    return res;
}

static bool read_hashes(llama_context * ctx, std::vector<uint64_t> & raw, std::vector<uint64_t> & pool) {
    auto * mem_hyb_idx = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx));
    if (!mem_hyb_idx || !mem_hyb_idx->get_mem_idx()) {
        return false;
    }
    auto * mem_idx = mem_hyb_idx->get_mem_idx();
    const auto layers = mem_idx->get_layer_ids();
    if (layers.empty()) {
        return false;
    }
    const int32_t il = layers.front();
    ggml_tensor * k = mem_idx->get_k_storage(il);
    ggml_tensor * p = mem_idx->get_kpool_storage(il);
    raw.clear();
    pool.clear();
    for (int64_t i = 0; i < 20; ++i) {
        raw.push_back(fnv1a(read_row(k, i)));
    }
    if (p) {
        for (int64_t i = 0; i < 5; ++i) {
            pool.push_back(fnv1a(read_row(p, i)));
        }
    }
    return true;
}

static void print_hashes(const char * name, const std::vector<uint64_t> & vals) {
    std::printf("%s", name);
    for (uint64_t v : vals) {
        std::printf(" %016" PRIx64, v);
    }
    std::printf("\n");
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s MODEL\n", argv[0]);
        return 2;
    }

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (!model) {
        return 1;
    }

    auto make_ctx = [&]() {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = 128;
        cparams.n_batch = 64;
        cparams.n_ubatch = 64;
        cparams.n_seq_max = 2;
        cparams.kv_unified = true;
        cparams.type_k = GGML_TYPE_F32;
        cparams.type_v = GGML_TYPE_F32;
        return llama_init_from_model(model, cparams);
    };

    llama_context * ref = make_ctx();
    llama_context * shf = make_ctx();
    if (!ref || !shf) {
        return 1;
    }

    std::vector<llama_token> tokens(20);
    for (int i = 0; i < 20; ++i) {
        tokens[i] = 1 + i%17;
    }

    bool ok = decode_tokens(ref, tokens, 0, 0);
    ok = ok && decode_tokens(shf, tokens, 64, 0);

    std::vector<uint64_t> raw_ref, pool_ref, raw_pre, pool_pre, raw_post, pool_post;
    ok = ok && read_hashes(ref, raw_ref, pool_ref);
    ok = ok && read_hashes(shf, raw_pre, pool_pre);

    llama_memory_seq_add(llama_get_memory(shf), 0, 64, 84, -64);
    ok = ok && decode_tokens(shf, { 3 }, 0, 1);
    ok = ok && read_hashes(shf, raw_post, pool_post);

    print_hashes("raw_ref ", raw_ref);
    print_hashes("raw_pre ", raw_pre);
    print_hashes("raw_post", raw_post);
    print_hashes("pool_ref", pool_ref);
    print_hashes("pool_pre", pool_pre);
    print_hashes("pool_post", pool_post);

    const bool pass = ok && raw_pre == raw_ref && raw_post == raw_pre && pool_post == pool_ref;
    std::printf("test-qsa-shift: %s raw_pre_eq_ref=%d raw_post_eq_pre=%d pool_post_eq_ref=%d\n",
            pass ? "OK" : "FAIL", raw_pre == raw_ref, raw_post == raw_pre, pool_post == pool_ref);

    llama_free(ref);
    llama_free(shf);
    llama_model_free(model);
    llama_backend_free();
    return pass ? 0 : 1;
}
