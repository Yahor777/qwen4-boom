#include "../src/llama-ext.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-kv-cache.h"

#include "llama.h"

#include <sys/resource.h>

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <sstream>
#include <vector>

static uint64_t rss_bytes() {
    std::ifstream in("/proc/self/status");
    std::string key;
    while (in >> key) {
        if (key == "VmRSS:") {
            uint64_t kb = 0;
            in >> kb;
            return kb*1024;
        }
        std::string line;
        std::getline(in, line);
    }
    return 0;
}


struct proc_memory {
    uint64_t vm_rss = 0;
    uint64_t rss_anon = 0;
    uint64_t rss_file = 0;
    uint64_t rss_shmem = 0;
    uint64_t private_clean = 0;
    uint64_t private_dirty = 0;
    uint64_t shared_clean = 0;
    uint64_t shared_dirty = 0;
    uint64_t anonymous = 0;
    uint64_t swap = 0;
};

static proc_memory read_proc_memory() {
    proc_memory out;
    {
        std::ifstream in("/proc/self/status");
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream ls(line);
            std::string key;
            uint64_t kb = 0;
            if (!(ls >> key >> kb)) {
                continue;
            }
            if (key == "VmRSS:") {
                out.vm_rss = kb*1024;
            } else if (key == "RssAnon:") {
                out.rss_anon = kb*1024;
            } else if (key == "RssFile:") {
                out.rss_file = kb*1024;
            } else if (key == "RssShmem:") {
                out.rss_shmem = kb*1024;
            }
        }
    }
    {
        std::ifstream in("/proc/self/smaps_rollup");
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream ls(line);
            std::string key;
            uint64_t kb = 0;
            if (!(ls >> key >> kb)) {
                continue;
            }
            if (key == "Private_Clean:") {
                out.private_clean = kb*1024;
            } else if (key == "Private_Dirty:") {
                out.private_dirty = kb*1024;
            } else if (key == "Shared_Clean:") {
                out.shared_clean = kb*1024;
            } else if (key == "Shared_Dirty:") {
                out.shared_dirty = kb*1024;
            } else if (key == "Anonymous:") {
                out.anonymous = kb*1024;
            } else if (key == "Swap:") {
                out.swap = kb*1024;
            }
        }
    }
    return out;
}

static void print_proc_memory(const char * name, const proc_memory & pm) {
    std::printf("  \"%s\": {\n", name);
    std::printf("    \"vm_rss_bytes\": %" PRIu64 ",\n", pm.vm_rss);
    std::printf("    \"rss_anon_bytes\": %" PRIu64 ",\n", pm.rss_anon);
    std::printf("    \"rss_file_bytes\": %" PRIu64 ",\n", pm.rss_file);
    std::printf("    \"rss_shmem_bytes\": %" PRIu64 ",\n", pm.rss_shmem);
    std::printf("    \"private_clean_bytes\": %" PRIu64 ",\n", pm.private_clean);
    std::printf("    \"private_dirty_bytes\": %" PRIu64 ",\n", pm.private_dirty);
    std::printf("    \"shared_clean_bytes\": %" PRIu64 ",\n", pm.shared_clean);
    std::printf("    \"shared_dirty_bytes\": %" PRIu64 ",\n", pm.shared_dirty);
    std::printf("    \"anonymous_bytes\": %" PRIu64 ",\n", pm.anonymous);
    std::printf("    \"swap_bytes\": %" PRIu64 "\n", pm.swap);
    std::printf("  },\n");
}

static uint64_t peak_rss_bytes() {
    struct rusage ru = {};
    if (getrusage(RUSAGE_SELF, &ru) != 0) {
        return 0;
    }
    return (uint64_t) ru.ru_maxrss*1024;
}

static const char * json_escape(const char * s, std::string & out) {
    out.clear();
    for (const unsigned char c : std::string(s)) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += (char) c;
        } else if (c >= 32 && c < 127) {
            out += (char) c;
        } else {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
        }
    }
    return out.c_str();
}

int main(int argc, char ** argv) {
    std::string model_path;
    uint64_t ctx_seq = 8192;
    uint32_t n_seq   = 1;
    uint32_t n_batch  = 2048;
    uint32_t n_ubatch = 512;
    bool unified = false;

    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string key = argv[i];
        const std::string val = argv[i + 1];
        if (key == "--model") {
            model_path = val;
        } else if (key == "--ctx-seq") {
            ctx_seq = std::stoull(val);
        } else if (key == "--n-seq") {
            n_seq = (uint32_t) std::stoul(val);
        } else if (key == "--n-batch") {
            n_batch = (uint32_t) std::stoul(val);
        } else if (key == "--n-ubatch") {
            n_ubatch = (uint32_t) std::stoul(val);
        } else if (key == "--unified") {
            unified = std::stoul(val) != 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", key.c_str());
            return 2;
        }
    }

    if (model_path.empty() || ctx_seq == 0 || n_seq == 0 || ctx_seq > UINT32_MAX/n_seq) {
        std::fprintf(stderr, "usage: %s --model MODEL --ctx-seq N [--n-seq N] [--n-batch N] [--n-ubatch N] [--unified 0|1]\n", argv[0]);
        return 2;
    }

    const proc_memory pm_start = read_proc_memory();

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "failed to load model: %s\n", model_path.c_str());
        return 1;
    }

    const uint64_t rss_model = rss_bytes();
    const uint64_t peak_model = peak_rss_bytes();
    const proc_memory pm_model = read_proc_memory();

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = (uint32_t) (ctx_seq*n_seq);
    cparams.n_batch   = std::min<uint64_t>(n_batch, ctx_seq*n_seq);
    cparams.n_ubatch  = std::min<uint64_t>(n_ubatch, cparams.n_batch);
    cparams.n_seq_max = n_seq;
    cparams.kv_unified = unified;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "failed to create context\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    // occupy one cell so state_write exposes the owning memory tensors; allocation itself is already fixed
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    llama_pos pos = 0;
    const int32_t batch_idx = batch ? llama_batch_ext_add_token(batch, 0, 0) : -1;
    const bool batch_ok = batch_idx >= 0 &&
            llama_batch_ext_set_pos(batch, batch_idx, &pos) &&
            llama_batch_ext_set_output_logits(batch, batch_idx, true) &&
            llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
    if (batch) {
        llama_batch_ext_free(batch);
    }
    if (!batch_ok) {
        std::fprintf(stderr, "one-token probe decode failed\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    std::map<std::string, uint64_t> groups;
    uint64_t tensor_total = 0;
    std::vector<std::string> tensor_rows;
    for (ggml_tensor * tensor : llama_memory_get_tensors(llama_get_memory(ctx))) {
        const uint64_t bytes = ggml_nbytes(tensor);
        tensor_total += bytes;
        const std::string name = ggml_get_name(tensor);
        std::string group = "other";
        if (name.find("cache_idx_kpool_l") != std::string::npos) {
            group = "qsa_indexer_pooled_including_scratch";
        } else if (name.find("cache_idx_k_l") != std::string::npos) {
            group = "qsa_indexer_raw";
        } else if (name.find("cache_k_l") != std::string::npos) {
            group = "attention_k";
        } else if (name.find("cache_v_l") != std::string::npos) {
            group = "attention_v";
        } else if (name.find("memory_l") != std::string::npos || name.find("rs_") == 0) {
            group = "recurrent_or_hybrid_state";
        }
        groups[group] += bytes;

        std::string esc;
        char row[512];
        std::snprintf(row, sizeof(row), "{\"name\":\"%s\",\"bytes\":%" PRIu64 ",\"ne\":[%lld,%lld,%lld,%lld]}",
                json_escape(name.c_str(), esc), bytes,
                (long long) tensor->ne[0], (long long) tensor->ne[1], (long long) tensor->ne[2], (long long) tensor->ne[3]);
        tensor_rows.push_back(row);
    }

    std::map<std::string, uint64_t> allocated_groups;
    uint64_t attention_buffer_bytes = 0;
    uint64_t recurrent_buffer_bytes = 0;
    uint64_t qsa_indexer_buffer_bytes = 0;
    std::vector<std::string> allocated_rows;
    const auto add_allocated_row = [&](ggml_tensor * tensor) {
        if (!tensor) {
            return;
        }
        std::string esc;
        char row[512];
        const std::string name = ggml_get_name(tensor);
        std::snprintf(row, sizeof(row), "{\"name\":\"%s\",\"bytes\":%" PRIu64 ",\"ne\":[%lld,%lld,%lld,%lld]}",
                json_escape(name.c_str(), esc), (uint64_t) ggml_nbytes(tensor),
                (long long) tensor->ne[0], (long long) tensor->ne[1], (long long) tensor->ne[2], (long long) tensor->ne[3]);
        allocated_rows.push_back(row);
    };

    if (auto * mem_hyb_idx = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx))) {
        if (auto * mem_attn = mem_hyb_idx->get_mem_attn()) {
            for (const auto & [buft, bytes] : mem_attn->memory_breakdown()) {
                attention_buffer_bytes += bytes;
            }
            for (const auto il : mem_attn->get_layer_ids()) {
                ggml_tensor * k = mem_attn->get_k_storage(il);
                ggml_tensor * v = mem_attn->get_v_storage(il);
                if (k) {
                    allocated_groups["attention_k"] += ggml_nbytes(k);
                }
                if (v) {
                    allocated_groups["attention_v"] += ggml_nbytes(v);
                }
                add_allocated_row(k);
                add_allocated_row(v);
            }
        }
        if (auto * mem_recr = mem_hyb_idx->get_mem_recr()) {
            for (const auto & [buft, bytes] : mem_recr->memory_breakdown()) {
                recurrent_buffer_bytes += bytes;
            }
            const auto add_recr = [&](const char * name, const std::vector<ggml_tensor *> & tensors) {
                for (ggml_tensor * tensor : tensors) {
                    if (tensor) {
                        allocated_groups[name] += ggml_nbytes(tensor);
                    }
                }
            };
            add_recr("recurrent_r", mem_recr->r_l);
            add_recr("recurrent_s", mem_recr->s_l);
            add_recr("recurrent_conv_or_ple", mem_recr->p_l);
            add_recr("recurrent_replay_k", mem_recr->spk_l);
            add_recr("recurrent_replay_v", mem_recr->spv_l);
            add_recr("recurrent_replay_gate_beta", mem_recr->spgb_l);
        }
        if (auto * mem_idx = mem_hyb_idx->get_mem_idx()) {
            for (const auto & [buft, bytes] : mem_idx->memory_breakdown()) {
                qsa_indexer_buffer_bytes += bytes;
            }
            for (const auto il : mem_idx->get_layer_ids()) {
                ggml_tensor * raw = mem_idx->get_k_storage(il);
                ggml_tensor * unused_v = mem_idx->get_v_storage(il);
                ggml_tensor * pool = mem_idx->get_kpool_storage(il);
                if (raw) {
                    allocated_groups["qsa_indexer_raw"] += ggml_nbytes(raw);
                }
                if (unused_v) {
                    allocated_groups["qsa_indexer_unused_v"] += ggml_nbytes(unused_v);
                }
                if (pool) {
                    allocated_groups["qsa_indexer_pooled_including_scratch"] += ggml_nbytes(pool);
                }
                add_allocated_row(raw);
                add_allocated_row(pool);
            }
        }
    }

    uint64_t model_bytes = 0;
    uint64_t context_bytes = 0;
    uint64_t compute_bytes = 0;
    std::vector<std::string> breakdown_rows;
    for (const auto & [buft, mb] : llama_get_memory_breakdown(ctx)) {
        model_bytes   += mb.model;
        context_bytes += mb.context;
        compute_bytes += mb.compute;
        const char * buft_name = ggml_backend_buft_name(buft);
        std::string esc;
        char row[512];
        std::snprintf(row, sizeof(row), "{\"buffer_type\":\"%s\",\"model\":%zu,\"context\":%zu,\"compute\":%zu,\"total\":%zu}",
                json_escape(buft_name ? buft_name : "unknown", esc), mb.model, mb.context, mb.compute, mb.total());
        breakdown_rows.push_back(row);
    }

    const uint64_t rss_ctx = rss_bytes();
    const uint64_t peak_ctx = peak_rss_bytes();
    const proc_memory pm_ctx = read_proc_memory();

    std::printf("{\n");
    std::printf("  \"schema\": \"qsa-memory-scaling-probe.v1\",\n");
    std::printf("  \"model\": \"%s\",\n", model_path.c_str());
    std::printf("  \"ctx_seq\": %" PRIu64 ",\n", ctx_seq);
    std::printf("  \"n_seq\": %u,\n", n_seq);
    std::printf("  \"n_ctx_total_param\": %u,\n", cparams.n_ctx);
    std::printf("  \"n_ctx_effective\": %u,\n", llama_n_ctx(ctx));
    std::printf("  \"n_ctx_seq_effective\": %u,\n", llama_n_ctx_seq(ctx));
    std::printf("  \"n_batch\": %u,\n", cparams.n_batch);
    std::printf("  \"n_ubatch\": %u,\n", cparams.n_ubatch);
    std::printf("  \"kv_unified\": %s,\n", unified ? "true" : "false");
    print_proc_memory("memory_at_start", pm_start);
    print_proc_memory("memory_after_model", pm_model);
    print_proc_memory("memory_after_context", pm_ctx);
    std::printf("  \"rss_after_model_bytes\": %" PRIu64 ",\n", rss_model);
    std::printf("  \"peak_rss_after_model_bytes\": %" PRIu64 ",\n", peak_model);
    std::printf("  \"rss_after_context_bytes\": %" PRIu64 ",\n", rss_ctx);
    std::printf("  \"peak_rss_after_context_bytes\": %" PRIu64 ",\n", peak_ctx);
    std::printf("  \"rss_context_delta_bytes\": %" PRIu64 ",\n", rss_ctx >= rss_model ? rss_ctx - rss_model : 0);
    std::printf("  \"breakdown_model_bytes\": %" PRIu64 ",\n", model_bytes);
    std::printf("  \"breakdown_context_bytes\": %" PRIu64 ",\n", context_bytes);
    std::printf("  \"breakdown_compute_bytes\": %" PRIu64 ",\n", compute_bytes);
    std::printf("  \"memory_tensor_total_bytes\": %" PRIu64 ",\n", tensor_total);
    std::printf("  \"state_write_tensor_total_bytes\": %" PRIu64 ",\n", tensor_total);
    std::printf("  \"groups\": {\n");
    bool first = true;
    for (const auto & [name, bytes] : groups) {
        std::printf("%s    \"%s\": %" PRIu64, first ? "" : ",\n", name.c_str(), bytes);
        first = false;
    }
    std::printf("%s\n  },\n", first ? "" : "\n");
    std::printf("  \"allocated_groups\": {\n");
    first = true;
    for (const auto & [name, bytes] : allocated_groups) {
        std::printf("%s    \"%s\": %" PRIu64, first ? "" : ",\n", name.c_str(), bytes);
        first = false;
    }
    std::printf("%s\n  },\n", first ? "" : "\n");
    std::printf("  \"attention_memory_buffer_bytes\": %" PRIu64 ",\n", attention_buffer_bytes);
    std::printf("  \"recurrent_memory_buffer_bytes\": %" PRIu64 ",\n", recurrent_buffer_bytes);
    std::printf("  \"qsa_indexer_memory_buffer_bytes\": %" PRIu64 ",\n", qsa_indexer_buffer_bytes);
    std::printf("  \"breakdown\": [");
    for (size_t i = 0; i < breakdown_rows.size(); ++i) {
        std::printf("%s%s", i == 0 ? "" : ",", breakdown_rows[i].c_str());
    }
    std::printf("],\n");
    std::printf("  \"tensors\": [");
    for (size_t i = 0; i < tensor_rows.size(); ++i) {
        std::printf("%s%s", i == 0 ? "" : ",", tensor_rows[i].c_str());
    }
    std::printf("],\n");
    std::printf("  \"allocated_tensors\": [");
    for (size_t i = 0; i < allocated_rows.size(); ++i) {
        std::printf("%s%s", i == 0 ? "" : ",", allocated_rows[i].c_str());
    }
    std::printf("]\n}\n");

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
