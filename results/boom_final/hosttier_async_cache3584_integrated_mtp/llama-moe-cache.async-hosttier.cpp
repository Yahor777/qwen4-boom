#include "llama-moe-cache.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"
#include "llama-mmap.h"

#include "ggml-cpp.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <functional>
#include <condition_variable>
#include <ctime>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <thread>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

}

static size_t llama_moe_cache_stream_stage_bytes() {
    const char * env = getenv("LLAMA_BOOM_EXPERT_STREAM_STAGE_BYTES");
    if (env == nullptr || *env == 0) {
        return 1024*1024;
    }
    char * end = nullptr;
    const unsigned long long value = strtoull(env, &end, 10);
    if (end == env || *end != 0 || value == 0 || value > 64ull*1024ull*1024ull) {
        throw std::runtime_error(format("invalid LLAMA_BOOM_EXPERT_STREAM_STAGE_BYTES='%s' (expected 1..67108864 bytes)", env));
    }
    return (size_t) value;
}

static bool llama_moe_cache_env_flag(const char * name) {
    const char * env = getenv(name);
    return env != nullptr && (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 || std::strcmp(env, "yes") == 0 || std::strcmp(env, "on") == 0);
}

static bool llama_moe_cache_stream_pinned_stage() {
    return llama_moe_cache_env_flag("LLAMA_BOOM_EXPERT_STREAM_PINNED_STAGE") ||
           llama_moe_cache_env_flag("LLAMA_BOOM_EXPERT_STREAM_PIPELINE");
}

static bool llama_moe_cache_stream_pipeline() {
    return llama_moe_cache_env_flag("LLAMA_BOOM_EXPERT_STREAM_PIPELINE");
}


static size_t llama_moe_cache_host_tier_bytes() {
    const char * env = getenv("LLAMA_BOOM_MOE_HOST_TIER_MIB");
    if (env == nullptr || *env == 0) {
        return 0;
    }
    char * end = nullptr;
    const double value = strtod(env, &end);
    if (end == env || *end != 0 || !(value > 0.0) || value > 4096.0) {
        throw std::runtime_error(format("invalid LLAMA_BOOM_MOE_HOST_TIER_MIB='%s' (expected 0..4096 MiB)", env));
    }
    return (size_t) (value*1024.0*1024.0);
}

static bool llama_moe_cache_stream_parallel_read() {
    return llama_moe_cache_env_flag("LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ");
}

struct llama_moe_cache::impl {
    struct stream_file {
        std::unique_ptr<llama_file> file;
        std::unique_ptr<llama_file> parallel_file;
        std::mutex mutex;
    };

    const llama_model * model = nullptr;
    std::unordered_map<std::string, std::unique_ptr<stream_file>> stream_files;
    std::vector<uint8_t> stream_stage;
    size_t stream_stage_size = 0;
    std::vector<ggml_backend_buffer_ptr> stream_stage_buffers;
    std::vector<ggml_backend_event_ptr> stream_stage_events;
    std::vector<uint8_t *> stream_stage_ptrs;
    std::vector<bool> stream_stage_used;
    size_t stream_stage_buffer_size = 0;
    size_t stream_stage_alignment = 1;
    size_t stream_stage_idx = 0;
    bool stream_stage_pipeline = false;
    bool stream_parallel_read = false;
    std::thread stream_parallel_thread;
    std::mutex stream_parallel_mutex;
    std::condition_variable stream_parallel_cv;
    int stream_parallel_state = 0;
    bool stream_parallel_stop = false;
    llama_file * stream_parallel_file = nullptr;
    uint8_t * stream_parallel_ptr = nullptr;
    size_t stream_parallel_offset = 0;
    size_t stream_parallel_bytes = 0;
    std::string stream_parallel_error;
    uint64_t stream_parallel_tasks = 0;
    uint64_t stream_parallel_bytes_read = 0;
    uint64_t stream_parallel_helper_wall_ns = 0;
    uint64_t stream_parallel_helper_cpu_ns = 0;
    uint64_t stream_read_requests = 0;
    uint64_t stream_read_bytes = 0;
    uint64_t stream_uploaded_bytes = 0;
    uint64_t stream_read_ns = 0;
    uint64_t stream_primary_read_ns = 0;
    uint64_t stream_parallel_wait_ns = 0;
    uint64_t stream_upload_submit_ns = 0;
    uint64_t stream_hash_ns = 0;
    uint64_t stream_backend_sync_ns = 0;
    uint64_t stream_event_sync_ns = 0;
    uint64_t stream_upload_fnv1a64 = 14695981039346656037ull;
    uint64_t stream_upload_hash_bytes = 0;
    bool stream_stats_enabled = false;
    bool stream_hash_enabled = false;

    struct host_tier_key {
        const ggml_tensor * w = nullptr;
        int32_t expert = 0;

        bool operator==(const host_tier_key & other) const {
            return w == other.w && expert == other.expert;
        }
    };

    struct host_tier_key_hash {
        size_t operator()(const host_tier_key & key) const noexcept {
            const size_t h = std::hash<const void *>()(key.w);
            return h ^ (std::hash<int32_t>()(key.expert) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
        }
    };

    struct host_tier_entry {
        std::shared_ptr<const std::vector<uint8_t>> data;
        std::list<host_tier_key>::iterator lru;
    };

    size_t host_tier_capacity_bytes = 0;
    size_t host_tier_bytes = 0;
    std::list<host_tier_key> host_tier_lru;
    std::unordered_map<host_tier_key, host_tier_entry, host_tier_key_hash> host_tier_entries;
    uint64_t host_tier_hits = 0;
    uint64_t host_tier_misses = 0;
    uint64_t host_tier_hit_bytes = 0;
    uint64_t host_tier_miss_bytes = 0;
    uint64_t host_tier_inserted_bytes = 0;
    uint64_t host_tier_evicted_bytes = 0;
    uint64_t host_tier_evictions = 0;
    std::atomic<uint64_t> host_tier_copy_ns{0};
    std::atomic<uint64_t> host_tier_insert_copy_ns{0};
    std::atomic<uint64_t> host_tier_hit_copy_ns{0};
    std::atomic<uint64_t> host_tier_insert_wait_ns{0};
    uint64_t host_tier_upload_submit_ns = 0;
    uint64_t host_tier_uploaded_bytes = 0;
    mutable std::mutex host_tier_mutex;

    struct host_insert_job {
        const ggml_tensor * w = nullptr;
        int32_t first_expert = 0;
        size_t n_experts = 0;
        size_t expert_size = 0;
        const uint8_t * src = nullptr;
        size_t stage_idx = 0;
        uint64_t generation = 0;
    };

    std::deque<host_insert_job> host_insert_queue;
    std::mutex host_insert_mutex;
    std::condition_variable host_insert_cv;
    std::thread host_insert_thread;
    bool host_insert_stop = false;
    uint64_t host_insert_next_generation = 0;
    std::vector<uint64_t> host_insert_pending;
    std::vector<uint64_t> host_insert_done;

    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
            model(&model), n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
        const char * stats_env = getenv("LLAMA_BOOM_EXPERT_STREAM_STATS_JSON");
        stream_stats_enabled = stats_env != nullptr && *stats_env != 0;
        stream_hash_enabled = stream_stats_enabled && !llama_moe_cache_env_flag("LLAMA_BOOM_EXPERT_STREAM_STATS_NO_HASH");
        stream_parallel_read = llama_moe_cache_stream_parallel_read();
        host_tier_capacity_bytes = llama_moe_cache_host_tier_bytes();
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        if (!model.expert_sources.empty()) {
            if (host_tier_capacity_bytes > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: opt-in diagnostic host tier enabled, capacity %.2f MiB\n", host_tier_capacity_bytes/1024.0/1024.0);
            }
            if (cpu_share > 0.0f) {
                throw std::runtime_error("streamed MoE experts do not support CPU-computed cache misses");
            }
            stream_stage_size = llama_moe_cache_stream_stage_bytes();
            size_t max_expert_bytes = 0;
            for (const auto & [name, source] : model.expert_sources) {
                const ggml_tensor * t = model.get_tensor(name.c_str());
                if (t == nullptr) {
                    throw std::runtime_error(format("streamed expert tensor %s is missing", name.c_str()));
                }
                if (!ggml_is_contiguous(t)) {
                    throw std::runtime_error(format("streamed expert tensor %s is not contiguous", name.c_str()));
                }
                if (source.nbytes != ggml_nbytes(t)) {
                    throw std::runtime_error(format("streamed expert tensor %s has inconsistent GGUF bounds", name.c_str()));
                }
                max_expert_bytes = std::max(max_expert_bytes, t->nb[2]);
                auto & sf = stream_files[source.path];
                if (!sf) {
                    sf = std::make_unique<stream_file>();
                    sf->file = std::make_unique<llama_file>(source.path.c_str(), "rb", true);
                    if (!sf->file->has_direct_io()) {
                        throw std::runtime_error(format("streamed expert file %s could not be opened with unbuffered I/O", source.path.c_str()));
                    }
                    if (stream_parallel_read) {
                        sf->parallel_file = llama_file::open_direct_clone(source.path.c_str(), sf->file->read_alignment());
                        if (!sf->parallel_file->has_direct_io()) {
                            throw std::runtime_error(format("parallel streamed expert file %s could not be opened with unbuffered I/O", source.path.c_str()));
                        }
                    }
                }
                if (source.offset + source.nbytes < source.offset || source.offset + source.nbytes > sf->file->size()) {
                    throw std::runtime_error(format("streamed expert tensor %s is outside its GGUF file", name.c_str()));
                }
            }
            if (max_expert_bytes > stream_stage_size) {
                throw std::runtime_error(format("expert stream stage %zu bytes is smaller than one expert (%zu bytes)", stream_stage_size, max_expert_bytes));
            }
            for (const auto & [path, sf] : stream_files) {
                stream_stage_alignment = std::max(stream_stage_alignment, sf->file->read_alignment());
            }
            stream_stage_pipeline = llama_moe_cache_stream_pipeline();
            if (stream_parallel_read && !stream_stage_pipeline) {
                throw std::runtime_error("parallel expert stream reads require the expert stream upload pipeline");
            }
            if (llama_moe_cache_stream_pinned_stage()) {
                const size_t n_stage = stream_stage_pipeline ? (stream_parallel_read ? 4 : 2) : 1;
                if (devices.size() != 1) {
                    if (stream_stage_pipeline) {
                        throw std::runtime_error("streamed expert upload pipeline requires exactly one GPU device");
                    }
                    LLAMA_LOG_WARN("llama_moe_cache: pinned expert stream stage is not enabled for multiple GPU devices\n");
                } else {
                    ggml_backend_dev_t dev = ggml_backend_get_device(devices[0].backend);
                    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
                    stream_stage_buffer_size = stream_stage_size + 3*stream_stage_alignment;
                    bool ok = host_buft != nullptr;
                    for (size_t i = 0; ok && i < n_stage; ++i) {
                        ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(host_buft, stream_stage_buffer_size));
                        ggml_backend_event_ptr ev(ggml_backend_event_new(dev));
                        if (!buf || !ev || ggml_backend_buffer_get_base(buf.get()) == nullptr) {
                            ok = false;
                            break;
                        }
                        stream_stage_ptrs.push_back((uint8_t *) ggml_backend_buffer_get_base(buf.get()));
                        stream_stage_used.push_back(false);
                        stream_stage_buffers.push_back(std::move(buf));
                        stream_stage_events.push_back(std::move(ev));
                    }
                    if (!ok) {
                        stream_stage_buffers.clear();
                        stream_stage_events.clear();
                        stream_stage_ptrs.clear();
                        stream_stage_used.clear();
                        if (stream_stage_pipeline || llama_boom_direct_io_fail_closed()) {
                            throw std::runtime_error(format("failed to allocate pinned expert stream stage of %zu bytes", stream_stage_buffer_size));
                        }
                        LLAMA_LOG_WARN("llama_moe_cache: pinned expert stream stage allocation failed, using unpinned memory\n");
                    } else {
                        LLAMA_LOG_INFO("llama_moe_cache: using %zu pinned expert stream stage buffer(s), %zu bytes each, pipeline %s\n",
                                       stream_stage_buffers.size(), stream_stage_buffer_size, stream_stage_pipeline ? "on" : "off");
                    }
                }
            }
            if (stream_stage_buffers.empty()) {
                if (stream_stage_pipeline || stream_parallel_read) {
                    throw std::runtime_error("streamed expert pinned/parallel read path requires pinned stream stage buffers");
                }
                stream_stage.resize(stream_stage_size);
            }
        }

        if (host_tier_capacity_bytes > 0 && model.expert_sources.empty()) {
            throw std::runtime_error("LLAMA_BOOM_MOE_HOST_TIER_MIB requires streamed MoE experts");
        }

        auto is_streamed_weight = [&](const ggml_tensor * t) {
            return model.expert_sources.find(t->name) != model.expert_sources.end();
        };

        // cache layers whose experts are host weights or externally streamed GGUF ranges
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), [&](const ggml_tensor * t) {
                return llama_moe_cache_is_host_weight(t) || is_streamed_weight(t);
            })) {
                continue;
            }
            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = scales[ip][k];
                    if (s != nullptr) {
                        if (is_streamed_weight(experts[ip])) {
                            throw std::runtime_error(format("streamed expert tensor %s with a separate scale tensor is not supported", experts[ip]->name));
                        }
                        GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
                        if (ggml_nelements(s) > 1) {
                            GGML_ASSERT((s->ne[0] == experts[ip]->ne[2] && s->ne[1] == 1) ||
                                        (s->ne[0] == experts[ip]->ne[1] && s->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(s)/experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows; });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }
            it->layers.push_back(il);
            it->n_scalar += n_scalar;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                const size_t bytes = ggml_nbytes(experts[ip]) + (scale_rows[ip][0] + scale_rows[ip][1])*experts[ip]->ne[2]*sizeof(float);
                it->host_bytes         += bytes;
                devices[id].host_bytes += bytes;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar;
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, bound };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        for (const auto & [name, source] : model.expert_sources) {
            const ggml_tensor * t = model.get_tensor(name.c_str());
            if (t == nullptr || bindings.find(t) == bindings.end()) {
                throw std::runtime_error(format("streamed expert tensor %s is not backed by a MoE cache bank on its layer device", name.c_str()));
            }
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            // zero and unfilled slots keep a unit input scale: activations are divided by it
            for (group & g : groups) {
                for (const auto & banks : g.scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    static uint64_t parallel_thread_cpu_ns() {
#ifdef _WIN32
        FILETIME creation_time{}, exit_time{}, kernel_time{}, user_time{};
        if (!GetThreadTimes(GetCurrentThread(), &creation_time, &exit_time, &kernel_time, &user_time)) {
            return 0;
        }
        ULARGE_INTEGER kernel{};
        ULARGE_INTEGER user{};
        kernel.LowPart = kernel_time.dwLowDateTime;
        kernel.HighPart = kernel_time.dwHighDateTime;
        user.LowPart = user_time.dwLowDateTime;
        user.HighPart = user_time.dwHighDateTime;
        return (kernel.QuadPart + user.QuadPart)*100;
#elif defined(CLOCK_THREAD_CPUTIME_ID)
        timespec ts{};
        if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0) {
            return 0;
        }
        return (uint64_t) ts.tv_sec*1000000000ull + (uint64_t) ts.tv_nsec;
#else
        return 0;
#endif
    }

    void parallel_read_worker() {
        std::unique_lock<std::mutex> lock(stream_parallel_mutex);
        for (;;) {
            stream_parallel_cv.wait(lock, [this]() { return stream_parallel_stop || stream_parallel_state == 1; });
            if (stream_parallel_stop) {
                return;
            }

            llama_file * file = stream_parallel_file;
            uint8_t * ptr = stream_parallel_ptr;
            const size_t offset = stream_parallel_offset;
            const size_t bytes = stream_parallel_bytes;
            lock.unlock();

            std::string error;
            const uint64_t wall0 = stream_clock_ns();
            const uint64_t cpu0 = parallel_thread_cpu_ns();
            try {
                file->seek(offset, SEEK_SET);
                file->read_raw_unsafe(ptr, bytes);
            } catch (const std::exception & err) {
                error = err.what();
            } catch (...) {
                error = "unknown parallel expert read error";
            }
            const uint64_t cpu1 = parallel_thread_cpu_ns();
            const uint64_t wall1 = stream_clock_ns();

            lock.lock();
            stream_parallel_helper_wall_ns += wall1 - wall0;
            if (cpu1 >= cpu0) {
                stream_parallel_helper_cpu_ns += cpu1 - cpu0;
            }
            stream_parallel_error = error;
            stream_parallel_state = 2;
            lock.unlock();
            stream_parallel_cv.notify_all();
            lock.lock();
        }
    }

    void submit_parallel_read(llama_file * file, uint8_t * ptr, size_t offset, size_t bytes) {
        {
            std::lock_guard<std::mutex> lock(stream_parallel_mutex);
            if (stream_parallel_state != 0) {
                throw std::runtime_error("parallel expert read worker is busy");
            }
            stream_parallel_file = file;
            stream_parallel_ptr = ptr;
            stream_parallel_offset = offset;
            stream_parallel_bytes = bytes;
            stream_parallel_error.clear();
            stream_parallel_tasks++;
            stream_parallel_bytes_read += bytes;
            stream_parallel_state = 1;
        }
        stream_parallel_cv.notify_one();
    }

    void wait_parallel_read() {
        std::string error;
        {
            std::unique_lock<std::mutex> lock(stream_parallel_mutex);
            stream_parallel_cv.wait(lock, [this]() { return stream_parallel_state == 2; });
            stream_parallel_state = 0;
            error = stream_parallel_error;
            stream_parallel_error.clear();
        }
        if (!error.empty()) {
            throw std::runtime_error(format("parallel streamed expert read failed: %s", error.c_str()));
        }
    }

    void stop_parallel_read_worker() {
        if (!stream_parallel_thread.joinable()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(stream_parallel_mutex);
            stream_parallel_stop = true;
        }
        stream_parallel_cv.notify_all();
        stream_parallel_thread.join();
    }

    ~impl() {
        stop_host_insert_worker();
        stop_parallel_read_worker();
        sync_stream_stage_events();
        write_stream_stats();
        log_stats();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.scales[kind] : nullptr;
    }

    bool host_tier_enabled() const {
        return host_tier_capacity_bytes > 0;
    }

    bool host_tier_peek(const ggml_tensor * w, int32_t expert, size_t bytes) const {
        if (!host_tier_enabled()) {
            return false;
        }
        const host_tier_key key{w, expert};
        std::lock_guard<std::mutex> lock(host_tier_mutex);
        const auto it = host_tier_entries.find(key);
        return it != host_tier_entries.end() && it->second.data->size() == bytes;
    }

    std::shared_ptr<const std::vector<uint8_t>> host_tier_lookup(const ggml_tensor * w, int32_t expert, size_t bytes) {
        if (!host_tier_enabled()) {
            return nullptr;
        }
        const host_tier_key key{w, expert};
        std::lock_guard<std::mutex> lock(host_tier_mutex);
        const auto it = host_tier_entries.find(key);
        if (it == host_tier_entries.end()) {
            host_tier_misses++;
            host_tier_miss_bytes += bytes;
            return nullptr;
        }
        if (it->second.data->size() != bytes) {
            throw std::runtime_error(format("host-tier expert %s[%d] has %zu cached bytes, expected %zu", w->name, expert, it->second.data->size(), bytes));
        }
        host_tier_lru.splice(host_tier_lru.begin(), host_tier_lru, it->second.lru);
        host_tier_hits++;
        host_tier_hit_bytes += bytes;
        return it->second.data;
    }

    void host_tier_note_misses(const ggml_tensor * w, int32_t first_expert, size_t n_experts, size_t expert_size) {
        if (!host_tier_enabled() || n_experts == 0) {
            return;
        }
        (void) w;
        (void) first_expert;
        std::lock_guard<std::mutex> lock(host_tier_mutex);
        host_tier_misses += n_experts;
        host_tier_miss_bytes += n_experts*expert_size;
    }

    void host_tier_insert_copy(const ggml_tensor * w, int32_t expert, const uint8_t * src, size_t bytes) {
        if (!host_tier_enabled() || bytes > host_tier_capacity_bytes) {
            return;
        }
        auto copy = std::make_shared<std::vector<uint8_t>>(src, src + bytes);
        const host_tier_key key{w, expert};
        std::lock_guard<std::mutex> lock(host_tier_mutex);
        const auto existing = host_tier_entries.find(key);
        if (existing != host_tier_entries.end()) {
            if (existing->second.data->size() != bytes || std::memcmp(existing->second.data->data(), copy->data(), bytes) != 0) {
                throw std::runtime_error(format("host-tier expert %s[%d] payload changed between verbatim cache fills", w->name, expert));
            }
            host_tier_lru.splice(host_tier_lru.begin(), host_tier_lru, existing->second.lru);
            return;
        }
        while (host_tier_bytes + bytes > host_tier_capacity_bytes && !host_tier_lru.empty()) {
            const host_tier_key victim = host_tier_lru.back();
            const auto vit = host_tier_entries.find(victim);
            GGML_ASSERT(vit != host_tier_entries.end());
            host_tier_bytes -= vit->second.data->size();
            host_tier_evicted_bytes += vit->second.data->size();
            host_tier_evictions++;
            host_tier_entries.erase(vit);
            host_tier_lru.pop_back();
        }
        if (host_tier_bytes + bytes > host_tier_capacity_bytes) {
            return;
        }
        host_tier_entry entry;
        entry.data = std::move(copy);
        host_tier_lru.push_front(key);
        entry.lru = host_tier_lru.begin();
        host_tier_entries.emplace(key, std::move(entry));
        host_tier_bytes += bytes;
        host_tier_inserted_bytes += bytes;
    }

    void host_insert_worker() {
        std::unique_lock<std::mutex> lock(host_insert_mutex);
        for (;;) {
            host_insert_cv.wait(lock, [this]() { return host_insert_stop || !host_insert_queue.empty(); });
            if (host_insert_queue.empty()) {
                if (host_insert_stop) {
                    return;
                }
                continue;
            }
            const host_insert_job job = host_insert_queue.front();
            host_insert_queue.pop_front();
            lock.unlock();

            std::string error;
            const uint64_t t0 = stream_stats_enabled ? stream_clock_ns() : 0;
            try {
                for (size_t e = 0; e < job.n_experts; ++e) {
                    host_tier_insert_copy(job.w, job.first_expert + (int32_t) e, job.src + e*job.expert_size, job.expert_size);
                }
            } catch (const std::exception & err) {
                error = err.what();
            } catch (...) {
                error = "unknown host-tier insert error";
            }
            if (stream_stats_enabled) {
                const uint64_t ns = stream_clock_ns() - t0;
                host_tier_copy_ns.fetch_add(ns);
                host_tier_insert_copy_ns.fetch_add(ns);
            }

            lock.lock();
            if (!error.empty()) {
                GGML_ABORT("host-tier asynchronous insert failed: %s", error.c_str());
            }
            if (job.stage_idx < host_insert_done.size() && job.generation > host_insert_done[job.stage_idx]) {
                host_insert_done[job.stage_idx] = job.generation;
            }
            lock.unlock();
            host_insert_cv.notify_all();
            lock.lock();
        }
    }

    void submit_host_tier_insert(const ggml_tensor * w, int32_t first_expert, size_t n_experts, size_t expert_size, const uint8_t * src, size_t stage_idx) {
        if (!host_tier_enabled() || n_experts == 0) {
            return;
        }
        if (stream_stage_buffers.empty() || !stream_stage_pipeline) {
            for (size_t e = 0; e < n_experts; ++e) {
                const uint64_t t0 = stream_stats_enabled ? stream_clock_ns() : 0;
                host_tier_insert_copy(w, first_expert + (int32_t) e, src + e*expert_size, expert_size);
                if (stream_stats_enabled) {
                    const uint64_t ns = stream_clock_ns() - t0;
                    host_tier_copy_ns.fetch_add(ns);
                    host_tier_insert_copy_ns.fetch_add(ns);
                }
            }
            return;
        }
        if (stage_idx >= stream_stage_buffers.size()) {
            throw std::runtime_error("invalid host-tier insertion stream stage index");
        }
        std::lock_guard<std::mutex> lock(host_insert_mutex);
        if (host_insert_pending.size() < stream_stage_buffers.size()) {
            host_insert_pending.resize(stream_stage_buffers.size(), 0);
            host_insert_done.resize(stream_stage_buffers.size(), 0);
        }
        host_insert_job job;
        job.w = w;
        job.first_expert = first_expert;
        job.n_experts = n_experts;
        job.expert_size = expert_size;
        job.src = src;
        job.stage_idx = stage_idx;
        job.generation = ++host_insert_next_generation;
        host_insert_pending[stage_idx] = job.generation;
        host_insert_queue.push_back(job);
        if (!host_insert_thread.joinable()) {
            host_insert_thread = std::thread([this]() { host_insert_worker(); });
        }
        host_insert_cv.notify_one();
    }

    void wait_host_tier_insert_for_stage(size_t stage_idx) {
        if (!host_tier_enabled() || stage_idx >= host_insert_pending.size()) {
            return;
        }
        const uint64_t pending = host_insert_pending[stage_idx];
        if (pending == 0) {
            return;
        }
        const uint64_t t0 = stream_stats_enabled ? stream_clock_ns() : 0;
        {
            std::unique_lock<std::mutex> lock(host_insert_mutex);
            host_insert_cv.wait(lock, [this, stage_idx, pending]() { return host_insert_done[stage_idx] >= pending; });
        }
        if (stream_stats_enabled) {
            host_tier_insert_wait_ns.fetch_add(stream_clock_ns() - t0);
        }
    }

    void stop_host_insert_worker() {
        if (!host_insert_thread.joinable()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(host_insert_mutex);
            host_insert_stop = true;
        }
        host_insert_cv.notify_all();
        host_insert_thread.join();
    }

    void read_streamed_experts(const ggml_tensor * w, int32_t first_expert, size_t n_experts, uint8_t * dst) {
        const auto it = model->expert_sources.find(w->name);
        if (it == model->expert_sources.end()) {
            throw std::runtime_error(format("no GGUF stream source for expert tensor %s", w->name));
        }
        const llama_model_expert_source & source = it->second;
        const size_t expert_size = w->nb[2];
        if (n_experts == 0 || first_expert < 0 || (size_t) first_expert + n_experts > (size_t) w->ne[2]) {
            throw std::runtime_error(format("expert range [%d, %zu) is outside tensor %s", first_expert, (size_t) first_expert + n_experts, w->name));
        }
        const size_t bytes = n_experts*expert_size;
        if (bytes > stream_stage_size || bytes/expert_size != n_experts) {
            throw std::runtime_error(format("expert read of %zu bytes exceeds the bounded stream stage of %zu bytes", bytes, stream_stage_size));
        }
        const size_t offset = source.offset + (size_t) first_expert*expert_size;
        if (offset < source.offset || offset + bytes < offset || offset + bytes > source.offset + source.nbytes) {
            throw std::runtime_error(format("expert range of tensor %s is outside its GGUF tensor payload", w->name));
        }

        const auto fit = stream_files.find(source.path);
        if (fit == stream_files.end()) {
            throw std::runtime_error(format("streamed expert file %s is not open", source.path.c_str()));
        }
        stream_file & sf = *fit->second;
        std::lock_guard<std::mutex> lock(sf.mutex);
        sf.file->seek(offset, SEEK_SET);
        sf.file->read_raw(dst, bytes);
        stream_read_requests++;
        stream_read_bytes += bytes;
    }

    struct pinned_read_plan {
        stream_file * sf = nullptr;
        uint8_t * data = nullptr;
        uint8_t * aligned_ptr = nullptr;
        size_t aligned_offset = 0;
        size_t read_size = 0;
        size_t padding = 0;
        size_t bytes = 0;
    };

    struct stream_copy_job {
        const ggml_tensor * w = nullptr;
        int32_t first_expert = 0;
        int32_t slot = 0;
        size_t n_experts = 0;
        size_t bytes = 0;
        size_t expert_size = 0;
        bool host_hit = false;
    };

    pinned_read_plan prepare_streamed_expert_read_pinned(const ggml_tensor * w, int32_t first_expert, size_t n_experts, size_t stage_idx) {
        const auto it = model->expert_sources.find(w->name);
        if (it == model->expert_sources.end()) {
            throw std::runtime_error(format("no GGUF stream source for expert tensor %s", w->name));
        }
        const llama_model_expert_source & source = it->second;
        const size_t expert_size = w->nb[2];
        if (n_experts == 0 || first_expert < 0 || (size_t) first_expert + n_experts > (size_t) w->ne[2]) {
            throw std::runtime_error(format("expert range [%d, %zu) is outside tensor %s", first_expert, (size_t) first_expert + n_experts, w->name));
        }
        const size_t bytes = n_experts*expert_size;
        if (bytes > stream_stage_size || bytes/expert_size != n_experts) {
            throw std::runtime_error(format("expert read of %zu bytes exceeds the bounded stream stage of %zu bytes", bytes, stream_stage_size));
        }
        const size_t offset = source.offset + (size_t) first_expert*expert_size;
        if (offset < source.offset || offset + bytes < offset || offset + bytes > source.offset + source.nbytes) {
            throw std::runtime_error(format("expert range of tensor %s is outside its GGUF tensor payload", w->name));
        }
        if (stage_idx >= stream_stage_ptrs.size()) {
            throw std::runtime_error("invalid pinned expert stream stage index");
        }

        const auto fit = stream_files.find(source.path);
        if (fit == stream_files.end()) {
            throw std::runtime_error(format("streamed expert file %s is not open", source.path.c_str()));
        }
        stream_file & sf = *fit->second;

        const size_t alignment = sf.file->read_alignment();
        if (alignment <= 1 || (alignment & (alignment - 1)) != 0 || alignment > stream_stage_alignment) {
            throw std::runtime_error(format("streamed expert file %s has invalid unbuffered I/O alignment", source.path.c_str()));
        }

        pinned_read_plan plan;
        plan.sf = &sf;
        uint8_t * base = stream_stage_ptrs[stage_idx];
        plan.aligned_ptr = (uint8_t *) (((uintptr_t) base + alignment - 1) & ~(uintptr_t) (alignment - 1));
        plan.aligned_offset = offset & ~(alignment - 1);
        plan.padding = offset - plan.aligned_offset;
        plan.read_size = (plan.padding + bytes + alignment - 1) & ~(alignment - 1);
        plan.bytes = bytes;
        if ((size_t) (plan.aligned_ptr - base) + plan.read_size > stream_stage_buffer_size) {
            throw std::runtime_error(format("aligned expert read of %zu bytes exceeds the pinned stream stage of %zu bytes", plan.read_size, stream_stage_buffer_size));
        }
        plan.data = plan.aligned_ptr + plan.padding;
        return plan;
    }

    void read_pinned_plan_primary(const pinned_read_plan & plan) {
        std::lock_guard<std::mutex> lock(plan.sf->mutex);
        plan.sf->file->seek(plan.aligned_offset, SEEK_SET);
        plan.sf->file->read_raw_unsafe(plan.aligned_ptr, plan.read_size);
    }

    uint8_t * finish_pinned_read_plan(const pinned_read_plan & plan, bool parallel_file) {
        llama_file * file = parallel_file ? plan.sf->parallel_file.get() : plan.sf->file.get();
        file->account_alignment_padding(plan.read_size - plan.bytes);
        stream_read_requests++;
        stream_read_bytes += plan.bytes;
        return plan.data;
    }

    uint8_t * read_streamed_experts_pinned(const ggml_tensor * w, int32_t first_expert, size_t n_experts, size_t stage_idx) {
        pinned_read_plan plan = prepare_streamed_expert_read_pinned(w, first_expert, n_experts, stage_idx);
        read_pinned_plan_primary(plan);
        return finish_pinned_read_plan(plan, false);
    }

    void sync_stream_stage_for_reuse(size_t stage_idx) {
        wait_host_tier_insert_for_stage(stage_idx);
        if (!stream_stage_used[stage_idx]) {
            return;
        }
        const uint64_t t_sync0 = stream_stats_enabled ? stream_clock_ns() : 0;
        ggml_backend_event_synchronize(stream_stage_events[stage_idx].get());
        if (stream_stats_enabled) {
            stream_event_sync_ns += stream_clock_ns() - t_sync0;
        }
        stream_stage_used[stage_idx] = false;
    }

    void upload_stream_copy_job(ggml_backend_t backend, ggml_tensor * bank, const stream_copy_job & job, const uint8_t * stage, size_t stage_idx, bool host_hit = false) {
        const uint64_t t_hash0 = stream_stats_enabled ? stream_clock_ns() : 0;
        hash_stream_upload(stage, job.bytes);
        const uint64_t t_submit0 = stream_stats_enabled ? stream_clock_ns() : 0;
        if (stream_stats_enabled) {
            stream_hash_ns += t_submit0 - t_hash0;
        }
        ggml_backend_tensor_set_async(backend, bank, stage, (size_t) job.slot*job.expert_size, job.bytes);
        const uint64_t t_submit1 = stream_stats_enabled ? stream_clock_ns() : 0;
        if (stream_stats_enabled) {
            stream_upload_submit_ns += t_submit1 - t_submit0;
            stream_uploaded_bytes += job.bytes;
            if (host_hit) {
                host_tier_upload_submit_ns += t_submit1 - t_submit0;
                host_tier_uploaded_bytes += job.bytes;
            }
        }
        ggml_backend_event_record(stream_stage_events[stage_idx].get(), backend);
        stream_stage_used[stage_idx] = true;
    }

    bool copy_host_tier_job_to_stage(const stream_copy_job & job, size_t stage_idx) {
        if (!job.host_hit) {
            return false;
        }
        if (job.n_experts != 1) {
            throw std::runtime_error("host-tier parallel copy jobs must contain exactly one expert");
        }
        auto data = host_tier_lookup(job.w, job.first_expert, job.expert_size);
        if (data == nullptr) {
            return false;
        }
        if (job.bytes > stream_stage_buffer_size) {
            throw std::runtime_error(format("host-tier expert copy of %zu bytes exceeds the pinned stream stage of %zu bytes", job.bytes, stream_stage_buffer_size));
        }
        const uint64_t t0 = stream_stats_enabled ? stream_clock_ns() : 0;
        std::memcpy(stream_stage_ptrs[stage_idx], data->data(), job.bytes);
        if (stream_stats_enabled) {
            const uint64_t ns = stream_clock_ns() - t0;
            host_tier_copy_ns.fetch_add(ns);
            host_tier_hit_copy_ns.fetch_add(ns);
        }
        return true;
    }

    void copy_stream_jobs_parallel(ggml_backend_t backend, ggml_tensor * bank, const std::vector<stream_copy_job> & jobs) {
        if (stream_stage_buffers.size() < 4) {
            throw std::runtime_error("parallel expert stream reads require four pinned stream stage buffers");
        }
        if (!stream_parallel_thread.joinable()) {
            stream_parallel_thread = std::thread([this]() { parallel_read_worker(); });
        }

        for (size_t j = 0; j < jobs.size(); j += 2) {
            const bool has_second = j + 1 < jobs.size();
            const size_t first_stage_idx = 2*((j/2) % 2);
            const size_t second_stage_idx = first_stage_idx + 1;
            const stream_copy_job & first_job = jobs[j];

            pinned_read_plan first_plan = prepare_streamed_expert_read_pinned(first_job.w, first_job.first_expert, first_job.n_experts, first_stage_idx);
            pinned_read_plan second_plan;
            bool second_parallel_pending = false;
            if (has_second && !jobs[j + 1].host_hit) {
                second_plan = prepare_streamed_expert_read_pinned(jobs[j + 1].w, jobs[j + 1].first_expert, jobs[j + 1].n_experts, second_stage_idx);
                if (second_plan.sf->parallel_file == nullptr) {
                    throw std::runtime_error("parallel streamed expert file is not open");
                }
                sync_stream_stage_for_reuse(second_stage_idx);
                submit_parallel_read(second_plan.sf->parallel_file.get(), second_plan.aligned_ptr, second_plan.aligned_offset, second_plan.read_size);
                second_parallel_pending = true;
            }

            sync_stream_stage_for_reuse(first_stage_idx);
            std::string read_error;
            uint8_t * first_stage = nullptr;
            const bool first_host_hit = copy_host_tier_job_to_stage(first_job, first_stage_idx);
            if (first_host_hit) {
                first_stage = stream_stage_ptrs[first_stage_idx];
            } else {
                const uint64_t t_read0 = stream_stats_enabled ? stream_clock_ns() : 0;
                try {
                    read_pinned_plan_primary(first_plan);
                } catch (const std::exception & err) {
                    read_error = err.what();
                }
                const uint64_t t_read1 = stream_stats_enabled ? stream_clock_ns() : 0;
                if (stream_stats_enabled) {
                    stream_read_ns += t_read1 - t_read0;
                    stream_primary_read_ns += t_read1 - t_read0;
                }
                if (read_error.empty()) {
                    first_stage = finish_pinned_read_plan(first_plan, false);
                    if (!first_job.host_hit) {
                        host_tier_note_misses(first_job.w, first_job.first_expert, first_job.n_experts, first_job.expert_size);
                    }
                    submit_host_tier_insert(first_job.w, first_job.first_expert, first_job.n_experts, first_job.expert_size, first_stage, first_stage_idx);
                }
            }
            if (first_stage != nullptr) {
                upload_stream_copy_job(backend, bank, first_job, first_stage, first_stage_idx, first_host_hit);
            }

            if (second_parallel_pending) {
                const uint64_t t_wait0 = stream_stats_enabled ? stream_clock_ns() : 0;
                wait_parallel_read();
                if (stream_stats_enabled) {
                    const uint64_t wait_ns = stream_clock_ns() - t_wait0;
                    stream_read_ns += wait_ns;
                    stream_parallel_wait_ns += wait_ns;
                }
            }
            if (!read_error.empty()) {
                throw std::runtime_error(read_error);
            }
            if (has_second) {
                const stream_copy_job & second_job = jobs[j + 1];
                uint8_t * second_stage = nullptr;
                bool second_host_hit = false;
                if (second_job.host_hit) {
                    sync_stream_stage_for_reuse(second_stage_idx);
                    second_host_hit = copy_host_tier_job_to_stage(second_job, second_stage_idx);
                    if (second_host_hit) {
                        second_stage = stream_stage_ptrs[second_stage_idx];
                    }
                }
                if (!second_host_hit) {
                    if (!second_parallel_pending) {
                        second_plan = prepare_streamed_expert_read_pinned(second_job.w, second_job.first_expert, second_job.n_experts, second_stage_idx);
                        sync_stream_stage_for_reuse(second_stage_idx);
                        const uint64_t t_read0 = stream_stats_enabled ? stream_clock_ns() : 0;
                        try {
                            read_pinned_plan_primary(second_plan);
                        } catch (const std::exception & err) {
                            GGML_ABORT("streamed expert read failed: %s", err.what());
                        }
                        const uint64_t t_read1 = stream_stats_enabled ? stream_clock_ns() : 0;
                        if (stream_stats_enabled) {
                            stream_read_ns += t_read1 - t_read0;
                            stream_primary_read_ns += t_read1 - t_read0;
                        }
                        second_stage = finish_pinned_read_plan(second_plan, false);
                    } else {
                        second_stage = finish_pinned_read_plan(second_plan, true);
                    }
                    if (!second_job.host_hit) {
                        host_tier_note_misses(second_job.w, second_job.first_expert, second_job.n_experts, second_job.expert_size);
                    }
                    submit_host_tier_insert(second_job.w, second_job.first_expert, second_job.n_experts, second_job.expert_size, second_stage, second_stage_idx);
                }
                upload_stream_copy_job(backend, bank, second_job, second_stage, second_stage_idx, second_host_hit);
            }
        }
    }

    static uint64_t stream_clock_ns() {
        return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    void hash_stream_upload(const uint8_t * data, size_t bytes) {
        if (!stream_stats_enabled || !stream_hash_enabled) {
            return;
        }
        uint64_t h = stream_upload_fnv1a64;
        for (size_t i = 0; i < bytes; ++i) {
            h = (h ^ data[i])*1099511628211ull;
        }
        stream_upload_fnv1a64 = h;
        stream_upload_hash_bytes += bytes;
    }

    void sync_stream_stage_events() {
        for (size_t i = 0; i < stream_stage_events.size(); ++i) {
            if (stream_stage_used[i]) {
                const uint64_t t0 = stream_stats_enabled ? stream_clock_ns() : 0;
                ggml_backend_event_synchronize(stream_stage_events[i].get());
                if (stream_stats_enabled) {
                    stream_event_sync_ns += stream_clock_ns() - t0;
                }
                stream_stage_used[i] = false;
            }
        }
    }

    void write_stream_stats() const {
        if (!stream_stats_enabled) {
            return;
        }
        const char * path = getenv("LLAMA_BOOM_EXPERT_STREAM_STATS_JSON");
        FILE * out = fopen(path, "w");
        if (out == nullptr) {
            return;
        }
        fprintf(out, "{\n");
        fprintf(out, "  \"schema\": \"qwen4boom.expert-stream-upload-stats.v2\",\n");
        fprintf(out, "  \"pinned_stage\": %s,\n", stream_stage_buffers.empty() ? "false" : "true");
        fprintf(out, "  \"pipeline\": %s,\n", stream_stage_pipeline ? "true" : "false");
        fprintf(out, "  \"stage_buffers\": %zu,\n", stream_stage_buffers.size());
        fprintf(out, "  \"stage_buffer_bytes\": %zu,\n", stream_stage_buffer_size);
        fprintf(out, "  \"stream_read_requests\": %llu,\n", (unsigned long long) stream_read_requests);
        fprintf(out, "  \"stream_read_bytes\": %llu,\n", (unsigned long long) stream_read_bytes);
        fprintf(out, "  \"stream_uploaded_bytes\": %llu,\n", (unsigned long long) stream_uploaded_bytes);
        fprintf(out, "  \"stream_read_ns\": %llu,\n", (unsigned long long) stream_read_ns);
        fprintf(out, "  \"stream_primary_read_ns\": %llu,\n", (unsigned long long) stream_primary_read_ns);
        fprintf(out, "  \"stream_parallel_wait_ns\": %llu,\n", (unsigned long long) stream_parallel_wait_ns);
        fprintf(out, "  \"stream_upload_submit_ns\": %llu,\n", (unsigned long long) stream_upload_submit_ns);
        fprintf(out, "  \"stream_hash_ns\": %llu,\n", (unsigned long long) stream_hash_ns);
        fprintf(out, "  \"stream_backend_sync_ns\": %llu,\n", (unsigned long long) stream_backend_sync_ns);
        fprintf(out, "  \"stream_event_sync_ns\": %llu,\n", (unsigned long long) stream_event_sync_ns);
        fprintf(out, "  \"stream_hash_enabled\": %s,\n", stream_hash_enabled ? "true" : "false");
        fprintf(out, "  \"stream_upload_fnv1a64\": \"%016llx\",\n", (unsigned long long) stream_upload_fnv1a64);
        fprintf(out, "  \"stream_upload_hash_bytes\": %llu,\n", (unsigned long long) stream_upload_hash_bytes);
        fprintf(out, "  \"parallel_read\": %s,\n", stream_parallel_read ? "true" : "false");
        fprintf(out, "  \"parallel_tasks\": %llu,\n", (unsigned long long) stream_parallel_tasks);
        fprintf(out, "  \"parallel_bytes\": %llu,\n", (unsigned long long) stream_parallel_bytes_read);
        fprintf(out, "  \"parallel_helper_wall_ns\": %llu,\n", (unsigned long long) stream_parallel_helper_wall_ns);
        fprintf(out, "  \"parallel_helper_cpu_ns\": %llu,\n", (unsigned long long) stream_parallel_helper_cpu_ns);
        fprintf(out, "  \"host_tier_enabled\": %s,\n", host_tier_capacity_bytes > 0 ? "true" : "false");
        fprintf(out, "  \"host_tier_capacity_bytes\": %zu,\n", host_tier_capacity_bytes);
        fprintf(out, "  \"host_tier_resident_bytes\": %zu,\n", host_tier_bytes);
        fprintf(out, "  \"host_tier_entries\": %zu,\n", host_tier_entries.size());
        fprintf(out, "  \"host_tier_hits\": %llu,\n", (unsigned long long) host_tier_hits);
        fprintf(out, "  \"host_tier_misses\": %llu,\n", (unsigned long long) host_tier_misses);
        fprintf(out, "  \"host_tier_hit_bytes\": %llu,\n", (unsigned long long) host_tier_hit_bytes);
        fprintf(out, "  \"host_tier_miss_bytes\": %llu,\n", (unsigned long long) host_tier_miss_bytes);
        fprintf(out, "  \"host_tier_inserted_bytes\": %llu,\n", (unsigned long long) host_tier_inserted_bytes);
        fprintf(out, "  \"host_tier_evicted_bytes\": %llu,\n", (unsigned long long) host_tier_evicted_bytes);
        fprintf(out, "  \"host_tier_evictions\": %llu,\n", (unsigned long long) host_tier_evictions);
        fprintf(out, "  \"host_tier_copy_ns\": %llu,\n", (unsigned long long) host_tier_copy_ns.load());
        fprintf(out, "  \"host_tier_insert_copy_ns\": %llu,\n", (unsigned long long) host_tier_insert_copy_ns.load());
        fprintf(out, "  \"host_tier_hit_copy_ns\": %llu,\n", (unsigned long long) host_tier_hit_copy_ns.load());
        fprintf(out, "  \"host_tier_insert_wait_ns\": %llu,\n", (unsigned long long) host_tier_insert_wait_ns.load());
        fprintf(out, "  \"host_tier_upload_submit_ns\": %llu,\n", (unsigned long long) host_tier_upload_submit_ns);
        fprintf(out, "  \"host_tier_uploaded_bytes\": %llu,\n", (unsigned long long) host_tier_uploaded_bytes);
        fprintf(out, "  \"ubatch_le_8_hits\": %zu,\n", stats_small.hits);
        fprintf(out, "  \"ubatch_le_8_misses\": %zu,\n", stats_small.misses);
        fprintf(out, "  \"ubatch_gt_8_hits\": %zu,\n", stats_large.hits);
        fprintf(out, "  \"ubatch_gt_8_misses\": %zu\n", stats_large.misses);
        fprintf(out, "}\n");
        fclose(out);
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        if (!g.lru.plan(il, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            auto copy_scale_run = [&](int32_t expert, int32_t slot, size_t n) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + expert*rows, slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                    }
                }
            };

            const bool is_streamed = model->expert_sources.find(w->name) != model->expert_sources.end();
            if (is_streamed && stream_parallel_read) {
                std::vector<stream_copy_job> jobs;
                for (size_t i = 0; i < fills.size();) {
                    size_t n = 1;
                    while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                        n++;
                    }
                    bytes += n*expert_size;
                    copy_scale_run(fills[i].expert, fills[i].slot, n);
                    for (size_t done = 0; done < n;) {
                        const size_t max_chunk = std::min(n - done, stream_stage_size/expert_size);
                        if (max_chunk == 0) {
                            throw std::runtime_error(format("expert size %zu exceeds the stream stage of %zu bytes", expert_size, stream_stage_size));
                        }
                        const int32_t first_expert = fills[i].expert + (int32_t) done;
                        size_t n_chunk = 1;
                        bool host_hit = false;
                        if (host_tier_enabled()) {
                            host_hit = host_tier_peek(w, first_expert, expert_size);
                            if (!host_hit) {
                                while (n_chunk < max_chunk && !host_tier_peek(w, first_expert + (int32_t) n_chunk, expert_size)) {
                                    n_chunk++;
                                }
                            }
                        } else {
                            n_chunk = max_chunk;
                        }
                        stream_copy_job job;
                        job.w = w;
                        job.first_expert = first_expert;
                        job.slot = fills[i].slot + (int32_t) done;
                        job.n_experts = n_chunk;
                        job.bytes = n_chunk*expert_size;
                        job.expert_size = expert_size;
                        job.host_hit = host_hit;
                        jobs.push_back(job);
                        done += n_chunk;
                    }
                    i += n;
                }
                try {
                    copy_stream_jobs_parallel(backend, bank, jobs);
                } catch (const std::exception & err) {
                    GGML_ABORT("parallel streamed expert copy failed: %s", err.what());
                }
                continue;
            }

            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                if (is_streamed) {
                    size_t done = 0;
                    while (done < n) {
                        const size_t max_chunk = std::min(n - done, stream_stage_size/expert_size);
                        if (max_chunk == 0) {
                            throw std::runtime_error(format("expert size %zu exceeds the stream stage of %zu bytes", expert_size, stream_stage_size));
                        }
                        const int32_t first_expert = fills[i].expert + (int32_t) done;
                        size_t n_chunk = 1;
                        bool host_hit = false;
                        if (host_tier_enabled()) {
                            host_hit = host_tier_peek(w, first_expert, expert_size);
                            if (!host_hit) {
                                while (n_chunk < max_chunk && !host_tier_peek(w, first_expert + (int32_t) n_chunk, expert_size)) {
                                    n_chunk++;
                                }
                            }
                        } else {
                            n_chunk = max_chunk;
                        }
                        const size_t chunk_bytes = n_chunk*expert_size;
                        std::shared_ptr<const std::vector<uint8_t>> host_data;
                        bool host_hit_effective = false;
                        if (host_hit) {
                            host_data = host_tier_lookup(w, first_expert, expert_size);
                            host_hit_effective = host_data != nullptr;
                        }
                        uint8_t * stage = nullptr;
                        size_t stage_idx = 0;
                        const uint64_t t_read0 = stream_stats_enabled ? stream_clock_ns() : 0;
                        try {
                            if (!stream_stage_buffers.empty()) {
                                stage_idx = stream_stage_idx;
                                if (stream_stage_pipeline) {
                                    sync_stream_stage_for_reuse(stage_idx);
                                }
                                if (host_hit_effective) {
                                    stage = stream_stage_ptrs[stage_idx];
                                    if (chunk_bytes > stream_stage_buffer_size) {
                                        throw std::runtime_error(format("host-tier expert copy of %zu bytes exceeds the pinned stream stage of %zu bytes", chunk_bytes, stream_stage_buffer_size));
                                    }
                                    std::memcpy(stage, host_data->data(), chunk_bytes);
                                } else {
                                    stage = read_streamed_experts_pinned(w, first_expert, n_chunk, stage_idx);
                                }
                            } else {
                                if (host_hit_effective) {
                                    std::memcpy(stream_stage.data(), host_data->data(), chunk_bytes);
                                } else {
                                    read_streamed_experts(w, first_expert, n_chunk, stream_stage.data());
                                }
                                stage = stream_stage.data();
                            }
                        } catch (const std::exception & err) {
                            GGML_ABORT("streamed expert read failed: %s", err.what());
                        }
                        const uint64_t t_submit0 = stream_stats_enabled ? stream_clock_ns() : 0;
                        if (stream_stats_enabled) {
                            if (host_hit_effective) {
                                const uint64_t ns = t_submit0 - t_read0;
                                host_tier_copy_ns.fetch_add(ns);
                                host_tier_hit_copy_ns.fetch_add(ns);
                            } else {
                                stream_read_ns += t_submit0 - t_read0;
                                stream_primary_read_ns += t_submit0 - t_read0;
                            }
                        }
                        if (host_tier_enabled() && !host_hit_effective) {
                            if (!host_hit) {
                                host_tier_note_misses(w, first_expert, n_chunk, expert_size);
                            }
                            submit_host_tier_insert(w, first_expert, n_chunk, expert_size, stage, stage_idx);
                        }
                        hash_stream_upload(stage, chunk_bytes);
                        const uint64_t t_hash1 = stream_stats_enabled ? stream_clock_ns() : 0;
                        if (stream_stats_enabled) {
                            stream_hash_ns += t_hash1 - t_submit0;
                        }
                        const uint64_t t_submit_start = stream_stats_enabled ? t_hash1 : 0;
                        ggml_backend_tensor_set_async(backend, bank, stage, (fills[i].slot + (int32_t) done)*expert_size, chunk_bytes);
                        const uint64_t t_submit1 = stream_stats_enabled ? stream_clock_ns() : 0;
                        if (stream_stats_enabled) {
                            stream_upload_submit_ns += t_submit1 - t_submit_start;
                            stream_uploaded_bytes += chunk_bytes;
                            if (host_hit_effective) {
                                host_tier_upload_submit_ns += t_submit1 - t_submit_start;
                                host_tier_uploaded_bytes += chunk_bytes;
                            }
                        }
                        if (stream_stage_pipeline) {
                            ggml_backend_event_record(stream_stage_events[stage_idx].get(), backend);
                            stream_stage_used[stage_idx] = true;
                            stream_stage_idx = (stream_stage_idx + 1) % stream_stage_buffers.size();
                        } else {
                            ggml_backend_synchronize(backend);
                            if (stream_stats_enabled) {
                                stream_backend_sync_ns += stream_clock_ns() - t_submit1;
                            }
                        }
                        done += n_chunk;
                    }
                } else {
                    ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size);
                }
                bytes += n*expert_size;
                copy_scale_run(fills[i].expert, fills[i].slot, n);
                i += n;
            }
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        // conservative within-layer pipeline boundary: all expert data copies are complete before
        // the slot map can expose the slots to later compute or to a later eviction plan
        sync_stream_stage_events();

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        return true;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (stream_read_requests > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: streamed experts: %llu reads, %.2f MiB logical GGUF bytes\n",
                (unsigned long long) stream_read_requests, stream_read_bytes/1024.0/1024.0);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    const std::array<ggml_tensor *, 4> expert_weights = { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps };
    const bool streamed_layer = std::any_of(expert_weights.begin(), expert_weights.end(), [&](const ggml_tensor * w) {
        return w != nullptr && pimpl->model->expert_sources.find(w->name) != pimpl->model->expert_sources.end();
    });
    auto no_lookup = [&](const char * reason) {
        if (streamed_layer) {
            throw std::runtime_error(format("streamed MoE experts cannot be used without a cache lookup in layer %d: %s", il, reason));
        }
        return llama_moe_cache_lookup{};
    };

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !streamed_layer && !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        if (streamed_layer) {
            const int32_t ig = il >= 0 && il < (int32_t) pimpl->layers.size() ? pimpl->layers[il].ig : -2;
            const int64_t slot_map_len = il >= 0 && il < (int32_t) pimpl->layers.size() && pimpl->layers[il].slot_map != nullptr ? pimpl->layers[il].slot_map->ne[1] : 0;
            const int32_t n_slots = ig >= 0 && ig < (int32_t) pimpl->groups.size() ? pimpl->groups[ig].n_slots : -1;
            throw std::runtime_error(format(
                "streamed MoE experts cannot be used without a cache lookup in layer %d: no slot map is available for this batch or layer (n_tokens=%lld, n_expert_used=%lld, max_batch=%lld, slot_map_len=%lld, group=%d, group_slots=%d)",
                il, (long long) selected_experts->ne[1], (long long) selected_experts->ne[0], (long long) llama_moe_cache::impl::max_batch,
                (long long) slot_map_len, (int) ig, (int) n_slots));
        }
        return no_lookup("no slot map is available for this batch or layer");
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return no_lookup("the expert tensor is not bound to a cache bank");
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s))) {
            return no_lookup("the cache backend does not support the cached expert matmul");
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return no_lookup("the cache backend does not support the slot lookup");
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
    return pimpl->get_scales(w, kind);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}
