// Independent payload-correct cold KV pager cross-check prototype.
// Cloud Linux/O_DIRECT measurement only; not target-hardware evidence.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <list>
#include <string>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static uint64_t proc_read_bytes() {
    FILE * f = fopen("/proc/self/io", "r");
    if (!f) return 0;
    char line[256];
    uint64_t v = 0;
    while (fgets(line, sizeof line, f)) {
        if (!strncmp(line, "read_bytes:", 11)) {
            sscanf(line + 11, "%lu", &v);
            break;
        }
    }
    fclose(f);
    return v;
}

static uint64_t proc_peak_rss_bytes() {
    FILE * f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    uint64_t v = 0;
    while (fgets(line, sizeof line, f)) {
        if (!strncmp(line, "VmHWM:", 6)) {
            sscanf(line + 6, "%lu", &v);
            break;
        }
    }
    fclose(f);
    return v * 1024;
}

static size_t align_up(size_t v, size_t a) {
    return (v + a - 1) / a * a;
}

static void fill_pool_layer(uint8_t * dst, uint32_t pool, uint32_t layer, size_t bytes) {
    uint64_t s = 0x9e3779b97f4a7c15ull ^ (uint64_t) pool * 0xbf58476d1ce4e5b9ull ^ (uint64_t) layer * 0x94d049bb133111ebull;
    for (size_t i = 0; i < bytes; i += 8) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        size_t n = std::min<size_t>(8, bytes - i);
        memcpy(dst + i, &s, n);
    }
}

struct layout_cfg {
    size_t payload_per_layer = 4352;
    int n_layers = 10;
    uint32_t n_pools = 32768;
    size_t pool_stride = 43520;
    size_t file_bytes = 0;
};

struct trace_data {
    std::vector<std::pair<int, std::vector<int>>> positions;
    int max_pool_id = -1;
    int source_pool_span = 0;
    bool malformed = false;
};

static bool read_exact(FILE * f, void * dst, size_t bytes) {
    return fread(dst, 1, bytes, f) == bytes;
}

static trace_data load_trace(const char * path) {
    trace_data out;
    FILE * f = fopen(path, "rb");
    if (!f) {
        out.malformed = true;
        return out;
    }
    uint32_t nt = 0;
    if (!read_exact(f, &nt, 4) || nt == 0 || nt > 1000000) {
        out.malformed = true;
        fclose(f);
        return out;
    }
    out.positions.resize(nt);
    for (auto & rec : out.positions) {
        int32_t pos = 0;
        uint32_t n = 0;
        if (!read_exact(f, &pos, 4) || !read_exact(f, &n, 4) || n == 0 || n > 4096) {
            out.malformed = true;
            fclose(f);
            return out;
        }
        rec.first = pos;
        rec.second.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            int32_t p = 0;
            if (!read_exact(f, &p, 4) || p < 0) {
                out.malformed = true;
                fclose(f);
                return out;
            }
            rec.second[i] = p;
            out.max_pool_id = std::max(out.max_pool_id, (int) p);
        }
    }
    int extra = fgetc(f);
    if (extra != EOF) {
        out.malformed = true;
    }
    fclose(f);
    out.source_pool_span = out.max_pool_id + 1;
    return out;
}

static int scale_pool(int pool, const trace_data & trace, const layout_cfg & cfg) {
    return (int) ((int64_t) pool * cfg.n_pools / trace.source_pool_span);
}

static void build_file(const char * path, const layout_cfg & cfg) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        perror("open build");
        exit(2);
    }
    std::vector<uint8_t> payload(cfg.payload_per_layer);
    for (uint32_t p = 0; p < cfg.n_pools; ++p) {
        for (int layer = 0; layer < cfg.n_layers; ++layer) {
            fill_pool_layer(payload.data(), p, layer, payload.size());
            off_t off = (off_t) ((size_t) p * cfg.pool_stride + (size_t) layer * cfg.payload_per_layer);
            ssize_t n = pwrite(fd, payload.data(), payload.size(), off);
            if (n != (ssize_t) payload.size()) {
                perror("pwrite build");
                close(fd);
                exit(2);
            }
        }
    }
    if (close(fd) != 0) {
        perror("close build");
        exit(2);
    }
}

struct slice_cache {
    size_t capacity_bytes;
    size_t current_bytes = 0;
    size_t payload_bytes;
    std::list<uint64_t> lru;
    struct entry {
        std::list<uint64_t>::iterator it;
        std::vector<uint8_t> payload;
    };
    std::unordered_map<uint64_t, entry> map;
    size_t hits = 0;
    size_t misses = 0;
    size_t evictions = 0;
    size_t corruption_detected = 0;

    static uint64_t key(uint32_t pool, uint32_t layer) {
        return ((uint64_t) pool << 32) | layer;
    }

    slice_cache(size_t cap, size_t payload) : capacity_bytes(cap), payload_bytes(payload) {}

    entry * find(uint64_t k) {
        auto it = map.find(k);
        if (it == map.end()) return nullptr;
        lru.erase(it->second.it);
        lru.push_front(k);
        it->second.it = lru.begin();
        return &it->second;
    }

    void erase(uint64_t k) {
        auto it = map.find(k);
        if (it == map.end()) return;
        current_bytes -= it->second.payload.size();
        lru.erase(it->second.it);
        map.erase(it);
    }

    void insert(uint64_t k, const uint8_t * payload) {
        erase(k);
        while (current_bytes + payload_bytes > capacity_bytes && !lru.empty()) {
            uint64_t victim = lru.back();
            auto vit = map.find(victim);
            if (vit != map.end()) {
                current_bytes -= vit->second.payload.size();
                map.erase(vit);
            }
            lru.pop_back();
            evictions++;
        }
        if (current_bytes + payload_bytes > capacity_bytes) return;
        lru.push_front(k);
        entry e;
        e.it = lru.begin();
        e.payload.assign(payload, payload + payload_bytes);
        map.emplace(k, std::move(e));
        current_bytes += payload_bytes;
    }
};

struct whole_cache {
    size_t capacity_bytes;
    size_t current_bytes = 0;
    size_t payload_bytes;
    std::list<uint32_t> lru;
    struct entry {
        std::list<uint32_t>::iterator it;
        std::vector<uint8_t> payload;
    };
    std::unordered_map<uint32_t, entry> map;
    size_t hits = 0;
    size_t misses = 0;
    size_t evictions = 0;
    size_t corruption_detected = 0;

    whole_cache(size_t cap, size_t payload) : capacity_bytes(cap), payload_bytes(payload) {}

    entry * find(uint32_t k) {
        auto it = map.find(k);
        if (it == map.end()) return nullptr;
        lru.erase(it->second.it);
        lru.push_front(k);
        it->second.it = lru.begin();
        return &it->second;
    }

    void erase(uint32_t k) {
        auto it = map.find(k);
        if (it == map.end()) return;
        current_bytes -= it->second.payload.size();
        lru.erase(it->second.it);
        map.erase(it);
    }

    void insert(uint32_t k, const uint8_t * payload) {
        erase(k);
        while (current_bytes + payload_bytes > capacity_bytes && !lru.empty()) {
            uint32_t victim = lru.back();
            auto vit = map.find(victim);
            if (vit != map.end()) {
                current_bytes -= vit->second.payload.size();
                map.erase(vit);
            }
            lru.pop_back();
            evictions++;
        }
        if (current_bytes + payload_bytes > capacity_bytes) return;
        lru.push_front(k);
        entry e;
        e.it = lru.begin();
        e.payload.assign(payload, payload + payload_bytes);
        map.emplace(k, std::move(e));
        current_bytes += payload_bytes;
    }
};

struct run_result {
    std::string mode;
    uint64_t read_bytes_delta = 0;
    uint64_t aligned_read_request_bytes = 0;
    uint64_t payload_bytes_delivered = 0;
    uint64_t verified_hit_payload_bytes = 0;
    uint64_t verified_miss_payload_bytes = 0;
    double seconds = 0;
    uint64_t peak_rss_bytes = 0;
    size_t hits = 0;
    size_t misses = 0;
    size_t evictions = 0;
    size_t demands = 0;
    int verify_errors = 0;
    int io_errors = 0;
    int corruption_detected = 0;
};

static bool verify_payload(const uint8_t * got, uint32_t pool, uint32_t layer, size_t bytes) {
    std::vector<uint8_t> expect(bytes);
    fill_pool_layer(expect.data(), pool, layer, bytes);
    return memcmp(got, expect.data(), bytes) == 0;
}

static bool read_exact_window(int fd, uint8_t * buf, size_t bytes, off_t off) {
    ssize_t n = pread(fd, buf, bytes, off);
    return n == (ssize_t) bytes;
}

static bool read_pool_layer(int fd, const layout_cfg & cfg, uint32_t pool, uint32_t layer, uint8_t * payload, size_t * aligned_bytes, uint8_t * window, size_t window_cap) {
    if (pool >= cfg.n_pools || layer >= (uint32_t) cfg.n_layers) return false;
    size_t raw_off = (size_t) pool * cfg.pool_stride + (size_t) layer * cfg.payload_per_layer;
    size_t aligned_off = raw_off / 512 * 512;
    size_t bias = raw_off - aligned_off;
    size_t bytes = align_up(bias + cfg.payload_per_layer, 512);
    if (bytes > window_cap) return false;
    if (!read_exact_window(fd, window, bytes, (off_t) aligned_off)) return false;
    memcpy(payload, window + bias, cfg.payload_per_layer);
    if (aligned_bytes) *aligned_bytes += bytes;
    return true;
}

static run_result run_slice(int fd, const layout_cfg & cfg, const trace_data & trace, size_t cache_pool_equivalent) {
    run_result r;
    r.mode = "packed-payload-slice-pool-layer-key";
    const size_t cap = cache_pool_equivalent * cfg.pool_stride;
    slice_cache cache(cap, cfg.payload_per_layer);
    uint8_t * window = (uint8_t *) aligned_alloc(4096, 8192);
    std::vector<uint8_t> payload(cfg.payload_per_layer);
    uint64_t r0 = proc_read_bytes();
    double t0 = now_s();
    for (const auto & rec : trace.positions) {
        for (int layer = 0; layer < cfg.n_layers; ++layer) {
            for (int src_pool : rec.second) {
                uint32_t pool = (uint32_t) scale_pool(src_pool, trace, cfg);
                uint64_t k = slice_cache::key(pool, layer);
                r.demands++;
                bool have = false;
                if (auto * e = cache.find(k)) {
                    if (verify_payload(e->payload.data(), pool, layer, cfg.payload_per_layer)) {
                        cache.hits++;
                        r.verified_hit_payload_bytes += cfg.payload_per_layer;
                        have = true;
                    } else {
                        r.verify_errors++;
                        cache.corruption_detected++;
                        cache.erase(k);
                    }
                }
                if (!have) {
                    cache.misses++;
                    if (!read_pool_layer(fd, cfg, pool, layer, payload.data(), &r.aligned_read_request_bytes, window, 8192)) {
                        r.io_errors++;
                        continue;
                    }
                    if (!verify_payload(payload.data(), pool, layer, cfg.payload_per_layer)) {
                        r.verify_errors++;
                        continue;
                    }
                    r.verified_miss_payload_bytes += cfg.payload_per_layer;
                    cache.insert(k, payload.data());
                }
                r.payload_bytes_delivered += cfg.payload_per_layer;
            }
        }
    }
    r.seconds = now_s() - t0;
    r.read_bytes_delta = proc_read_bytes() - r0;
    r.hits = cache.hits;
    r.misses = cache.misses;
    r.evictions = cache.evictions;
    r.corruption_detected = cache.corruption_detected;
    r.peak_rss_bytes = proc_peak_rss_bytes();
    free(window);
    return r;
}

static run_result run_whole(int fd, const layout_cfg & cfg, const trace_data & trace, size_t cache_pool_equivalent) {
    run_result r;
    r.mode = "packed-payload-wholepool-key";
    const size_t cap = cache_pool_equivalent * cfg.pool_stride;
    whole_cache cache(cap, cfg.pool_stride);
    uint8_t * window = (uint8_t *) aligned_alloc(4096, cfg.pool_stride + 4096);
    std::vector<uint8_t> expect(cfg.payload_per_layer);
    uint64_t r0 = proc_read_bytes();
    double t0 = now_s();
    for (const auto & rec : trace.positions) {
        for (int layer = 0; layer < cfg.n_layers; ++layer) {
            for (int src_pool : rec.second) {
                uint32_t pool = (uint32_t) scale_pool(src_pool, trace, cfg);
                r.demands++;
                bool have = false;
                if (auto * e = cache.find(pool)) {
                    const uint8_t * slice = e->payload.data() + (size_t) layer * cfg.payload_per_layer;
                    if (verify_payload(slice, pool, layer, cfg.payload_per_layer)) {
                        cache.hits++;
                        r.verified_hit_payload_bytes += cfg.payload_per_layer;
                        have = true;
                    } else {
                        r.verify_errors++;
                        cache.corruption_detected++;
                        cache.erase(pool);
                    }
                }
                if (!have) {
                    cache.misses++;
                    if (!read_exact_window(fd, window, cfg.pool_stride, (off_t) ((size_t) pool * cfg.pool_stride))) {
                        r.io_errors++;
                        continue;
                    }
                    r.aligned_read_request_bytes += cfg.pool_stride;
                    bool ok = true;
                    for (int l = 0; l < cfg.n_layers; ++l) {
                        if (!verify_payload(window + (size_t) l * cfg.payload_per_layer, pool, l, cfg.payload_per_layer)) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) {
                        r.verify_errors++;
                        continue;
                    }
                    r.verified_miss_payload_bytes += cfg.payload_per_layer;
                    cache.insert(pool, window);
                }
                r.payload_bytes_delivered += cfg.payload_per_layer;
            }
        }
    }
    r.seconds = now_s() - t0;
    r.read_bytes_delta = proc_read_bytes() - r0;
    r.hits = cache.hits;
    r.misses = cache.misses;
    r.evictions = cache.evictions;
    r.corruption_detected = cache.corruption_detected;
    r.peak_rss_bytes = proc_peak_rss_bytes();
    free(window);
    return r;
}

struct negative_result {
    int passed = 0;
    int total = 0;
    int corruption_detected = 0;
};

static negative_result run_negative(int fd, const layout_cfg & cfg, const trace_data & trace, const char * dir) {
    negative_result out;
    uint8_t * window = (uint8_t *) aligned_alloc(4096, 8192);
    std::vector<uint8_t> payload(cfg.payload_per_layer);
    size_t aligned_bytes = 0;

    out.total++;
    if (!read_pool_layer(fd, cfg, cfg.n_pools, 0, payload.data(), &aligned_bytes, window, 8192)) out.passed++;

    out.total++;
    if (!read_pool_layer(fd, cfg, 0, cfg.n_layers, payload.data(), &aligned_bytes, window, 8192)) out.passed++;

    out.total++;
    ssize_t bad = pread(fd, window, 512, 511);
    if (bad < 0) out.passed++;

    out.total++;
    std::string malformed = std::string(dir) + "/malformed_trace.bin";
    FILE * mf = fopen(malformed.c_str(), "wb");
    if (mf) {
        uint32_t n = 1;
        fwrite(&n, 4, 1, mf);
        fputc(1, mf);
        fclose(mf);
    }
    trace_data mt = load_trace(malformed.c_str());
    if (mt.malformed) out.passed++;

    out.total++;
    slice_cache cache(cfg.pool_stride, cfg.payload_per_layer);
    uint32_t pool = (uint32_t) scale_pool(trace.positions[0].second[0], trace, cfg);
    uint32_t layer = 0;
    uint64_t k = slice_cache::key(pool, layer);
    aligned_bytes = 0;
    bool read_ok = read_pool_layer(fd, cfg, pool, layer, payload.data(), &aligned_bytes, window, 8192);
    bool verify_ok = read_ok && verify_payload(payload.data(), pool, layer, cfg.payload_per_layer);
    if (verify_ok) cache.insert(k, payload.data());
    auto * e = cache.find(k);
    if (e && !e->payload.empty()) e->payload[17] ^= 0xff;
    bool detected = false;
    if (e && !verify_payload(e->payload.data(), pool, layer, cfg.payload_per_layer)) {
        detected = true;
        cache.corruption_detected++;
        cache.erase(k);
    }
    if (verify_ok && detected && cache.map.find(k) == cache.map.end()) out.passed++;
    out.corruption_detected = cache.corruption_detected;

    out.total++;
    slice_cache failed_read_cache(cfg.pool_stride, cfg.payload_per_layer);
    aligned_bytes = 0;
    bool failed_read = read_pool_layer(fd, cfg, cfg.n_pools, 0, payload.data(), &aligned_bytes, window, 8192);
    bool failed_verify = failed_read && verify_payload(payload.data(), cfg.n_pools, 0, cfg.payload_per_layer);
    if (failed_verify) failed_read_cache.insert(slice_cache::key(cfg.n_pools, 0), payload.data());
    if (!failed_read && failed_read_cache.map.empty()) out.passed++;

    free(window);
    return out;
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s build|run|negative TRACE FILE MODE CACHE_POOL_EQUIV [WORKDIR]\n", argv[0]);
        return 2;
    }
    const char * command = argv[1];
    const char * trace_path = argv[2];
    const char * file_path = argv[3];
    const char * mode = argv[4];
    size_t cache_pool_equivalent = argc > 5 ? strtoull(argv[5], nullptr, 10) : 64;
    const char * workdir = argc > 6 ? argv[6] : "/tmp";

    layout_cfg cfg;
    cfg.file_bytes = (size_t) cfg.n_pools * cfg.pool_stride;
    if (!strcmp(command, "build")) {
        build_file(file_path, cfg);
        printf("{\"mode\":\"build\",\"file_bytes\":%zu,\"pool_stride\":%zu,\"status\":\"PASS\"}\n", cfg.file_bytes, cfg.pool_stride);
        return 0;
    }

    trace_data trace = load_trace(trace_path);
    if (trace.malformed) {
        fprintf(stderr, "malformed trace\n");
        return 1;
    }
    int fd = open(file_path, O_RDONLY | O_DIRECT);
    if (fd < 0) {
        perror("open direct");
        return 2;
    }

    if (!strcmp(command, "negative")) {
        negative_result n = run_negative(fd, cfg, trace, workdir);
        close(fd);
        printf("{\"mode\":\"negative-tests\",\"passed\":%d,\"total\":%d,\"corruption_detected\":%d,\"trace_source_pool_span\":%d,\"trace_max_pool_id\":%d,\"peak_rss_bytes\":%lu}\n", n.passed, n.total, n.corruption_detected, trace.source_pool_span, trace.max_pool_id, proc_peak_rss_bytes());
        return n.passed == n.total ? 0 : 1;
    }

    if (strcmp(command, "run")) {
        fprintf(stderr, "unknown command\n");
        close(fd);
        return 2;
    }

    run_result r;
    if (!strcmp(mode, "slice")) {
        r = run_slice(fd, cfg, trace, cache_pool_equivalent);
    } else if (!strcmp(mode, "whole")) {
        r = run_whole(fd, cfg, trace, cache_pool_equivalent);
    } else {
        fprintf(stderr, "unknown mode\n");
        close(fd);
        return 2;
    }
    close(fd);
    double per_position = trace.positions.empty() ? 0.0 : (double) r.read_bytes_delta / trace.positions.size();
    printf("{\"mode\":\"%s\",\"cache_pool_equivalent\":%zu,\"cache_capacity_bytes\":%zu,\"read_bytes_delta\":%lu,\"aligned_read_request_bytes\":%lu,\"read_bytes_per_position\":%.0f,\"aligned_request_bytes_per_position\":%.0f,\"seconds\":%.3f,\"peak_rss_bytes\":%lu,\"hits\":%zu,\"misses\":%zu,\"evictions\":%zu,\"demands\":%zu,\"payload_bytes_delivered\":%lu,\"verified_hit_payload_bytes\":%lu,\"verified_miss_payload_bytes\":%lu,\"verify_errors\":%d,\"io_errors\":%d,\"corruption_detected\":%d,\"trace_positions\":%zu,\"trace_source_pool_span\":%d,\"trace_max_pool_id\":%d,\"status\":\"%s\"}\n",
        r.mode.c_str(), cache_pool_equivalent, cache_pool_equivalent * cfg.pool_stride, r.read_bytes_delta, r.aligned_read_request_bytes, per_position,
        trace.positions.empty() ? 0.0 : (double) r.aligned_read_request_bytes / trace.positions.size(), r.seconds, r.peak_rss_bytes,
        r.hits, r.misses, r.evictions, r.demands, r.payload_bytes_delivered, r.verified_hit_payload_bytes, r.verified_miss_payload_bytes,
        r.verify_errors, r.io_errors, r.corruption_detected, trace.positions.size(), trace.source_pool_span, trace.max_pool_id,
        (r.verify_errors == 0 && r.io_errors == 0) ? "PASS" : "FAIL");
    return (r.verify_errors == 0 && r.io_errors == 0) ? 0 : 1;
}
