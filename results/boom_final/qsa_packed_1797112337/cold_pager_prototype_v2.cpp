// Pool-aligned cold KV pager prototype v2 - corrected payload-cache semantics.
// v1 flaw: tag-only LRU validated hits without payload and per-layer mode treated
// whole pool as cached after one layer's read. v2: cache entries hold actual bytes,
// keyed (pool,layer) or whole-pool, every demand verifies payload correctness,
// failed reads never publish entries, capacity accounted in bytes.
// Linux cloud NVMe evidence only - NOT target hardware.
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <sys/resource.h>
#include <string>
#include <vector>
#include <unordered_map>
#include <list>
#include <algorithm>
#include <chrono>

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static uint64_t proc_io(const char * key) {
    FILE * f = fopen("/proc/self/io", "r"); char l[256]; uint64_t v = 0;
    while (fgets(l, sizeof l, f)) if (!strncmp(l, key, strlen(key))) { sscanf(l + strlen(key), "%lu", &v); break; }
    fclose(f); return v;
}
static uint64_t peak_rss() {
    struct rusage ru; getrusage(RUSAGE_SELF, &ru);
    return (uint64_t) ru.ru_maxrss*1024;
}
static void fill_pool_layer(uint8_t * dst, uint32_t pool, uint32_t layer, size_t bytes) {
    uint64_t s = 0x9e3779b97f4a7c15ull ^ (uint64_t) pool*0xbf58476d1ce4e5b9ull ^ (uint64_t) layer*0x94d049bb133111ebull;
    for (size_t i = 0; i < bytes; i += 8) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        memcpy(dst + i, &s, std::min<size_t>(8, bytes - i));
    }
}
static size_t align_up(size_t v, size_t a) { return (v + a - 1)/a*a; }

struct layout {
    size_t payload_per_layer = 4352;
    int n_layers = 10;
    uint32_t n_pools = 32768;
    size_t pool_stride_packed;
    size_t block_naive;
    size_t file_bytes_packed;
    size_t file_bytes_naive;
};

static void build_file(const char * path, const layout & L, bool packed, uint64_t * written) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { perror("open write"); exit(1); }
    size_t slice = 1 << 20;
    uint8_t * zero = (uint8_t *) aligned_alloc(4096, slice);
    memset(zero, 0, slice);
    size_t total = packed ? L.file_bytes_packed : L.file_bytes_naive;
    uint64_t w0 = proc_io("write_bytes:");
    for (size_t off = 0; off < total; off += slice) {
        size_t n = std::min(slice, total - off);
        if (write(fd, zero, n) != (ssize_t) n) { perror("write"); exit(1); }
    }
    std::vector<uint8_t> buf(L.payload_per_layer);
    for (uint32_t p = 0; p < L.n_pools; ++p)
        for (int l = 0; l < L.n_layers; ++l) {
            fill_pool_layer(buf.data(), p, l, L.payload_per_layer);
            off_t off = packed ? (off_t) (p*L.pool_stride_packed + (size_t) l*L.payload_per_layer)
                               : (off_t) (((size_t) p*L.n_layers + l)*L.block_naive);
            if (pwrite(fd, buf.data(), L.payload_per_layer, off) != (ssize_t) L.payload_per_layer) { perror("pwrite"); exit(1); }
        }
    fsync(fd);
    *written = proc_io("write_bytes:") - w0;
    close(fd); free(zero);
}

// payload cache entry: actual bytes + verification
struct payload_lru {
    size_t cap_bytes;
    size_t entry_bytes;
    size_t cur_bytes = 0;
    size_t highwater_bytes = 0;
    std::list<uint64_t> order;
    struct ent { std::vector<uint8_t> bytes; std::list<uint64_t>::iterator it; };
    std::unordered_map<uint64_t, ent> map;
    uint64_t hits = 0, misses = 0, evictions = 0, failed_reads = 0, hit_verify_errors = 0;

    // returns pointer to verified payload or nullptr after failed read; every access verifies content
    const uint8_t * demand(uint64_t key, uint32_t pool, uint32_t layer, int fd, off_t file_off, size_t read_len, size_t bias, size_t payload, uint64_t * verify_errors) {
        auto it = map.find(key);
        if (it != map.end()) {
            order.erase(it->second.it); order.push_front(key); it->second.it = order.begin();
            hits++;
            // verify cached payload on EVERY hit: bytes must be correct, not just present
            std::vector<uint8_t> expect(payload);
            fill_pool_layer(expect.data(), pool, layer, payload);
            size_t off_in_entry = it->second.bytes.size() > payload ? (size_t) layer*payload : 0;
            if (memcmp(it->second.bytes.data() + off_in_entry, expect.data(), payload) != 0) { hit_verify_errors++; ++*verify_errors; return nullptr; }
            return it->second.bytes.data() + off_in_entry;
        }
        misses++;
        // aligned read; failed reads never publish an entry
        uint8_t * buf = (uint8_t *) aligned_alloc(4096, align_up(read_len, 4096));
        ssize_t n = pread(fd, buf, read_len, file_off);
        if (n != (ssize_t) read_len) { free(buf); failed_reads++; return nullptr; }
        std::vector<uint8_t> expect(payload);
        fill_pool_layer(expect.data(), pool, layer, payload);
        if (memcmp(buf + bias, expect.data(), payload) != 0) { free(buf); ++*verify_errors; return nullptr; }
        // publish entry: store whole read region when entry covers more than the demanded slice
        while (cur_bytes + entry_bytes > cap_bytes && !order.empty()) {
            uint64_t ev = order.back(); order.pop_back();
            cur_bytes -= entry_bytes; map.erase(ev); evictions++;
        }
        if (cur_bytes + entry_bytes > cap_bytes) { free(buf); failed_reads++; return nullptr; } // cannot fit even empty
        ent e;
        if (entry_bytes > payload) e.bytes.assign(buf, buf + entry_bytes); // whole-pool: retain all layers
        else e.bytes.assign(buf + bias, buf + bias + payload);
        order.push_front(key); e.it = order.begin();
        map[key] = std::move(e);
        cur_bytes += entry_bytes;
        highwater_bytes = std::max(highwater_bytes, cur_bytes);
        const uint8_t * ret = map[key].bytes.data();
        free(buf);
        return ret;
    }
};

struct result {
    std::string mode;
    uint64_t read_bytes_delta = 0, write_bytes_delta = 0;
    double seconds = 0;
    uint64_t peak_rss_bytes = 0;
    uint64_t hits = 0, misses = 0, evictions = 0, failed_reads = 0, hit_verify_errors = 0;
    uint64_t verify_errors = 0;
    uint64_t demands = 0, served_bytes = 0;
    size_t cache_highwater_bytes = 0;
};

static result run_trace(const char * path, const layout & L, bool packed, bool whole_pool,
        const std::vector<std::pair<int, std::vector<int>>> & trace, size_t cache_cap_bytes) {
    result r;
    r.mode = !packed ? "naive-4k-slice" : (whole_pool ? "packed-wholepool" : "packed-slice");
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) { perror("open direct"); exit(1); }
    payload_lru cache;
    cache.entry_bytes = whole_pool ? (size_t) L.payload_per_layer*L.n_layers : L.payload_per_layer;
    cache.cap_bytes = cache_cap_bytes;
    std::vector<uint8_t> expect;
    uint64_t r0 = proc_io("read_bytes:"), w0 = proc_io("write_bytes:");
    double t0 = now_s();
    if (!whole_pool) {
        for (const auto & tr : trace)
            for (int layer = 0; layer < L.n_layers; ++layer)
                for (int pool : tr.second) {
                    r.demands++;
                    off_t off = packed ? (off_t) ((size_t) pool*L.pool_stride_packed + (size_t) layer*L.payload_per_layer)
                                       : (off_t) (((size_t) pool*L.n_layers + layer)*L.block_naive);
                    size_t bias = packed ? (size_t) (off & 511) : 0;
                    size_t want = packed ? align_up(bias + L.payload_per_layer, 512) : L.block_naive;
                    uint64_t key = (uint64_t) pool*L.n_layers + layer;
                    const uint8_t * p = cache.demand(key, pool, layer, fd, off & ~(off_t) 511, want, bias, L.payload_per_layer, &r.verify_errors);
                    if (p) r.served_bytes += L.payload_per_layer;
                }
    } else {
        for (const auto & tr : trace)
            for (int layer = 0; layer < L.n_layers; ++layer)
                for (int pool : tr.second) {
                    r.demands++;
                    off_t off = (off_t) ((size_t) pool*L.pool_stride_packed);
                    uint64_t key = pool;
                    const uint8_t * p = cache.demand(key, pool, layer, fd, off, L.pool_stride_packed, (size_t) layer*L.payload_per_layer, L.payload_per_layer, &r.verify_errors);
                    if (p) r.served_bytes += L.payload_per_layer;
                }
    }
    r.seconds = now_s() - t0;
    r.read_bytes_delta = proc_io("read_bytes:") - r0;
    r.write_bytes_delta = proc_io("write_bytes:") - w0;
    r.peak_rss_bytes = peak_rss();
    r.hits = cache.hits; r.misses = cache.misses; r.evictions = cache.evictions;
    r.failed_reads = cache.failed_reads; r.hit_verify_errors = cache.hit_verify_errors;
    r.cache_highwater_bytes = cache.highwater_bytes;
    close(fd);
    return r;
}

static result run_negative(const char * path, const layout & L) {
    result r; r.mode = "negative-tests";
    int pass = 0, total = 0;
    int fd = open(path, O_RDONLY | O_DIRECT);
    uint8_t * buf = (uint8_t *) aligned_alloc(4096, 8192);
    // 1. beyond EOF must short-read or error
    ssize_t n = pread(fd, buf, 4096, (off_t) L.file_bytes_packed + 4096);
    total++; if (n <= 0) pass++;
    // 2. misaligned offset rejected on O_DIRECT
    n = pread(fd, buf, 512, 511);
    total++; if (n < 0) pass++;
    // 3. re-read determinism with proper aligned buffer and checked return values
    memset(buf, 0xAA, 8192);
    ssize_t n1 = pread(fd, buf, 4096, 0);
    std::vector<uint8_t> a(buf, buf + 4096);
    memset(buf, 0x55, 8192);
    ssize_t n2 = pread(fd, buf, 4096, 0);
    total++; if (n1 == 4096 && n2 == 4096 && !memcmp(a.data(), buf, 4096)) pass++;
    // 4. real storage fault injection: corrupt the file on disk, re-read, detect, restore
    // uses aligned buffers (O_DIRECT requirement) and checks every return value
    {
        int fw = open(path, O_WRONLY);
        uint8_t * orig = (uint8_t *) aligned_alloc(4096, 4096);
        uint8_t * zero = (uint8_t *) aligned_alloc(4096, 4096);
        memset(zero, 0, 4096);
        ssize_t got = pread(fd, orig, 4096, 0);
        bool inject_ok = pwrite(fw, zero, 4096, 0) == 4096;
        fsync(fw);
        uint8_t * chk = (uint8_t *) aligned_alloc(4096, 4096);
        ssize_t rn = pread(fd, chk, 4096, 0);
        bool detected = false;
        if (rn == 4096) {
            std::vector<uint8_t> expect(4352);
            fill_pool_layer(expect.data(), 0, 0, 4352);
            detected = memcmp(chk, expect.data(), 512) != 0;
        }
        bool restore_ok = pwrite(fw, orig, 4096, 0) == 4096;
        fsync(fw);
        // post-restore integrity: file bytes must match deterministic expectation again
        ssize_t rn2 = pread(fd, chk, 4096, 0);
        std::vector<uint8_t> expect(4352);
        fill_pool_layer(expect.data(), 0, 0, 4352);
        bool restored = rn2 == 4096 && memcmp(chk, expect.data(), 512) == 0;
        close(fw); free(chk); free(orig); free(zero);
        total++; if (detected && inject_ok && restore_ok && restored && got == 4096) pass++;
    }
    close(fd); free(buf);
    r.hits = pass; r.misses = total;
    return r;
}

int main(int argc, char ** argv) {
    const char * trace_path = argc > 1 ? argv[1] : "/tmp/pagerproto/pool_access_trace.bin";
    const char * dir = argc > 2 ? argv[2] : "/tmp/pagerproto";
    layout L;
    L.pool_stride_packed = align_up(L.payload_per_layer*L.n_layers, 512);
    L.block_naive = align_up(L.payload_per_layer, 4096);
    L.file_bytes_packed = (size_t) L.n_pools*L.pool_stride_packed;
    L.file_bytes_naive = (size_t) L.n_pools*L.n_layers*L.block_naive;

    FILE * f = fopen(trace_path, "rb");
    if (!f) { perror("trace"); return 1; }
    uint32_t nt = 0;
    if (fread(&nt, 4, 1, f) != 1) { fprintf(stderr, "trace header short\n"); return 1; }
    std::vector<std::pair<int, std::vector<int>>> trace(nt);
    int maxpool = 1;
    for (auto & t : trace) {
        int32_t pos; uint32_t n;
        if (fread(&pos, 4, 1, f) != 1 || fread(&n, 4, 1, f) != 1) { fprintf(stderr, "trace short\n"); return 1; }
        t.first = pos; t.second.resize(n);
        if (fread(t.second.data(), 4, n, f) != n) { fprintf(stderr, "trace short\n"); return 1; }
        for (auto & p : t.second) maxpool = std::max(maxpool, p + 1);
    }
    fclose(f);
    for (auto & t : trace) for (auto & p : t.second) p = (int) ((int64_t) p*L.n_pools/maxpool);

    std::string pf = std::string(dir) + "/pools_packed.bin", nf = std::string(dir) + "/pools_naive.bin";
    uint64_t written_packed = 0, written_naive = 0;
    if (access(pf.c_str(), F_OK) != 0) build_file(pf.c_str(), L, true, &written_packed);
    if (access(nf.c_str(), F_OK) != 0) build_file(nf.c_str(), L, false, &written_naive);

    int total_errors = 0;
    printf("{\"layout\":{\"payload_per_layer\":%zu,\"pool_stride_packed\":%zu,\"block_naive\":%zu,\"n_pools\":%u,\"trace_positions\":%zu,\"trace_maxpool\":%d,\"build_write_bytes_packed\":%lu,\"build_write_bytes_naive\":%lu,\"cache_semantics\":\"payload-cache verified-on-every-demand, no-publish-on-failed-read, byte-capacity LRU\"}}\n",
        L.payload_per_layer, L.pool_stride_packed, L.block_naive, L.n_pools, trace.size(), maxpool, written_packed, written_naive);
    // capacities: nominal 2.78MB and 11.14MB payload
    for (size_t cap : {(size_t) 2785280, (size_t) 11141120}) {
        for (int mode = 0; mode < 3; ++mode) {
            const char * path = mode == 2 ? nf.c_str() : pf.c_str();
            result r = run_trace(path, L, mode != 2, mode == 1, trace, cap);
            total_errors += (int) r.verify_errors + (int) r.hit_verify_errors;
            printf("{\"mode\":\"%s\",\"cache_cap_bytes\":%zu,\"cache_highwater_bytes\":%zu,\"read_bytes_delta\":%lu,\"write_bytes_delta\":%lu,\"seconds\":%.3f,\"peak_rss_bytes\":%lu,\"hits\":%lu,\"misses\":%lu,\"evictions\":%lu,\"failed_reads\":%lu,\"verify_errors\":%lu,\"hit_verify_errors\":%lu,\"demands\":%lu,\"served_bytes\":%lu,\"read_bytes_per_token\":%.0f}\n",
                r.mode.c_str(), cap, r.cache_highwater_bytes, r.read_bytes_delta, r.write_bytes_delta, r.seconds, r.peak_rss_bytes,
                r.hits, r.misses, r.evictions, r.failed_reads, r.verify_errors, r.hit_verify_errors, r.demands, r.served_bytes,
                (double) r.read_bytes_delta/trace.size());
        }
    }
    result neg = run_negative(pf.c_str(), L);
    printf("{\"mode\":\"negative-tests\",\"passed\":%lu,\"total\":%lu}\n", neg.hits, neg.misses);
    total_errors += (int) (neg.misses - neg.hits);
    return total_errors != 0 ? 1 : 0;
}
