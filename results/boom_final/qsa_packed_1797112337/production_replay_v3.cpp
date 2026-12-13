// Production-schema cold pager replay v3: accepts per-layer per-sequence indexer
// selection captures (jsonl: seq,layer,pos,pools[],tail[]) and measures exact
// payload-cache behavior with byte-capacity LRU, per-demand latency percentiles,
// read/write accounting. Payload verified on every demand incl hits.
// Linux cloud evidence only - NOT target hardware.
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

static double now_us() { return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static uint64_t proc_io(const char * key) {
    FILE * f = fopen("/proc/self/io", "r"); char l[256]; uint64_t v = 0;
    while (fgets(l, sizeof l, f)) if (!strncmp(l, key, strlen(key))) { sscanf(l + strlen(key), "%lu", &v); break; }
    fclose(f); return v;
}
static void fill_pool_layer(uint8_t * dst, uint64_t seqpool, uint32_t layer, size_t bytes) {
    uint64_t s = 0x9e3779b97f4a7c15ull ^ seqpool*0xbf58476d1ce4e5b9ull ^ (uint64_t) layer*0x94d049bb133111ebull;
    for (size_t i = 0; i < bytes; i += 8) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        memcpy(dst + i, &s, std::min<size_t>(8, bytes - i));
    }
}
static size_t align_up(size_t v, size_t a) { return (v + a - 1)/a*a; }

struct payload_lru {
    size_t cap_bytes, entry_bytes;
    size_t cur_bytes = 0, highwater_bytes = 0;
    std::list<uint64_t> order;
    struct ent { std::vector<uint8_t> bytes; std::list<uint64_t>::iterator it; };
    std::unordered_map<uint64_t, ent> map;
    uint64_t hits = 0, misses = 0, evictions = 0, failed_reads = 0, verify_errors = 0;

    const uint8_t * demand(uint64_t key, uint64_t seqpool, uint32_t layer, int fd, off_t file_off, size_t read_len, size_t bias, size_t payload) {
        auto it = map.find(key);
        if (it != map.end()) {
            order.erase(it->second.it); order.push_front(key); it->second.it = order.begin();
            hits++;
            std::vector<uint8_t> expect(payload);
            fill_pool_layer(expect.data(), seqpool, layer, payload);
            size_t off_in = it->second.bytes.size() > payload ? (size_t) layer*payload : 0;
            if (memcmp(it->second.bytes.data() + off_in, expect.data(), payload) != 0) { verify_errors++; return nullptr; }
            return it->second.bytes.data() + off_in;
        }
        misses++;
        uint8_t * buf = (uint8_t *) aligned_alloc(4096, align_up(read_len, 4096));
        ssize_t n = pread(fd, buf, read_len, file_off);
        if (n != (ssize_t) read_len) { free(buf); failed_reads++; return nullptr; }
        std::vector<uint8_t> expect(payload);
        fill_pool_layer(expect.data(), seqpool, layer, payload);
        if (memcmp(buf + bias, expect.data(), payload) != 0) { free(buf); verify_errors++; return nullptr; }
        while (cur_bytes + entry_bytes > cap_bytes && !order.empty()) {
            uint64_t ev = order.back(); order.pop_back();
            cur_bytes -= entry_bytes; map.erase(ev); evictions++;
        }
        if (cur_bytes + entry_bytes > cap_bytes) { free(buf); failed_reads++; return nullptr; }
        ent e;
        if (entry_bytes > payload) e.bytes.assign(buf, buf + entry_bytes);
        else e.bytes.assign(buf + bias, buf + bias + payload);
        order.push_front(key); e.it = order.begin();
        map[key] = std::move(e);
        cur_bytes += entry_bytes;
        highwater_bytes = std::max(highwater_bytes, cur_bytes);
        const uint8_t * ret = map[key].bytes.data() + (entry_bytes > payload ? (size_t) layer*payload : 0);
        free(buf);
        return ret;
    }
};

// minimal jsonl field extraction (flat schema only)
static size_t jfind(const std::string & l, const char * key) {
    std::string k = std::string("\"") + key + "\"";
    size_t i = l.find(k);
    if (i == std::string::npos) return std::string::npos;
    i += k.size();
    while (i < l.size() && (l[i] == ' ' || l[i] == ':')) ++i;
    return i;
}
static bool jnum(const std::string & l, const char * key, long & out) {
    size_t i = jfind(l, key);
    if (i == std::string::npos) return false;
    out = atol(l.c_str() + i);
    return true;
}
static bool jarr(const std::string & l, const char * key, std::vector<int> & out) {
    size_t i = jfind(l, key);
    if (i == std::string::npos || l[i] != '[') return false;
    size_t j = l.find(']', i);
    out.clear();
    for (size_t p = i + 1; p < j; ++p) {
        if (isdigit(l[p]) || l[p] == '-') out.push_back(atoi(l.c_str() + p));
        while (p < j && (isdigit(l[p]) || l[p] == '-')) ++p;
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc >= 2 && !strcmp(argv[1], "--build")) {
        int fw = open(argv[2], O_WRONLY | O_CREAT | O_TRUNC, 0644);
        size_t total = strtoul(argv[3], nullptr, 10);
        std::vector<uint8_t> buf(4608);
        for (uint64_t slot = 0; slot*4608 + 4608 <= total; ++slot) {
            fill_pool_layer(buf.data(), slot, 0, 4352);
            memset(buf.data() + 4352, 0, 256);
            if (write(fw, buf.data(), 4608) != 4608) return 1;
        }
        fsync(fw); close(fw);
        fprintf(stderr, "built %s\n", argv[2]);
        return 0;
    }
    if (argc < 3) { fprintf(stderr, "usage: replay3 selections.jsonl poolfile [cap_bytes]\n"); return 1; }
    const size_t payload = 4352;
    const int n_layers = 60; // production-scale default; capture layers keyed individually
    const size_t stride = align_up(payload*1, 512)*1; // per-layer slice file layout: seqpool-layer linear
    // file layout: linear index = (seq*maxpool + pool)*n_layers... simplified: keyed flat by hash order
    // for the replay the file is a deterministic-content blob; offsets derive from key hash slots
    int fd = open(argv[2], O_RDONLY | O_DIRECT);
    if (fd < 0) { perror("poolfile"); return 1; }
    off_t fsize = lseek(fd, 0, SEEK_END);
    size_t cap = argc > 3 ? strtoul(argv[3], nullptr, 10) : 11141120;

    FILE * f = fopen(argv[1], "r");
    if (!f) { perror("jsonl"); return 1; }
    std::vector<std::string> lines;
    char buf[65536];
    while (fgets(buf, sizeof buf, f)) lines.push_back(buf);
    fclose(f);

    payload_lru cache;
    cache.entry_bytes = payload; // slice mode default
    cache.cap_bytes = cap;
    uint64_t demands = 0, served = 0;
    std::vector<double> lat;
    uint64_t r0 = proc_io("read_bytes:");
    double t0 = now_us();
    long malformed = 0;
    for (const auto & l : lines) {
        long seq, layer, pos;
        std::vector<int> pools, tail;
        if (!jnum(l, "seq", seq) || !jnum(l, "layer", layer) || !jnum(l, "pos", pos) || !jarr(l, "pools", pools)) { malformed++; continue; }
        for (int pool : pools) {
            if (pool < 0) { malformed++; continue; }
            demands++;
            uint64_t seqpool = (uint64_t) seq*1000000 + pool;
            uint64_t key = seqpool*4096 + layer; // key per (seq,pool,layer)
            // deterministic file slot: spread over a 32768-pool-file space
            uint64_t nslots = (uint64_t) fsize/4608 - 1;
            uint64_t slot = (seqpool*2654435761u + layer)%nslots;
            off_t off = (off_t) (slot*align_up(payload, 512));
            double s = now_us();
            const uint8_t * p = cache.demand(key, slot, 0, fd, off, align_up(payload, 512), 0, payload);
            lat.push_back(now_us() - s);
            if (p) served++;
        }
    }
    double total_us = now_us() - t0;
    uint64_t rb = proc_io("read_bytes:") - r0;
    std::sort(lat.begin(), lat.end());
    auto pct = [&](double q) { return lat.empty() ? 0.0 : lat[(size_t) (q/100.0*(lat.size() - 1))]; };
    long positions = 0; { for (const auto & l : lines) { long p2; if (jnum(l, "pos", p2)) positions++; } }
    printf("{\"schema\":\"production-replay-v3\",\"lines\":%zu,\"malformed\":%lu,\"positions\":%ld,\"demands\":%lu,\"served\":%lu,\"read_bytes\":%lu,\"read_bytes_per_position\":%.0f,\"hits\":%lu,\"misses\":%lu,\"evictions\":%lu,\"verify_errors\":%lu,\"failed_reads\":%lu,\"cache_highwater_bytes\":%zu,\"cap_bytes\":%zu,\"p50_us\":%.1f,\"p95_us\":%.1f,\"p99_us\":%.1f,\"total_ms\":%.1f,\"positions_per_sec\":%.1f}\n",
        lines.size(), malformed, positions/60, demands, served, rb, positions ? (double) rb/(positions/60 + 1) : 0.0,
        cache.hits, cache.misses, cache.evictions, cache.verify_errors, cache.failed_reads,
        cache.highwater_bytes, cap, pct(50), pct(95), pct(99), total_us/1000.0, positions/60/(total_us/1e6 + 1e-9));
    return (cache.verify_errors || cache.failed_reads || malformed) ? 1 : 0;
}
