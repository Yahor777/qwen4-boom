// Portable direct-I/O queue-depth probe for expert-sized random reads.
// Linux: O_DIRECT. Windows: FILE_FLAG_NO_BUFFERING. Uses one synchronous reader
// thread per queue slot and one file handle per thread.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

struct config {
    std::string path;
    std::string out;
    size_t payload = 1351680;
    size_t alignment = 4096;
    size_t iterations = 256;
    uint64_t seed = 12345;
    std::vector<int> qds = {1, 2, 4};
};

static void usage(const char * argv0) {
    std::cerr << "usage: " << argv0 << " --file PATH [--out PATH] [--bytes N] [--align N] [--iters N] [--seed N] [--qds 1,2,4]\n";
}

static bool parse_size(const char * s, size_t & out) {
    char * end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (end == nullptr || *end != 0) return false;
    out = (size_t) v;
    return true;
}

static bool parse_u64(const char * s, uint64_t & out) {
    char * end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (end == nullptr || *end != 0) return false;
    out = (uint64_t) v;
    return true;
}

static config parse_args(int argc, char ** argv) {
    config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char * name) -> const char * {
            if (++i >= argc) {
                std::cerr << "missing value for " << name << "\n";
                exit(2);
            }
            return argv[i];
        };
        if (a == "--file") cfg.path = need("--file");
        else if (a == "--out") cfg.out = need("--out");
        else if (a == "--bytes") { if (!parse_size(need("--bytes"), cfg.payload)) exit(2); }
        else if (a == "--align") { if (!parse_size(need("--align"), cfg.alignment)) exit(2); }
        else if (a == "--iters") { if (!parse_size(need("--iters"), cfg.iterations)) exit(2); }
        else if (a == "--seed") { if (!parse_u64(need("--seed"), cfg.seed)) exit(2); }
        else if (a == "--qds") {
            cfg.qds.clear();
            std::string v = need("--qds");
            size_t pos = 0;
            while (pos <= v.size()) {
                size_t comma = v.find(',', pos);
                std::string item = v.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                if (!item.empty()) cfg.qds.push_back(std::stoi(item));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        } else if (a == "--help") {
            usage(argv[0]);
            exit(0);
        } else {
            std::cerr << "unknown argument: " << a << "\n";
            usage(argv[0]);
            exit(2);
        }
    }
    if (cfg.path.empty() || cfg.payload == 0 || cfg.alignment == 0 || cfg.iterations == 0 || cfg.qds.empty()) {
        usage(argv[0]);
        exit(2);
    }
    if ((cfg.alignment & (cfg.alignment - 1)) != 0 || cfg.payload % cfg.alignment != 0) {
        std::cerr << "payload must be a nonzero multiple of power-of-two alignment\n";
        exit(2);
    }
    return cfg;
}

static uint64_t splitmix64(uint64_t & x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30))*0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27))*0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static uint64_t file_size_bytes(const std::string & path) {
#ifdef _WIN32
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return 0;
    LARGE_INTEGER size;
    bool ok = GetFileSizeEx(h, &size) != 0;
    CloseHandle(h);
    return ok ? (uint64_t) size.QuadPart : 0;
#else
    struct stat st;
    if (stat(path.c_str(), &st) != 0) return 0;
    return (uint64_t) st.st_size;
#endif
}

struct direct_file_handle {
#ifdef _WIN32
    HANDLE h = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif
    bool valid = false;
};

static direct_file_handle open_direct(const std::string & path) {
    direct_file_handle f;
#ifdef _WIN32
    f.h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                      FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, nullptr);
    f.valid = f.h != INVALID_HANDLE_VALUE;
#else
    f.fd = open(path.c_str(), O_RDONLY | O_DIRECT);
    f.valid = f.fd >= 0;
#endif
    return f;
}

static void close_direct(direct_file_handle & f) {
#ifdef _WIN32
    if (f.valid) CloseHandle(f.h);
#else
    if (f.valid) close(f.fd);
#endif
    f.valid = false;
}

static bool read_at(direct_file_handle & f, void * buf, size_t bytes, uint64_t offset) {
#ifdef _WIN32
    LARGE_INTEGER li;
    li.QuadPart = (LONGLONG) offset;
    if (!SetFilePointerEx(f.h, li, nullptr, FILE_BEGIN)) return false;
    DWORD done = 0;
    return ReadFile(f.h, buf, (DWORD) bytes, &done, nullptr) && done == bytes;
#else
    size_t done_total = 0;
    while (done_total < bytes) {
        ssize_t done = pread(f.fd, (char *) buf + done_total, bytes - done_total, (off_t) (offset + done_total));
        if (done <= 0) return false;
        done_total += (size_t) done;
    }
    return true;
#endif
}

static void * alloc_aligned(size_t alignment, size_t bytes) {
#ifdef _WIN32
    return _aligned_malloc(bytes, alignment);
#else
    void * p = nullptr;
    return posix_memalign(&p, alignment, bytes) == 0 ? p : nullptr;
#endif
}

static void free_aligned(void * p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

struct qd_result {
    int qd = 0;
    double wall_s = 0;
    double mb_per_s = 0;
    double mean_us = 0;
    double p50_us = 0;
    double p95_us = 0;
    size_t completed = 0;
    size_t errors = 0;
};

static qd_result run_qd(const config & cfg, const std::vector<uint64_t> & offsets, int qd) {
    std::atomic<size_t> next{0};
    std::vector<double> latency_us(offsets.size(), -1.0);
    std::atomic<size_t> errors{0};
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> threads;
    for (int t = 0; t < qd; ++t) {
        threads.emplace_back([&, t]() {
            (void) t;
            direct_file_handle f = open_direct(cfg.path);
            if (!f.valid) {
                errors += cfg.iterations;
                return;
            }
            void * buf = alloc_aligned(cfg.alignment, cfg.payload);
            if (buf == nullptr) {
                close_direct(f);
                errors += cfg.iterations;
                return;
            }
            for (;;) {
                size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= offsets.size()) break;
                auto r0 = std::chrono::steady_clock::now();
                bool ok = read_at(f, buf, cfg.payload, offsets[i]);
                auto r1 = std::chrono::steady_clock::now();
                if (!ok) {
                    errors++;
                } else {
                    latency_us[i] = std::chrono::duration<double, std::micro>(r1 - r0).count();
                }
            }
            free_aligned(buf);
            close_direct(f);
        });
    }
    for (auto & th : threads) th.join();
    auto t1 = std::chrono::steady_clock::now();

    std::vector<double> lat;
    for (double x : latency_us) if (x >= 0) lat.push_back(x);
    std::sort(lat.begin(), lat.end());
    qd_result r;
    r.qd = qd;
    r.wall_s = std::chrono::duration<double>(t1 - t0).count();
    r.completed = lat.size();
    r.errors = errors.load();
    r.mb_per_s = r.wall_s > 0 ? ((double) r.completed*cfg.payload/(1024.0*1024.0))/r.wall_s : 0;
    if (!lat.empty()) {
        r.mean_us = std::accumulate(lat.begin(), lat.end(), 0.0)/lat.size();
        r.p50_us = lat[(lat.size() - 1)/2];
        r.p95_us = lat[std::min(lat.size() - 1, (size_t) (lat.size()*0.95))];
    }
    return r;
}

static std::string json_escape(const std::string & s) {
    std::string out;
    for (char c : s) {
        if (c == '\\' || c == '"') { out += '\\'; out += c; }
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    return out;
}

int main(int argc, char ** argv) {
    config cfg = parse_args(argc, argv);
    uint64_t size = file_size_bytes(cfg.path);
    if (size < cfg.payload + cfg.alignment) {
        std::cerr << "file is too small or cannot be opened\n";
        return 1;
    }
    uint64_t blocks = (size - cfg.payload)/cfg.alignment + 1;

    std::vector<qd_result> results;
    for (int qd : cfg.qds) {
        if (qd <= 0 || qd > 64) {
            std::cerr << "unsupported qd " << qd << "\n";
            return 2;
        }
        // Use a distinct deterministic stream for every QD. This avoids re-reading
        // the same blocks in later QD runs and makes cache pollution visible as a caveat
        // instead of building it into the measurement.
        std::vector<uint64_t> offsets(cfg.iterations);
        uint64_t rng = cfg.seed + 0x517cc1b727220a95ull*(uint64_t) qd;
        for (size_t i = 0; i < cfg.iterations; ++i) {
            offsets[i] = (splitmix64(rng) % blocks)*cfg.alignment;
        }
        results.push_back(run_qd(cfg, offsets, qd));
    }

    std::string json;
    json += "{\n";
    json += "  \"schema\": \"qwen4boom.direct-io-qd-benchmark.v1\",\n";
    json += "  \"file\": \"" + json_escape(cfg.path) + "\",\n";
    json += "  \"file_bytes\": " + std::to_string(size) + ",\n";
    json += "  \"payload_bytes\": " + std::to_string(cfg.payload) + ",\n";
    json += "  \"alignment_bytes\": " + std::to_string(cfg.alignment) + ",\n";
    json += "  \"iterations_per_qd\": " + std::to_string(cfg.iterations) + ",\n";
    json += "  \"seed\": " + std::to_string(cfg.seed) + ",\n";
    json += "  \"method\": \"distinct deterministic random aligned offset stream for every QD; one direct file handle and one synchronous reader thread per queue slot\",\n";
#ifdef _WIN32
    json += "  \"platform\": \"windows-no-buffering-threaded-sync\",\n";
#else
    json += "  \"platform\": \"linux-o-direct-threaded-sync\",\n";
#endif
    json += "  \"results\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto & r = results[i];
        char buf[512];
        snprintf(buf, sizeof(buf),
            "    {\"qd\": %d, \"wall_s\": %.6f, \"mb_per_s\": %.3f, \"mean_us\": %.3f, \"p50_us\": %.3f, \"p95_us\": %.3f, \"completed\": %zu, \"errors\": %zu}%s\n",
            r.qd, r.wall_s, r.mb_per_s, r.mean_us, r.p50_us, r.p95_us, r.completed, r.errors, i + 1 == results.size() ? "" : ",");
        json += buf;
    }
    json += "  ]\n}\n";

    if (!cfg.out.empty()) {
        std::ofstream out(cfg.out, std::ios::binary);
        out << json;
    } else {
        std::cout << json;
    }
    for (const auto & r : results) {
        if (r.errors != 0) return 1;
    }
    return 0;
}
