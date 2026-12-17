#include "llama-mmap.h"
#include <vector>
#include <iostream>
#include <stdexcept>
#include <chrono>
#include <cstdlib>
#include <cstring>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    try {
        llama_file reference(argv[1], "rb", false);
        llama_file direct(argv[1], "rb", true);
        if (!direct.has_direct_io()) throw std::runtime_error("direct IO unavailable");
        if (reference.size() != direct.size()) throw std::runtime_error("size mismatch");
        const size_t n = 3*1024*1024+53;
        const size_t offsets[] = {17, 1030123, 1073741824+19, direct.size()-n};
        std::vector<unsigned char> expected(n), actual(n);
        auto start=std::chrono::steady_clock::now();
        for (auto off : offsets) {
            reference.seek(off, SEEK_SET);
            reference.read_raw(expected.data(), n);
            direct.seek(off, SEEK_SET);
            direct.read_raw(actual.data(), n);
            if (actual != expected) throw std::runtime_error("payload mismatch");
        }
        const auto a=direct.io_stats(), b=reference.io_stats();
        double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        if (a.logical_read_bytes != n*4 || b.logical_read_bytes != n*4 ||
            a.fallback_events || a.direct_read_bytes < n*4 || b.buffered_read_bytes != n*4)
            throw std::runtime_error("unexpected ledger");
        const double mbps=(a.system_read_request_bytes+b.system_read_request_bytes)/sec/1e6;
        if (mbps>82.0) throw std::runtime_error("paced throughput beyond regression budget");
        std::cout << "BYTE_PARITY_PASS 4 ranges each "<<n<<" bytes; aligned+unaligned+EOF; direct_syscalls="
                  <<a.read_syscalls<<" buffered_syscalls="<<b.read_syscalls<<" charged_bytes="
                  <<a.system_read_request_bytes+b.system_read_request_bytes<<" seconds="<<sec<<" rate_MBps="<<mbps<<"\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: "<<e.what()<<"\n";
        return 1;
    }
}
