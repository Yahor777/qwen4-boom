#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cuda.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s type input output batch [reps] [iters] [warmup]\n", argv[0]);
        return 2;
    }
    ggml_type type = GGML_TYPE_COUNT;
    for (int i = 0; i < (int) GGML_TYPE_COUNT; i++) {
        if (strcmp(argv[1], ggml_type_name((ggml_type) i)) == 0) {
            type = (ggml_type) i;
            break;
        }
    }
    const int64_t nin = atoll(argv[2]);
    const int64_t nout = atoll(argv[3]);
    const int64_t batch = atoll(argv[4]);
    const int reps = argc > 5 ? atoi(argv[5]) : 8;
    const int iters = argc > 6 ? atoi(argv[6]) : 100;
    const int warmup = argc > 7 ? atoi(argv[7]) : 5;
    if (type == GGML_TYPE_COUNT || nin <= 0 || nout <= 0 || batch <= 0 || reps <= 0 || iters <= 0 || warmup < 0) return 2;

    ggml_time_init();
    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        fprintf(stderr, "no CUDA backend\n");
        return 3;
    }

    ggml_init_params ps = { (size_t) (reps+1)*ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr cs(ggml_init(ps));
    std::vector<ggml_tensor *> ws;
    for (int i = 0; i < reps; i++) {
        ggml_tensor * w = ggml_new_tensor_2d(cs.get(), type, nin, nout);
        ggml_set_name(w, "w");
        ws.push_back(w);
    }
    ggml_tensor * x = ggml_new_tensor_2d(cs.get(), GGML_TYPE_F32, nin, batch);
    ggml_set_name(x, "x");
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(cs.get(), backend));
    if (!buf) {
        fprintf(stderr, "alloc failed\n");
        return 4;
    }

    std::mt19937 rng(1234);
    for (ggml_tensor * w : ws) {
        std::vector<uint8_t> data(ggml_nbytes(w));
        for (auto & v : data) v = (uint8_t) rng();
        if (type == GGML_TYPE_Q3_K) {
            for (size_t off = 0; off + 110 <= data.size(); off += 110) {
                data[off + 108] = 0x00;
                data[off + 109] = 0x3c; // fp16 super-block scale 1.0
            }
        }
        ggml_backend_tensor_set(w, data.data(), 0, data.size());
    }
    std::vector<float> xd(nin*batch);
    for (auto & v : xd) v = 0.001f*(int) (rng()%2000) - 1.0f;
    ggml_backend_tensor_set(x, xd.data(), 0, xd.size()*sizeof(float));

    const int nodes = reps*2 + 16;
    ggml_init_params pc = { (size_t) nodes*ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false), nullptr, true };
    ggml_context_ptr cc(ggml_init(pc));
    ggml_cgraph * gf = ggml_new_graph_custom(cc.get(), nodes, false);
    ggml_tensor * acc = nullptr;
    for (int i = 0; i < reps; i++) {
        ggml_tensor * y = ggml_mul_mat(cc.get(), ws[i], x);
        acc = acc == nullptr ? y : ggml_add(cc.get(), acc, y);
    }
    ggml_set_name(acc, "out");
    ggml_build_forward_expand(gf, acc);

    if (!ggml_backend_supports_op(backend, acc)) {
        fprintf(stderr, "op not supported\n");
        return 5;
    }
    ggml_gallocr_ptr ga(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
    if (!ggml_gallocr_alloc_graph(ga.get(), gf)) {
        fprintf(stderr, "graph alloc failed\n");
        return 6;
    }

    for (int i = 0; i < warmup; i++) ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);
    auto t0 = std::chrono::steady_clock::now();
    int ok = 1;
    for (int i = 0; i < iters; i++) {
        ok &= ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    }
    ggml_backend_synchronize(backend);
    auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1-t0).count();
    const double weight_bytes = (double) ggml_nbytes(ws[0]);
    const double total_weight_bytes = weight_bytes*reps*iters;
    const double flops = 2.0*nin*nout*batch*reps*iters;
    std::vector<float> out_host(ggml_nelements(acc));
    ggml_backend_tensor_get(acc, out_host.data(), 0, out_host.size()*sizeof(float));
    uint64_t fnv = 1469598103934665603ULL;
    for (float v : out_host) {
        uint32_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        fnv ^= bits;
        fnv *= 1099511628211ULL;
    }
    std::printf("{\"type\":\"%s\",\"input\":%lld,\"output\":%lld,\"batch\":%lld,\"weight_bytes_per_mat\":%.0f,\"reps\":%d,\"iters\":%d,\"warmup\":%d,\"ok\":%d,\"seconds\":%.9f,\"us_per_mat\":%.3f,\"packed_weight_gbps\":%.3f,\"flops_gflops\":%.3f,\"out_fnv\":\"%016llx\",\"out0\":%.9g,\"out0_finite\":%d}\n",
        ggml_type_name(type),(long long)nin,(long long)nout,(long long)batch,weight_bytes,reps,iters,warmup,ok,sec,
        sec*1e6/(reps*iters),total_weight_bytes/sec/1e9,flops/sec/1e9,(unsigned long long) fnv,out_host.empty() || !std::isfinite(out_host[0]) ? 0.0f : out_host[0],out_host.empty()?0:std::isfinite(out_host[0]));
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}
