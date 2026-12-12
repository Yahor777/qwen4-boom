#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cuda.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 8) {
        fprintf(stderr, "usage: %s type k m batch n_used n_mats [iters] [warmup]\n", argv[0]);
        return 2;
    }
    ggml_type type = GGML_TYPE_COUNT;
    for (int i = 0; i < (int) GGML_TYPE_COUNT; i++) {
        if (strcmp(argv[1], ggml_type_name((ggml_type) i)) == 0) {
            type = (ggml_type) i;
            break;
        }
    }
    const int64_t k = atoll(argv[2]);
    const int64_t m = atoll(argv[3]);
    const int64_t batch = atoll(argv[4]);
    const int64_t n_used = atoll(argv[5]);
    const int64_t n_mats = atoll(argv[6]);
    const int iters = argc > 7 ? atoi(argv[7]) : 100;
    const int warmup = argc > 8 ? atoi(argv[8]) : 50;
    if (type == GGML_TYPE_COUNT || k <= 0 || m <= 0 || batch <= 0 || n_used <= 0 || n_used > n_mats || iters <= 0) return 2;

    ggml_time_init();
    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        fprintf(stderr, "no CUDA backend\n");
        return 3;
    }

    ggml_init_params ps = { (size_t) 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr cs(ggml_init(ps));
    ggml_tensor * as = ggml_new_tensor_3d(cs.get(), type, k, m, n_mats);
    ggml_set_name(as, "as");
    ggml_tensor * ids0 = ggml_new_tensor_2d(cs.get(), GGML_TYPE_I32, n_mats, batch);
    ggml_set_name(ids0, "ids_storage");
    ggml_tensor * x = ggml_new_tensor_3d(cs.get(), GGML_TYPE_F32, k, n_used, batch);
    ggml_set_name(x, "x");
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(cs.get(), backend));
    if (!buf) {
        fprintf(stderr, "alloc failed\n");
        return 4;
    }

    std::mt19937 rng(1234);
    const size_t as_bytes = ggml_nbytes(as);
    std::vector<uint8_t> data(as_bytes);
    for (auto & v : data) v = (uint8_t) rng();
    if (type == GGML_TYPE_Q3_K) {
        for (size_t off = 0; off + 110 <= data.size(); off += 110) {
            data[off + 108] = 0x00;
            data[off + 109] = 0x3c;
        }
    }
    ggml_backend_tensor_set(as, data.data(), 0, data.size());

    std::vector<float> xd(k*n_used*batch);
    for (auto & v : xd) v = 0.001f*(int) (rng()%2000) - 1.0f;
    ggml_backend_tensor_set(x, xd.data(), 0, xd.size()*sizeof(float));

    std::vector<int32_t> ids_data(n_mats*batch, -1);
    size_t unique_count = 0;
    for (int64_t token = 0; token < batch; ++token) {
        std::vector<char> seen(n_mats, 0);
        for (int64_t slot = 0; slot < n_used; ++slot) {
            // deterministic overlap similar to measured varied-token verification: synthetic diminishing-overlap starts for batch 1-8; measured-style unions 8/13/17/20 for batch 1-4
            static const int starts[8] = {0, 5, 9, 12, 15, 18, 21, 24};
            const int32_t expert = (int32_t) ((starts[std::min<int64_t>(token, 7)] + slot) % n_mats);
            ids_data[token*n_mats + slot] = expert;
            if (!seen[expert]) {
                seen[expert] = 1;
                unique_count++;
            }
        }
    }
    // unique_count above is per-token sum; recompute union across the whole batch
    {
        std::vector<char> seen(n_mats, 0);
        unique_count = 0;
        for (int32_t id : ids_data) {
            if (id >= 0 && !seen[id]) {
                seen[id] = 1;
                unique_count++;
            }
        }
    }
    ggml_backend_tensor_set(ids0, ids_data.data(), 0, ids_data.size()*sizeof(int32_t));

    const int nodes = 16;
    ggml_init_params pc = { (size_t) nodes*ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false), nullptr, true };
    ggml_context_ptr cc(ggml_init(pc));
    ggml_cgraph * gf = ggml_new_graph_custom(cc.get(), nodes, false);
    ggml_tensor * ids = ggml_view_2d(cc.get(), ids0, n_used, batch, ids0->nb[1], 0);
    ggml_tensor * out = ggml_mul_mat_id(cc.get(), as, x, ids);
    ggml_set_name(out, "out");
    ggml_build_forward_expand(gf, out);

    if (!ggml_backend_supports_op(backend, out)) {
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
    const double expert_bytes = (double) ggml_nbytes(as)/n_mats;
    const double routed_slot_bytes = expert_bytes*n_used;
    const double unique_bytes = expert_bytes*unique_count;
    const double flops = 2.0*k*m*n_used*batch*iters;
    std::vector<float> out_host(ggml_nelements(out));
    ggml_backend_tensor_get(out, out_host.data(), 0, out_host.size()*sizeof(float));
    uint64_t fnv = 1469598103934665603ULL;
    for (float v : out_host) {
        uint32_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        fnv ^= bits;
        fnv *= 1099511628211ULL;
    }
    const bool finite = !out_host.empty() && std::isfinite(out_host[0]);
    std::printf("{\"type\":\"%s\",\"k\":%lld,\"m\":%lld,\"batch\":%lld,\"n_used\":%lld,\"n_mats\":%lld,\"unique_experts\":%zu,\"expert_bytes\":%.0f,\"routed_slot_bytes_per_scan\":%.0f,\"unique_bytes_per_scan\":%.0f,\"iters\":%d,\"ok\":%d,\"seconds\":%.9f,\"us_per_scan\":%.3f,\"slot_packed_gbps\":%.3f,\"unique_packed_gbps\":%.3f,\"flops_gflops\":%.3f,\"out_fnv\":\"%016llx\",\"out0\":%.9g,\"out0_finite\":%d}\n",
        ggml_type_name(type),(long long)k,(long long)m,(long long)batch,(long long)n_used,(long long)n_mats,unique_count,expert_bytes,routed_slot_bytes,unique_bytes,iters,ok,sec,
        sec*1e6/iters,routed_slot_bytes*iters/sec/1e9,unique_bytes*iters/sec/1e9,flops/sec/1e9,(unsigned long long)fnv,finite?out_host[0]:0.0f,(int)finite);
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}
