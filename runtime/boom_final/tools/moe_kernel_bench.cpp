// Microbenchmark for exact packed quantized GEMV kernels used by Qwen4-Boom MoE experts.
// Diagnostic tool only: synthetic bytes measure kernel throughput, not model quality or end-to-end speed.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <chrono>
#include <thread>
#include <vector>
#include <initializer_list>

extern "C" {
void ggml_vec_dot_iq2_s_q8_K(int,float*,size_t,const void*,size_t,const void*,size_t,int);
void ggml_vec_dot_iq3_xxs_q8_K(int,float*,size_t,const void*,size_t,const void*,size_t,int);
void ggml_vec_dot_iq3_s_q8_K(int,float*,size_t,const void*,size_t,const void*,size_t,int);
void ggml_vec_dot_q2_K_q8_K(int,float*,size_t,const void*,size_t,const void*,size_t,int);
void ggml_vec_dot_q3_K_q8_K(int,float*,size_t,const void*,size_t,const void*,size_t,int);
void ggml_vec_dot_q4_K_q8_K(int,float*,size_t,const void*,size_t,const void*,size_t,int);
}

using vec_dot_fn = void(*)(int,float*,size_t,const void*,size_t,const void*,size_t,int);

static void fill(uint8_t * p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        p[i] = (uint8_t) (i*1315423911u + (i >> 3)*17 + 1);
    }
}

static void bench(const char * name, vec_dot_fn fn, int n, size_t xblock, int threads) {
    const int nb = n/256;
    const size_t xb = nb*xblock;
    const size_t yb = nb*292; // q8_K activation row: f32 scale + int8 values + int16 block sums
    const size_t rows = (size_t) (256*1024*1024)/xb;

    uint8_t * x = (uint8_t *) aligned_alloc(64, rows*xb);
    uint8_t * y = (uint8_t *) aligned_alloc(64, yb);
    fill(x, rows*xb);
    fill(y, yb);

    std::vector<float> partial(threads);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> ts;
    for (int t = 0; t < threads; t++) {
        ts.emplace_back([&,t] {
            const size_t r0 = rows*t/threads;
            const size_t r1 = rows*(t + 1)/threads;
            float out = 0;
            float acc = 0;
            for (size_t r = r0; r < r1; r++) {
                fn(n, &out, 0, x + r*xb, 0, y, 0, 1);
                acc += out;
            }
            partial[t] = acc;
        });
    }
    for (auto & t : ts) t.join();
    const auto t1 = std::chrono::steady_clock::now();

    float acc = 0;
    for (float v : partial) acc += v;
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    std::printf("%s n=%d threads=%d rows/s=%.4fM weightGB/s=%.4f acc=%f\n",
        name, n, threads, rows/sec/1e6, rows*xb/sec/1e9, acc);
    free(x);
    free(y);
}

int main(int argc, char ** argv) {
    const int threads = argc > 1 ? atoi(argv[1]) : 4;
    bench("iq2s",    ggml_vec_dot_iq2_s_q8_K,    2048, 82,  threads);
    bench("iq3xxs",  ggml_vec_dot_iq3_xxs_q8_K,   512, 98,  threads);
    bench("q2k",     ggml_vec_dot_q2_K_q8_K,     2048, 84,  threads);
    bench("q3k",     ggml_vec_dot_q3_K_q8_K,     2048, 110, threads);
    bench("q4k",     ggml_vec_dot_q4_K_q8_K,     2048, 144, threads);
    bench("iq3s",    ggml_vec_dot_iq3_s_q8_K,       512, 110, threads);
    bench("q2k512",  ggml_vec_dot_q2_K_q8_K,       512, 84,  threads);
    bench("q3k512",  ggml_vec_dot_q3_K_q8_K,       512, 110, threads);
    return 0;
}
