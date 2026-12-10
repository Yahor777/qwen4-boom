// CPU-only q4_0-layout INT4 expert projection control benchmark.
// Synthetic data only; measurements are VM controls, not Ryzen/RX570 evidence.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

static inline int ceil32(int x) { return (x + 31) & ~31; }

struct Matrix {
    int rows, cols, padded_cols;
    std::vector<uint8_t> qs;      // rows * padded_cols/2 nibbles
    std::vector<uint16_t> scales; // rows * padded_cols/32 fp16 scale bits
};

static float fp16_to_fp32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        float val = std::ldexp(float(mant) / 1024.0f, -14);
        std::memcpy(&bits, &val, sizeof(bits));
        bits = (bits & 0x7fffffffu) | sign;
    } else if (exp == 31) bits = sign | 0x7f800000u | (mant << 13);
    else bits = sign | ((exp + 112) << 23) | (mant << 13);
    float out;
    static_assert(sizeof(out) == sizeof(bits));
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static Matrix make_matrix(int rows, int cols, uint64_t seed) {
    Matrix m{rows, cols, ceil32(cols), {}, {}};
    const int nb = m.padded_cols / 32;
    m.qs.resize(size_t(rows) * m.padded_cols / 2);
    m.scales.resize(size_t(rows) * nb);
    std::mt19937_64 rng(seed);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) m.scales[size_t(r)*nb+b] = uint16_t(0x3c00 + (rng() % 1024));
        for (int c = 0; c < m.padded_cols; ++c) {
            const int within = c & 31;
            const int byte_index = size_t(r)*m.padded_cols/2 + (c/32)*16 + (within & 15);
            const int q = c < cols ? int(rng() & 15) : 8;
            if (within < 16) m.qs[byte_index] = uint8_t((m.qs[byte_index] & 0xf0) | q);
            else m.qs[byte_index] = uint8_t((m.qs[byte_index] & 0x0f) | (q << 4));
        }
    }
    return m;
}

static inline float weight_at(const Matrix& m, int r, int c) {
    const int nb = m.padded_cols / 32;
    const int within = c & 31;
    uint8_t byte = m.qs[size_t(r)*m.padded_cols/2 + (c/32)*16 + (within & 15)];
    int q = within < 16 ? byte & 15 : byte >> 4;
    return fp16_to_fp32(m.scales[size_t(r)*nb + c/32]) * float(q - 8);
}

static void kernel_dequant_scalar(const Matrix& m, const float* x, float* out, int batch, int r0, int r1) {
    thread_local std::vector<float> row;
    row.resize(m.cols);
    for (int r = r0; r < r1; ++r) {
        for (int c = 0; c < m.cols; ++c) row[c] = weight_at(m, r, c);
        for (int c = 0; c < m.cols; ++c) {
            const float* xp = x + size_t(c)*batch;
            float* op = out + size_t(r)*batch;
            for (int b = 0; b < batch; ++b) op[b] += row[c] * xp[b];
        }
    }
}

static void kernel_fused_scalar(const Matrix& m, const float* x, float* out, int batch, int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
        for (int c = 0; c < m.cols; ++c) {
            const float w = weight_at(m, r, c);
            const float* xp = x + size_t(c)*batch;
            float* op = out + size_t(r)*batch;
            for (int b = 0; b < batch; ++b) op[b] += w * xp[b];
        }
    }
}

#if defined(__AVX2__)
static inline void dot8_avx(const int* qs, float scale, const float* x, int batch, float* outrow) {
    if (batch == 1) {
        alignas(32) int q8[8];
        for (int i = 0; i < 8; ++i) q8[i] = qs[i] - 8;
        __m256i qi = _mm256_load_si256((const __m256i*)q8);
        __m256 qf = _mm256_cvtepi32_ps(qi);
        __m256 xv = _mm256_loadu_ps(x);
        __m256 prod = _mm256_mul_ps(qf, xv);
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, prod);
        float s = 0;
        for (float v : tmp) s += v;
        outrow[0] += scale*s;
    } else if (batch == 4) {
        __m128 acc = _mm_loadu_ps(outrow);
        for (int i = 0; i < 8; ++i) {
            __m128 wv = _mm_set1_ps(scale*float(qs[i]-8));
            __m128 xv = _mm_loadu_ps(x + size_t(i)*batch);
            acc = _mm_add_ps(acc, _mm_mul_ps(wv, xv));
        }
        _mm_storeu_ps(outrow, acc);
    } else if (batch == 8) {
        __m256 acc = _mm256_loadu_ps(outrow);
        for (int i = 0; i < 8; ++i) {
            __m256 wv = _mm256_set1_ps(scale*float(qs[i]-8));
            __m256 xv = _mm256_loadu_ps(x + size_t(i)*batch);
            acc = _mm256_add_ps(acc, _mm256_mul_ps(wv, xv));
        }
        _mm256_storeu_ps(outrow, acc);
    } else {
        for (int i = 0; i < 8; ++i) {
            float w = scale*float(qs[i]-8);
            const float* xp = x + size_t(i)*batch;
            for (int b = 0; b < batch; ++b) outrow[b] += w*xp[b];
        }
    }
}
#endif

static void kernel_fused_avx2(const Matrix& m, const float* x, float* out, int batch, int r0, int r1) {
#if defined(__AVX2__)
    const int nb = m.padded_cols / 32;
    for (int r = r0; r < r1; ++r) {
        for (int c = 0; c < m.cols; c += 8) {
            alignas(32) int qs[8] = {};
            for (int i = 0; i < 8 && c+i < m.cols; ++i) {
                const int cc = c+i;
                const int within = cc & 31;
                uint8_t byte = m.qs[size_t(r)*m.padded_cols/2 + (cc/32)*16 + (within & 15)];
                qs[i] = within < 16 ? byte & 15 : byte >> 4;
            }
            float scale = fp16_to_fp32(m.scales[size_t(r)*nb + c/32]);
            dot8_avx(qs, scale, x + size_t(c)*batch, batch, out + size_t(r)*batch);
        }
    }
#else
    kernel_fused_scalar(m, x, out, batch, r0, r1);
#endif
}

using Fn = void(*)(const Matrix&, const float*, float*, int, int, int);

static void run_parallel(const Matrix& m, const float* x, float* out, int batch, int threads, Fn fn) {
    std::fill(out, out + size_t(m.rows)*batch, 0.0f);
#ifdef _OPENMP
    omp_set_num_threads(threads);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < m.rows; ++r) fn(m, x, out, batch, r, r+1);
#else
    (void)threads; fn(m, x, out, batch, 0, m.rows);
#endif
}

static long peak_rss() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    return GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)) ? long(pmc.PeakWorkingSetSize) : 0;
#else
    rusage ru{}; getrusage(RUSAGE_SELF, &ru); return ru.ru_maxrss*1024L;
#endif
}

int main(int argc, char** argv) {
    int width = argc > 1 ? std::atoi(argv[1]) : 512;
    int iterations = argc > 2 ? std::atoi(argv[2]) : 50;
    std::string outpath = argc > 3 ? argv[3] : "INT4_CPU_BENCHMARK.csv";
    std::ofstream csv(outpath);
    if (!csv) return 2;
    csv << "kernel_id,projection_type,width,rows,cols,padded_cols,physical_bytes,threads,batch_size,iterations,cold_ns,median_warm_ns,p95_warm_ns,peak_rss_bytes,logical_bytes_read,numerical_error\n";
    struct P { std::string name; int rows, cols; };
    std::vector<P> ps = {{"gate_up", width, 2048}, {"down", 2048, width}};
    for (const auto& p : ps) {
        Matrix m = make_matrix(p.rows, p.cols, 1234 + width);
        size_t phys = m.qs.size() + m.scales.size()*2;
        for (int batch : {1,2,4,8}) {
            std::mt19937 rng(77);
            std::uniform_real_distribution<float> xd(-1,1);
            std::vector<float> x(size_t(m.cols)*batch);
            for (auto& v:x) v = xd(rng);
            std::vector<double> ref(size_t(m.rows)*batch, 0.0);
            for (int r=0;r<m.rows;++r) for(int c=0;c<m.cols;++c) {
                double w=weight_at(m,r,c);
                for(int b=0;b<batch;++b) ref[size_t(r)*batch+b]+=w*x[size_t(c)*batch+b];
            }
            for (int threads : {1,2,4,6}) {
                for (int kind=0;kind<3;++kind) {
                    Fn fn = kind==0?kernel_dequant_scalar:(kind==1?kernel_fused_scalar:kernel_fused_avx2);
                    std::string name = kind==0?"q4_dequant_matvec_scalar":(kind==1?"q4_fused_scalar":"q4_fused_avx2");
                    std::vector<float> out(size_t(m.rows)*batch);
                    std::vector<uint64_t> ts;
                    for(int it=0;it<iterations;++it){
                        auto t0=std::chrono::steady_clock::now();
                        run_parallel(m,x.data(),out.data(),batch,threads,fn);
                        auto t1=std::chrono::steady_clock::now();
                        ts.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(t1-t0).count());
                    }
                    uint64_t cold_ns = ts.empty()?0:ts[0];
                    std::vector<uint64_t> warm(ts.begin()+std::min<size_t>(1,ts.size()),ts.end());
                    std::sort(warm.begin(),warm.end());
                    double num=0,den=0;
                    for(size_t i=0;i<ref.size();++i){double d=out[i]-ref[i];num+=d*d;den+=ref[i]*ref[i];}
                    double err=den?std::sqrt(num/den):0;
                    double logical=double(phys)+double(m.rows)*m.cols*batch*4+double(m.rows)*batch*4;
                    if(kind==0) logical += double(m.rows)*m.cols*4*2;
                    csv<<name<<','<<p.name<<','<<width<<','<<m.rows<<','<<m.cols<<','<<m.padded_cols<<','<<phys<<','<<threads<<','<<batch<<','<<iterations<<','<<cold_ns<<','<<warm[warm.size()/2]<<','<<warm[size_t(std::ceil(.95*warm.size()))-1]<<','<<peak_rss()<<','<<uint64_t(logical)<<','<<err<<"\n";
                }
            }
        }
    }
    csv.flush();
    return csv ? 0 : 3;
}
