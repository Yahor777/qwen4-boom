// CPU-only exact/proxy QMoE ternary kernel benchmark.
// The matrix values are synthetic controls matching the PR17 measured zero fraction;
// they are not extracted Qwen expert weights.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <numeric>
#include <queue>
#include <random>
#include <string>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

static constexpr double ZEROS = 0.885;
static constexpr int COUNT = 1 << 16;

struct DEntry {
  // Low 56 bits store up to 14 four-bit trit pairs; bits 56..59 store the pair count.
  uint64_t packed = 0;
};

struct NodeCmp {
  bool operator()(const std::pair<double,std::vector<int>>& a,
                  const std::pair<double,std::vector<int>>& b) const {
    // Python heapq ordering: negative probability first, then lexicographic sequence.
    if (a.first != b.first) return a.first > b.first; // more negative first in this max-comparator
    return a.second > b.second;
  }
};

static std::vector<std::vector<int>> generate_sequences() {
  std::vector<double> probs = {ZEROS, (1.0-ZEROS)/2.0, (1.0-ZEROS)/2.0};
  std::vector<double> pair_probs;
  for (double p0 : probs) for (double p1 : probs) pair_probs.push_back(p0*p1);
  std::priority_queue<std::pair<double,std::vector<int>>, std::vector<std::pair<double,std::vector<int>>>, NodeCmp> pq;
  pq.push({-1.0, {}});
  std::vector<std::pair<double,std::vector<int>>> res;
  while ((int)res.size() < COUNT) {
    auto top = pq.top(); pq.pop();
    if (top.first != -1.0) res.push_back(top);
    if ((int)top.second.size() == 14) continue;
    for (int i = 0; i < 9; ++i) {
      auto child = top.second;
      child.push_back(i);
      pq.push({top.first * pair_probs[i], child});
    }
  }
  std::vector<std::vector<int>> out;
  out.reserve(res.size());
  for (auto &r : res) out.push_back(r.second);
  return out;
}

static std::vector<DEntry> build_dictionary() {
  auto seqs = generate_sequences();
  std::vector<DEntry> dict(COUNT);
  for (int i = 0; i < COUNT; ++i) {
    uint64_t packed = 0;
    int shift = 0;
    for (int pair : seqs[i]) {
      packed |= uint64_t(pair & 0xf) << shift;
      shift += 4;
    }
    packed |= uint64_t(seqs[i].size()) << 56;
    dict[i].packed = packed;
  }
  return dict;
}

static inline int dentry_len(const DEntry& e) {
  return int(e.packed >> 56);
}

struct TrieNode {
  int child[9];
  int terminal;
  TrieNode() : terminal(-1) { std::fill(child, child+9, -1); }
};

static std::vector<TrieNode> build_trie(const std::vector<DEntry>& dict) {
  // Re-generate sequences from packed dictionary.
  std::vector<TrieNode> trie(1);
  for (int idx = 0; idx < COUNT; ++idx) {
    int node = 0;
    for (int k = 0, len = dentry_len(dict[idx]); k < len; ++k) {
      int pair = (dict[idx].packed >> (4*k)) & 0xf;
      if (trie[node].child[pair] < 0) {
        trie[node].child[pair] = (int)trie.size();
        trie.emplace_back();
      }
      node = trie[node].child[pair];
    }
    trie[node].terminal = idx;
  }
  return trie;
}

struct MatrixData {
  int rows, cols;
  double zero_fraction;
  std::vector<uint8_t> fixed2;      // 2 bits per scalar, 4 per byte
  std::vector<uint16_t> qmoe_codes; // concatenated row payloads
  std::vector<uint32_t> row_offsets;
  std::vector<float> amin, bmax;
  size_t fixed2_bytes = 0;
  size_t qmoe_payload_bytes = 0;
};

static inline uint8_t fixed2_get(const std::vector<uint8_t>& packed, int row, int col, int cols) {
  size_t idx = size_t(row) * cols + col;
  return (packed[idx >> 2] >> ((idx & 3) * 2)) & 3;
}

static MatrixData make_matrix(int rows, int cols, double zero_fraction, uint64_t seed,
                              const std::vector<DEntry>& dict, const std::vector<TrieNode>& trie) {
  MatrixData m;
  m.rows = rows; m.cols = cols; m.zero_fraction = zero_fraction;
  if (cols % 2 || cols % 4) throw std::runtime_error("cols must be divisible by 4");
  m.fixed2.resize(size_t(rows) * cols / 4);
  m.amin.resize(rows); m.bmax.resize(rows);
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::uniform_real_distribution<float> scale_dist(0.05f, 0.15f);
  m.row_offsets.push_back(0);
  for (int r = 0; r < rows; ++r) {
    float scale = scale_dist(rng);
    // asymmetric nonzero levels; negative/positive assignment is randomized per row.
    m.amin[r] = -scale * (0.85f + 0.3f * float(u01(rng)));
    m.bmax[r] =  scale * (0.85f + 0.3f * float(u01(rng)));
    std::vector<int> pairs;
    for (int c = 0; c < cols; c += 2) {
      int s0 = 0, s1 = 0;
      double p = u01(rng);
      if (p >= zero_fraction) s0 = (u01(rng) < 0.5) ? 1 : 2;
      p = u01(rng);
      if (p >= zero_fraction) s1 = (u01(rng) < 0.5) ? 1 : 2;
      pairs.push_back(s0 + 3*s1);
      for (int k = 0; k < 2; ++k) {
        int ccol = c + k;
        int sym = k == 0 ? s0 : s1;
        size_t idx = size_t(r)*cols + ccol;
        m.fixed2[idx >> 2] |= uint8_t(sym << ((idx & 3)*2));
      }
    }
    // greedy longest-prefix encoding over pair symbols
    std::vector<uint16_t> row_codes;
    int pos = 0;
    while (pos < (int)pairs.size()) {
      int node = 0, best = trie[0].terminal;
      int len = 0;
      while (pos + len < (int)pairs.size() && len < 14) {
        int pair = pairs[pos+len];
        int next = trie[node].child[pair];
        if (next < 0) break;
        node = next;
        ++len;
        if (trie[node].terminal >= 0) best = trie[node].terminal;
      }
      if (best < 0) throw std::runtime_error("no dictionary prefix");
      row_codes.push_back((uint16_t)best);
      // length of selected dictionary entry
      pos += dentry_len(dict[best]);
    }
    m.qmoe_codes.insert(m.qmoe_codes.end(), row_codes.begin(), row_codes.end());
    m.row_offsets.push_back((uint32_t)m.qmoe_codes.size());
  }
  m.fixed2_bytes = m.fixed2.size();
  m.qmoe_payload_bytes = m.qmoe_codes.size() * sizeof(uint16_t);
  return m;
}

static inline float weight_value(uint8_t sym, float a, float b) {
  return sym == 1 ? a : (sym == 2 ? b : 0.0f);
}

using KernelFn = void(*)(const MatrixData&, const float*, float*, int, int, int);

static void kernel_dense_dequant_matvec(const MatrixData& m, const float* x, float* out, int batch, int r0, int r1) {
  std::vector<float> rowbuf(m.cols);
  for (int r = r0; r < r1; ++r) {
    float a = m.amin[r], b = m.bmax[r];
    for (int c = 0; c < m.cols; ++c) rowbuf[c] = weight_value(fixed2_get(m.fixed2, r, c, m.cols), a, b);
    for (int c = 0; c < m.cols; ++c) {
      float w = rowbuf[c];
      const float* xp = x + size_t(c)*batch;
      float* op = out + size_t(r)*batch;
      for (int bb = 0; bb < batch; ++bb) op[bb] += w * xp[bb];
    }
  }
}


static void kernel_qmoe_dense_dequant_matvec(const MatrixData& m, const float* x, float* out, int batch, int r0, int r1,
                                             const std::vector<DEntry>& dict) {
  thread_local std::vector<float> rowbuf;
  rowbuf.resize(m.cols);
  for (int r = r0; r < r1; ++r) {
    float a = m.amin[r], b = m.bmax[r];
    std::fill(rowbuf.begin(), rowbuf.end(), 0.0f);
    int c = 0;
    for (uint32_t ci = m.row_offsets[r]; ci < m.row_offsets[r+1]; ++ci) {
      const DEntry& e = dict[m.qmoe_codes[ci]];
      for (int k = 0; k < dentry_len(e) && c < m.cols; ++k) {
        int pair = (e.packed >> (4*k)) & 0xf;
        int s0 = pair % 3, s1 = pair / 3;
        if (c < m.cols) rowbuf[c++] = weight_value((uint8_t)s0, a, b);
        if (c < m.cols) rowbuf[c++] = weight_value((uint8_t)s1, a, b);
      }
    }
    for (int j = 0; j < m.cols; ++j) {
      float w = rowbuf[j];
      const float* xp = x + size_t(j)*batch;
      float* op = out + size_t(r)*batch;
      for (int bb = 0; bb < batch; ++bb) op[bb] += w * xp[bb];
    }
  }
}

static void kernel_qmoe_fused_scalar(const MatrixData& m, const float* x, float* out, int batch, int r0, int r1,
                                     const std::vector<DEntry>* dict) {
  thread_local std::vector<float> suma, sumb;
  suma.resize(batch); sumb.resize(batch);
  for (int r = r0; r < r1; ++r) {
    std::fill(suma.begin(), suma.end(), 0.0f);
    std::fill(sumb.begin(), sumb.end(), 0.0f);
    int c = 0;
    for (uint32_t ci = m.row_offsets[r]; ci < m.row_offsets[r+1]; ++ci) {
      const DEntry& e = (*dict)[m.qmoe_codes[ci]];
      for (int k = 0; k < dentry_len(e) && c < m.cols; ++k) {
        int pair = (e.packed >> (4*k)) & 0xf;
        int syms[2] = {pair % 3, pair / 3};
        for (int z = 0; z < 2 && c < m.cols; ++z, ++c) {
          int sym = syms[z];
          if (!sym) continue;
          const float* xp = x + size_t(c)*batch;
          if (sym == 1) for (int bb = 0; bb < batch; ++bb) suma[bb] += xp[bb];
          else for (int bb = 0; bb < batch; ++bb) sumb[bb] += xp[bb];
        }
      }
    }
    for (int bb = 0; bb < batch; ++bb) out[size_t(r)*batch+bb] += m.amin[r]*suma[bb] + m.bmax[r]*sumb[bb];
  }
}



#if defined(__AVX2__)
static inline __m256i batch_mask(int batch) {
  alignas(32) int lanes[8];
  for (int i = 0; i < 8; ++i) lanes[i] = i < batch ? -1 : 0;
  return _mm256_load_si256((const __m256i*)lanes);
}


static inline void accumulate_single_avx2(const uint8_t* syms, int cols, const float* x,
                                          float a, float b, float* outrow) {
  __m256 va = _mm256_setzero_ps(), vb = _mm256_setzero_ps();
  int c = 0;
  for (; c + 8 <= cols; c += 8) {
    __m128i s8 = _mm_loadl_epi64((const __m128i*)(syms+c));
    __m256i sv = _mm256_cvtepu8_epi32(s8);
    __m256 xv = _mm256_loadu_ps(x+c);
    __m256 ma = _mm256_castsi256_ps(_mm256_cmpeq_epi32(sv, _mm256_set1_epi32(1)));
    __m256 mb = _mm256_castsi256_ps(_mm256_cmpeq_epi32(sv, _mm256_set1_epi32(2)));
    va = _mm256_add_ps(va, _mm256_and_ps(xv, ma));
    vb = _mm256_add_ps(vb, _mm256_and_ps(xv, mb));
  }
  alignas(32) float tmp[8];
  float sa=0, sb=0;
  _mm256_store_ps(tmp, va); for(float v:tmp) sa += v;
  _mm256_store_ps(tmp, vb); for(float v:tmp) sb += v;
  for (; c < cols; ++c) {
    if (syms[c] == 1) sa += x[c]; else if (syms[c] == 2) sb += x[c];
  }
  outrow[0] += a*sa + b*sb;
}

static inline void accumulate_batch_avx2(const uint8_t* syms, int cols, const float* x, int batch,
                                         float a, float b, float* outrow) {
  __m256i mask = batch_mask(batch);
  __m256 va = _mm256_setzero_ps(), vb = _mm256_setzero_ps();
  for (int c = 0; c < cols; ++c) {
    uint8_t sym = syms[c];
    if (!sym) continue;
    __m256 xv = _mm256_maskload_ps(x + size_t(c)*batch, mask);
    if (sym == 1) va = _mm256_add_ps(va, xv);
    else vb = _mm256_add_ps(vb, xv);
  }
  alignas(32) float ta[8], tb[8];
  _mm256_store_ps(ta, va);
  _mm256_store_ps(tb, vb);
  for (int bb = 0; bb < batch; ++bb) outrow[bb] += a*ta[bb] + b*tb[bb];
}
#endif

static void kernel_qmoe_rowdecode_avx2(const MatrixData& m, const float* x, float* out, int batch, int r0, int r1,
                                       const std::vector<DEntry>& dict) {
#if defined(__AVX2__)
  thread_local std::vector<uint8_t> syms;
  syms.resize(m.cols);
  for (int r = r0; r < r1; ++r) {
    std::fill(syms.begin(), syms.end(), 0);
    int c = 0;
    for (uint32_t ci = m.row_offsets[r]; ci < m.row_offsets[r+1]; ++ci) {
      const DEntry& e = dict[m.qmoe_codes[ci]];
      for (int k = 0; k < dentry_len(e) && c < m.cols; ++k) {
        int pair = (e.packed >> (4*k)) & 0xf;
        if (c < m.cols) syms[c++] = (uint8_t)(pair % 3);
        if (c < m.cols) syms[c++] = (uint8_t)(pair / 3);
      }
    }
    if (batch == 1) accumulate_single_avx2(syms.data(), m.cols, x, m.amin[r], m.bmax[r], out + size_t(r)*batch);
    else accumulate_batch_avx2(syms.data(), m.cols, x, batch, m.amin[r], m.bmax[r], out + size_t(r)*batch);
  }
#else
  kernel_qmoe_fused_scalar(m, x, out, batch, r0, r1, &dict);
#endif
}

static void kernel_ternary_direct_scalar(const MatrixData& m, const float* x, float* out, int batch, int r0, int r1) {
  thread_local std::vector<float> suma, sumb;
  suma.resize(batch); sumb.resize(batch);
  for (int r = r0; r < r1; ++r) {
    std::fill(suma.begin(), suma.end(), 0.0f);
    std::fill(sumb.begin(), sumb.end(), 0.0f);
    for (int c = 0; c < m.cols; ++c) {
      int sym = fixed2_get(m.fixed2, r, c, m.cols);
      if (!sym) continue;
      const float* xp = x + size_t(c)*batch;
      if (sym == 1) for (int bb = 0; bb < batch; ++bb) suma[bb] += xp[bb];
      else for (int bb = 0; bb < batch; ++bb) sumb[bb] += xp[bb];
    }
    for (int bb = 0; bb < batch; ++bb) out[size_t(r)*batch+bb] += m.amin[r]*suma[bb] + m.bmax[r]*sumb[bb];
  }
}

#if defined(__AVX2__)
static inline void ternary8(uint32_t bits, const float* xp, int batch, std::vector<float>& suma, std::vector<float>& sumb) {
  // Scalar per-batch extraction remains the control path; AVX2 kernel below handles batch==1 exactly.
  (void)bits; (void)xp; (void)batch; (void)suma; (void)sumb;
}
#endif

static void kernel_ternary_direct_avx2(const MatrixData& m, const float* x, float* out, int batch, int r0, int r1) {
#if defined(__AVX2__)
  thread_local std::vector<uint8_t> syms;
  syms.resize(m.cols);
  for (int r = r0; r < r1; ++r) {
    for (int c = 0; c < m.cols; ++c) syms[c] = fixed2_get(m.fixed2, r, c, m.cols);
    if (batch == 1) accumulate_single_avx2(syms.data(), m.cols, x, m.amin[r], m.bmax[r], out + size_t(r)*batch);
    else accumulate_batch_avx2(syms.data(), m.cols, x, batch, m.amin[r], m.bmax[r], out + size_t(r)*batch);
  }
#else
  kernel_ternary_direct_scalar(m, x, out, batch, r0, r1);
#endif
}

static void run_parallel(const MatrixData& m, const float* x, float* out, int batch, int threads, KernelFn fn,
                         const std::vector<DEntry>* dict = nullptr) {
  std::fill(out, out + size_t(m.rows)*batch, 0.0f);
#ifdef _OPENMP
  omp_set_num_threads(threads);
  #pragma omp parallel for schedule(static)
  for (int r = 0; r < m.rows; ++r) {
    fn(m, x, out, batch, r, r+1);
  }
#else
  (void)threads;
  fn(m, x, out, batch, 0, m.rows);
#endif
}

static void run_parallel_qmoe(const MatrixData& m, const float* x, float* out, int batch, int threads,
                              const std::vector<DEntry>& dict, bool use_avx = false) {
  std::fill(out, out + size_t(m.rows)*batch, 0.0f);
#ifdef _OPENMP
  omp_set_num_threads(threads);
  #pragma omp parallel for schedule(static)
  for (int r = 0; r < m.rows; ++r) {
    if (use_avx) kernel_qmoe_rowdecode_avx2(m, x, out, batch, r, r+1, dict);
    else kernel_qmoe_fused_scalar(m, x, out, batch, r, r+1, &dict);
  }
#else
  (void)threads;
  if (use_avx) kernel_qmoe_rowdecode_avx2(m, x, out, batch, 0, m.rows, dict);
  else kernel_qmoe_fused_scalar(m, x, out, batch, 0, m.rows, &dict);
#endif
}

static std::string json_escape(const std::string& v) {
  std::string out;
  for (char ch : v) {
    if (ch == '\"' || ch == '\\') { out += '\\'; out += ch; }
    else if (ch == '\n') out += "\\n";
    else out += ch;
  }
  return out;
}

static std::string detect_hardware() {
  if (const char* override_hw = std::getenv("PHASE7_HARDWARE")) return override_hw;
#ifdef _WIN32
  if (const char* proc = std::getenv("PROCESSOR_IDENTIFIER")) return proc;
  return "unknown Windows CPU";
#else
  std::ifstream cpuinfo("/proc/cpuinfo");
  std::string line;
  while (std::getline(cpuinfo, line)) {
    const std::string key = "model name";
    if (line.rfind(key, 0) == 0) {
      size_t pos = line.find(':');
      if (pos != std::string::npos) {
        std::string v = line.substr(pos + 1);
        while (!v.empty() && (v[0] == ' ' || v[0] == '\t')) v.erase(v.begin());
        return v;
      }
    }
  }
  return "unknown CPU";
#endif
}

static bool write_metadata(const std::string& outcsv, int rows, int cols) {
  std::ofstream meta(outcsv + ".meta.json");
  if (!meta) return false;
  std::time_t now = std::time(nullptr);
  char utc[32] = {0};
#ifdef _WIN32
  tm tmv{};
  gmtime_s(&tmv, &now);
  std::strftime(utc, sizeof(utc), "%Y-%m-%dT%H:%M:%SZ", &tmv);
#else
  tm tmv{};
  gmtime_r(&now, &tmv);
  std::strftime(utc, sizeof(utc), "%Y-%m-%dT%H:%M:%SZ", &tmv);
#endif
  meta << "{\n"
       << "  \"hardware\": \"" << json_escape(detect_hardware()) << "\",\n"
       << "  \"hardware_source\": \"PHASE7_HARDWARE override or local CPU detection\",\n"
       << "  \"matrix_shape\": \"" << rows << "x" << cols << "\",\n"
       << "  \"created_utc\": \"" << utc << "\",\n"
       << "  \"note\": \"measurement provenance for this CSV; copy the CSV together with this sidecar\"\n"
       << "}\n";
  meta.flush();
  return bool(meta);
}

static long peak_rss_bytes() {
#ifdef _WIN32
  PROCESS_MEMORY_COUNTERS pmc{};
  if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) return (long)pmc.PeakWorkingSetSize;
  return 0;
#else
  struct rusage ru{};
  getrusage(RUSAGE_SELF, &ru);
  return ru.ru_maxrss * 1024L;
#endif
}

static double rel_l2(const std::vector<float>& a, const std::vector<double>& ref) {
  double num=0, den=0;
  for (size_t i=0;i<a.size();++i) { double d=a[i]-ref[i]; num += d*d; den += ref[i]*ref[i]; }
  return den ? std::sqrt(num/den) : 0.0;
}

int main(int argc, char** argv) {
  int rows = argc > 1 ? std::atoi(argv[1]) : 512;
  int cols = argc > 2 ? std::atoi(argv[2]) : 2048;
  int iterations = argc > 3 ? std::atoi(argv[3]) : 30;
  std::string outcsv = argc > 4 ? argv[4] : "KERNEL_BENCHMARK.csv";
  double zfrac = 0.8752225575347742;
  auto dict = build_dictionary();
  auto trie = build_trie(dict);
  MatrixData m = make_matrix(rows, cols, zfrac, 1234567, dict, trie);
  std::mt19937 rng(991);
  std::uniform_real_distribution<float> xd(-1.0f, 1.0f);

  std::ofstream csv(outcsv);
  if (!csv) {
    std::cerr << "failed to open output CSV: " << outcsv << "\n";
    return 2;
  }
  csv << "kernel_id,matrix_shape,format,physical_bytes,nonzero_count,threads,batch_size,iterations,median_ns,p95_ns,peak_rss_bytes,logical_bytes_read,numerical_error\n";
  size_t nonzero=0;
  for (int r=0;r<rows;++r) for(int c=0;c<cols;++c) if (fixed2_get(m.fixed2,r,c,cols)) ++nonzero;

  struct KDef { std::string name; int kind; }; // 0 dense,1 qmoe,2 direct scalar,3 avx2
  std::vector<KDef> kernels = {{"qmoe_dense_dequant_matvec",0},{"qmoe_dict_fused_scalar",1},{"ternary_direct_scalar",2},{"ternary_direct_avx2",3},{"qmoe_rowdecode_avx2",4}};
  std::vector<int> thread_counts = {1,2,4,6};
  std::vector<int> batches = {1,2,4,8};
  std::vector<std::string> cache_modes = {"warm","cold"};
  std::vector<uint8_t> flush(64*1024*1024, 1);

  for (int batch : batches) {
    std::vector<float> x(size_t(cols)*batch);
    for (auto &v : x) v = xd(rng);
    // FP64 reference, direct from fixed2 exact symbols.
    std::vector<double> ref(size_t(rows)*batch, 0.0);
    for (int r=0;r<rows;++r) {
      double a=m.amin[r], b=m.bmax[r];
      for (int c=0;c<cols;++c) {
        int sym=fixed2_get(m.fixed2,r,c,cols);
        if (!sym) continue;
        double w = sym==1?a:b;
        for (int bb=0;bb<batch;++bb) ref[size_t(r)*batch+bb] += w*x[size_t(c)*batch+bb];
      }
    }
    for (int threads : thread_counts) for (const auto& cm : cache_modes) for (const auto& kd : kernels) {
      std::vector<float> out(size_t(rows)*batch);
      std::vector<uint64_t> times;
      int iters = cm == "cold" ? std::max(5, iterations/3) : iterations;
      for (int it=0; it<iters; ++it) {
        if (cm == "cold") {
          uint64_t sink=0;
          for (size_t i=0;i<flush.size();i+=64) sink += flush[i];
          if (sink == 42) std::cerr << "";
        }
        auto t0 = std::chrono::steady_clock::now();
        if (kd.kind == 1) run_parallel_qmoe(m,x.data(),out.data(),batch,threads,dict,false);
        else if (kd.kind == 4) run_parallel_qmoe(m,x.data(),out.data(),batch,threads,dict,true);
        else if (kd.kind == 0) {
          std::fill(out.begin(), out.end(), 0.0f);
#ifdef _OPENMP
          omp_set_num_threads(threads);
          #pragma omp parallel for schedule(static)
#endif
          for (int r = 0; r < m.rows; ++r) kernel_qmoe_dense_dequant_matvec(m,x.data(),out.data(),batch,r,r+1,dict);
        }
        else if (kd.kind == 2) run_parallel(m,x.data(),out.data(),batch,threads,kernel_ternary_direct_scalar);
        else run_parallel(m,x.data(),out.data(),batch,threads,kernel_ternary_direct_avx2);
        auto t1 = std::chrono::steady_clock::now();
        times.push_back((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t1-t0).count());
      }
      std::sort(times.begin(), times.end());
      uint64_t med = times[times.size()/2];
      uint64_t p95 = times[std::min(times.size()-1, size_t(std::ceil(0.95*times.size()))-1)];
      // Per-projection amortized dictionary/header share assumes 256 experts x 3 expert matrices.
      // Payload-local bytes are exact for this benchmark; shared-format overhead is documented in REPRODUCE.md.
      size_t amortized_shared = (512*1024 + 4096) / (256*3);
      size_t phys = (kd.kind == 0 || kd.kind == 1 || kd.kind == 4) ? m.qmoe_payload_bytes + m.row_offsets.size()*4 + rows*8 + amortized_shared : m.fixed2_bytes + rows*8;
      // Logical operand loads, not cache-line traffic: scalar kernels skip zero-weight activations.
      // Batch-1 AVX2 loads full columns and masks zeros; batch-lane AVX2 skips zero columns.
      double activation_loads = 0;
      if (kd.kind == 0) activation_loads = double(rows)*cols*batch*4;
      else if ((kd.kind == 3 || kd.kind == 4) && batch == 1) activation_loads = double(rows)*cols*4;
      else activation_loads = double(nonzero)*batch*4;
      double logical = double(phys) + activation_loads + double(rows)*batch*4;
      if (kd.kind == 0) logical += double(rows)*cols*4*2; // decoded row write plus dense row read
      if (kd.kind == 0 || kd.kind == 1 || kd.kind == 4) {
        logical += double(m.qmoe_payload_bytes / 2) * sizeof(uint64_t); // packed value plus embedded length per compressed code
      }
      // AVX2 implementations stage one row of symbols in cache, never the whole matrix.
      if (kd.kind == 3 || kd.kind == 4) logical += double(rows)*cols*2;
      double err = rel_l2(out, ref);
      std::string kernel_id = kd.name + "_" + cm;
      csv << kernel_id << ',' << rows << 'x' << cols << ',' << ((kd.kind==0||kd.kind==1||kd.kind==4)?"qmoe_dict_u16":"fixed2bit_ternary") << ',' << phys << ',' << nonzero << ',' << threads << ',' << batch << ',' << iters << ',' << med << ',' << p95 << ',' << peak_rss_bytes() << ',' << uint64_t(logical) << ',' << err << "\n";
      std::cerr << kernel_id << " b" << batch << " t" << threads << " med " << med/1e6 << " ms err " << err << "\n";
    }
  }
  csv.flush();
  if (!csv) {
    std::cerr << "failed to finish writing output CSV: " << outcsv << "\n";
    return 3;
  }
  if (!write_metadata(outcsv, rows, cols)) {
    std::cerr << "failed to write output metadata: " << outcsv << ".meta.json\n";
    return 4;
  }
  return 0;
}
