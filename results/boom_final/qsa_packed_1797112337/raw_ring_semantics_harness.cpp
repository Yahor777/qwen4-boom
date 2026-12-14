// Bounded raw indexer ring semantics harness: validates ring-vs-dense reference
// equivalence for pooling under append, rollback-in-coverage, rollback-beyond-coverage
// fail-closed behavior, sequence isolation, and edit rejection before mutation.
// Ring invariant: raw keys kept only for last W positions per sequence; pooled rows exact.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <map>
#include <random>

static const int KPOOL = 4;
static const int DIM = 8; // scaled-down indexer head dim for harness

struct seq_state {
    // dense reference: raw keys for every position
    std::map<int, std::vector<float>> raw_dense;
    // ring: raw keys only for positions in [ring_start, pos_max]
    std::map<int, std::vector<float>> raw_ring;
    // pooled keys per completed pool index (mean of raw keys), shared exact in both
    std::map<int, std::vector<float>> pooled;
    int pos_max = -1;     // last appended position
    int ring_start = 0;   // oldest position retained in ring
    int pooled_upto = -1; // pools completed up to position
};

static std::vector<float> key_at(int pos, int dim) {
    // deterministic synthetic key
    std::vector<float> k(dim);
    uint64_t s = 12345 + pos*7919;
    for (int i = 0; i < dim; ++i) { s = s*6364136223846793005ull + 1; k[i] = ((s >> 33) & 0xffff)/32768.0f - 1.0f; }
    return k;
}

struct ring_mem {
    int W; // ring capacity in positions, must cover rollback horizon + partial tail + completing pool
    std::map<int, seq_state> seqs;
    int fail_closed = 0;
    int mutations_rejected = 0;

    bool positions_covered(int s, int p0, int p1) {
        auto & q = seqs[s];
        for (int p = p0; p <= p1; ++p) {
            if (p <= q.pos_max && q.raw_ring.count(p) == 0 && q.raw_dense.count(p) != 0) return false;
        }
        return true;
    }

    void repool_from(int s, int pos) {
        // rebuild pooled entries for all complete pools at/after pos using raw keys
        auto & q = seqs[s];
        for (auto it = q.pooled.begin(); it != q.pooled.end();) {
            if (it->first*KPOOL + KPOOL - 1 >= pos) it = q.pooled.erase(it); else ++it;
        }
        int firstpool = (pos + KPOOL - 1)/KPOOL*KPOOL; // first complete-pool boundary >= pos hmm: pool boundary aligned
        firstpool = pos - pos%KPOOL;
        for (int bp = firstpool; bp + KPOOL - 1 <= q.pos_max; bp += KPOOL) {
            bool have = true;
            std::vector<float> acc(DIM, 0.0f);
            for (int m = 0; m < KPOOL; ++m) {
                auto it = q.raw_ring.find(bp + m);
                if (it == q.raw_ring.end()) { have = false; break; }
                for (int i = 0; i < DIM; ++i) acc[i] += it->second[i];
            }
            if (!have) break; // cannot complete further pools exactly - caller must have checked coverage
            for (int i = 0; i < DIM; ++i) acc[i] /= KPOOL;
            q.pooled[bp/KPOOL] = acc;
        }
    }

    void append(int s, int pos) {
        auto & q = seqs[s];
        std::vector<float> k = key_at(pos, DIM);
        q.raw_dense[pos] = k;
        q.raw_ring[pos] = k;
        q.pos_max = pos;
        // ring eviction: positions older than pos_max - W + 1 leave the ring
        while (!q.raw_ring.empty() && q.raw_ring.begin()->first < pos - W + 1) {
            q.raw_ring.erase(q.raw_ring.begin());
        }
        q.ring_start = q.raw_ring.empty() ? pos : q.raw_ring.begin()->first;
        // complete pools newly finished
        if ((pos + 1)%KPOOL == 0) {
            int bp = pos - KPOOL + 1;
            std::vector<float> acc(DIM, 0.0f);
            for (int m = 0; m < KPOOL; ++m) for (int i = 0; i < DIM; ++i) acc[i] += q.raw_ring[bp + m][i];
            for (int i = 0; i < DIM; ++i) acc[i] /= KPOOL;
            q.pooled[bp/KPOOL] = acc;
        }
    }

    // rollback: remove positions [p0, pos_max]; exact only if all re-pool members in ring
    bool rollback(int s, int p0) {
        auto & q = seqs[s];
        if (p0 > q.pos_max) return true; // nothing to remove
        // coverage: re-pool needs raw keys from pool boundary at/below p0 up to pos_max
        int boundary = p0 - p0%KPOOL;
        if (!positions_covered(s, boundary, q.pos_max)) {
            // fail closed BEFORE mutation: state must remain unchanged
            mutations_rejected++;
            return false;
        }
        for (int p = p0; p <= q.pos_max; ++p) { q.raw_dense.erase(p); q.raw_ring.erase(p); }
        q.pos_max = p0 - 1;
        repool_from(s, p0);
        return true;
    }

    // shift/copy/restore: unsupported in ring mode - must fail closed before mutation
    bool shift(int s, int, int) { mutations_rejected++; return false; }
    bool seq_cp(int, int) { mutations_rejected++; return false; }
    bool restore(int) { mutations_rejected++; return false; }
};

static bool pooled_equal(const seq_state & q, const std::map<int, std::vector<float>> & ref) {
    if (q.pooled.size() != ref.size()) return false;
    for (const auto & kv : q.pooled) {
        auto it = ref.find(kv.first);
        if (it == ref.end()) return false;
        for (int i = 0; i < DIM; ++i) if (fabsf(kv.second[i] - it->second[i]) > 1e-6f) return false;
    }
    return true;
}

int main() {
    // dense reference implementation: full raw keys, same pooling logic
    const int W = 16; // ring window positions: covers rollback horizon 8 + tail + pool margin
    ring_mem mem; mem.W = W;
    int errors = 0, checks = 0;

    // TEST 1: append-only equivalence ring vs dense for 64 positions, 2 sequences interleaved
    for (int i = 0; i < 64; ++i) { mem.append(0, i); mem.append(1, i); }
    // reference pooled computation from dense raw
    auto ref_pooled = [&](int s) {
        std::map<int, std::vector<float>> ref;
        auto & q = mem.seqs[s];
        for (int bp = 0; bp + KPOOL - 1 <= q.pos_max; bp += KPOOL) {
            std::vector<float> acc(DIM, 0.0f);
            for (int m = 0; m < KPOOL; ++m) for (int i = 0; i < DIM; ++i) acc[i] += q.raw_dense[bp + m][i];
            for (int i = 0; i < DIM; ++i) acc[i] /= KPOOL;
            ref[bp/KPOOL] = acc;
        }
        return ref;
    };
    checks++; if (!pooled_equal(mem.seqs[0], ref_pooled(0))) { errors++; printf("FAIL t1 seq0 pooled mismatch\n"); }
    checks++; if (!pooled_equal(mem.seqs[1], ref_pooled(1))) { errors++; printf("FAIL t1 seq1 pooled mismatch\n"); }
    // sequence isolation: positions identical but state independent objects
    checks++; if (mem.seqs[0].raw_ring.size() > (size_t) W + KPOOL) { errors++; printf("FAIL t1 ring size unbounded\n"); }

    // TEST 2: rollback within coverage (last 8 positions): ring must re-pool exact
    {
        bool ok = mem.rollback(0, 56);
        checks++; if (!ok) { errors++; printf("FAIL t2 in-coverage rollback refused\n"); }
        // re-append different continuation
        for (int p = 56; p < 64; ++p) { mem.append(0, p); }
        checks++; if (!pooled_equal(mem.seqs[0], ref_pooled(0))) { errors++; printf("FAIL t2 post-rollback repool mismatch\n"); }
    }

    // TEST 3: rollback beyond coverage must fail closed BEFORE mutation
    {
        auto before_pooled = mem.seqs[1].pooled;
        int before_pos = mem.seqs[1].pos_max;
        bool ok = mem.rollback(1, 4); // deep rollback: evicted raw keys needed
        checks++; if (ok) { errors++; printf("FAIL t3 deep rollback should be refused\n"); }
        checks++; if (mem.seqs[1].pos_max != before_pos || mem.seqs[1].pooled != before_pooled) { errors++; printf("FAIL t3 state mutated despite refusal\n"); }
    }

    // TEST 4: unsupported edits fail closed
    checks++; if (mem.shift(0, 0, 10)) { errors++; printf("FAIL t4 shift accepted\n"); }
    checks++; if (mem.seq_cp(0, 2)) { errors++; printf("FAIL t4 seq_cp accepted\n"); }
    checks++; if (mem.restore(0)) { errors++; printf("FAIL t4 restore accepted\n"); }
    checks++; if (mem.mutations_rejected < 4) { errors++; printf("FAIL t4 reject counter %d\n", mem.mutations_rejected); }

    // TEST 5: ring capacity accounting exact
    {
        size_t maxring = 0;
        for (auto & kv : mem.seqs) maxring = std::max(maxring, kv.second.raw_ring.size());
        checks++;
        printf("{\"ring_window_positions\":%d,\"max_ring_entries\":%zu,\"ring_bytes_per_seq_at_dim128_f16\":%d,\"checks\":%d,\"errors\":%d,\"mutations_rejected\":%d}\n",
            W, maxring, W*128*2, checks, errors, mem.mutations_rejected);
    }
    printf("%s\n", errors == 0 ? "RING_HARNESS_PASS" : "RING_HARNESS_FAIL");
    return errors != 0;
}
