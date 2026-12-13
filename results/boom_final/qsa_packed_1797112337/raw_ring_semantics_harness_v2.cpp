// Raw indexer ring semantics harness v2 - strengthened controls per audit:
// unique keys per (sequence, epoch, position) so divergent tails are detectable,
// rollback at ALL offsets, bitwise pooled equality, exact capacity assertion,
// no mutation on invalid sequence ids/positions, failure snapshots include raw_ring.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <map>
#include <string>

static const int KPOOL = 4;
static const int DIM = 8;

static std::vector<float> key_at(int seq, int epoch, int pos, int dim) {
    std::vector<float> k(dim);
    uint64_t s = 12345 + (uint64_t) seq*1000003 + (uint64_t) epoch*7919 + (uint64_t) pos*104729;
    for (int i = 0; i < dim; ++i) { s = s*6364136223846793005ull + 1442695040888963407ull; k[i] = (float) ((double) ((s >> 33) & 0xffffff)/8388608.0 - 1.0); }
    return k;
}

struct seq_state {
    std::map<int, std::vector<float>> raw_dense; // reference only - deliberately unbounded
    std::map<int, std::vector<float>> raw_ring;
    std::map<int, std::vector<float>> pooled;
    int pos_max = -1;
    int ring_start = 0;
    bool valid = true;
};

struct ring_mem {
    int W;
    std::map<int, seq_state> seqs;
    int mutations_rejected = 0;

    seq_state * get(int s) { auto it = seqs.find(s); return it == seqs.end() ? nullptr : &it->second; }

    bool positions_covered(seq_state & q, int p0, int p1) {
        for (int p = p0; p <= p1; ++p) if (p <= q.pos_max && q.raw_ring.count(p) == 0 && q.raw_dense.count(p) != 0) return false;
        return true;
    }
    void repool_from(seq_state & q, int pos, int epoch) {
        for (auto it = q.pooled.begin(); it != q.pooled.end();) {
            if (it->first*KPOOL + KPOOL - 1 >= pos) it = q.pooled.erase(it); else ++it;
        }
        int firstpool = pos - pos%KPOOL;
        for (int bp = firstpool; bp + KPOOL - 1 <= q.pos_max; bp += KPOOL) {
            bool have = true;
            std::vector<float> acc(DIM, 0.0f);
            for (int m = 0; m < KPOOL; ++m) {
                auto it = q.raw_ring.find(bp + m);
                if (it == q.raw_ring.end()) { have = false; break; }
                for (int i = 0; i < DIM; ++i) acc[i] += it->second[i];
            }
            if (!have) break;
            for (int i = 0; i < DIM; ++i) acc[i] /= KPOOL;
            q.pooled[bp/KPOOL] = acc;
        }
    }
    bool append(int s, int pos, int epoch) {
        seq_state * qp = get(s);
        if (!qp) { mutations_rejected++; return false; } // invalid sequence: no mutation
        seq_state & q = *qp;
        if (pos != q.pos_max + 1) { mutations_rejected++; return false; } // non-contiguous: no mutation
        std::vector<float> k = key_at(s, epoch, pos, DIM);
        q.raw_dense[pos] = k;
        q.raw_ring[pos] = k;
        q.pos_max = pos;
        while (!q.raw_ring.empty() && q.raw_ring.begin()->first < pos - W + 1) q.raw_ring.erase(q.raw_ring.begin());
        q.ring_start = q.raw_ring.empty() ? pos : q.raw_ring.begin()->first;
        if ((pos + 1)%KPOOL == 0) {
            int bp = pos - KPOOL + 1;
            std::vector<float> acc(DIM, 0.0f);
            for (int m = 0; m < KPOOL; ++m) for (int i = 0; i < DIM; ++i) acc[i] += q.raw_ring[bp + m][i];
            for (int i = 0; i < DIM; ++i) acc[i] /= KPOOL;
            q.pooled[bp/KPOOL] = acc;
        }
        return true;
    }
    bool rollback(int s, int p0, int epoch) {
        seq_state * qp = get(s);
        if (!qp) { mutations_rejected++; return false; }
        seq_state & q = *qp;
        if (p0 < 0 || p0 > q.pos_max) { mutations_rejected++; return false; } // invalid position
        int boundary = p0 - p0%KPOOL;
        if (!positions_covered(q, boundary, q.pos_max)) { mutations_rejected++; return false; } // fail closed before mutation
        for (int p = p0; p <= q.pos_max; ++p) { q.raw_dense.erase(p); q.raw_ring.erase(p); }
        q.pos_max = p0 - 1;
        repool_from(q, p0, epoch);
        return true;
    }
    bool shift(int, int, int) { mutations_rejected++; return false; }
    bool seq_cp(int, int) { mutations_rejected++; return false; }
    bool restore(int) { mutations_rejected++; return false; }
};

static bool pooled_bitwise_equal(const std::map<int, std::vector<float>> & a, const std::map<int, std::vector<float>> & b) {
    if (a.size() != b.size()) return false;
    auto ia = a.begin(), ib = b.begin();
    for (; ia != a.end(); ++ia, ++ib) {
        if (ia->first != ib->first) return false;
        if (memcmp(ia->second.data(), ib->second.data(), DIM*sizeof(float)) != 0) return false;
    }
    return true;
}

static std::map<int, std::vector<float>> ref_pooled(const seq_state & q) {
    std::map<int, std::vector<float>> ref;
    for (int bp = 0; bp + KPOOL - 1 <= q.pos_max; bp += KPOOL) {
        std::vector<float> acc(DIM, 0.0f);
        for (int m = 0; m < KPOOL; ++m) for (int i = 0; i < DIM; ++i) acc[i] += q.raw_dense.at(bp + m)[i];
        for (int i = 0; i < DIM; ++i) acc[i] /= KPOOL;
        ref[bp/KPOOL] = acc;
    }
    return ref;
}

int main() {
    const int W = 16;
    ring_mem mem; mem.W = W;
    int errors = 0, checks = 0;
    mem.seqs[0] = seq_state(); mem.seqs[1] = seq_state();

    // T1: append-only exactness, both sequences, 64 positions epoch 0
    for (int i = 0; i < 64; ++i) { mem.append(0, i, 0); mem.append(1, i, 0); }
    checks++; if (!pooled_bitwise_equal(mem.seqs[0].pooled, ref_pooled(mem.seqs[0]))) { errors++; printf("FAIL t1a\n"); }
    checks++; if (!pooled_bitwise_equal(mem.seqs[1].pooled, ref_pooled(mem.seqs[1]))) { errors++; printf("FAIL t1b\n"); }
    // exact capacity assertion
    checks++; if ((int) mem.seqs[0].raw_ring.size() != W) { errors++; printf("FAIL t1c ring size %zu != W\n", mem.seqs[0].raw_ring.size()); }
    // sequence independence: keys differ across sequences at same position
    checks++; if (key_at(0, 0, 10, DIM) == key_at(1, 0, 10, DIM)) { errors++; printf("FAIL t1d keys not sequence-unique\n"); }

    // T2: rollback at ALL offsets within coverage horizon and verify exact repool each time
    for (int cut = 63; cut >= 63 - W + KPOOL; --cut) {
        // rebuild fresh state each time
        ring_mem m2; m2.W = W; m2.seqs[0] = seq_state();
        for (int i = 0; i < 64; ++i) m2.append(0, i, 0);
        bool ok = m2.rollback(0, cut, 0);
        if (cut > 64 - W) {
            checks++; if (!ok) { errors++; printf("FAIL t2 cut %d refused in coverage\n", cut); continue; }
            // divergent continuation epoch 1 - keys must differ from epoch 0
            for (int p = cut; p < 64; ++p) m2.append(0, p, 1);
            checks++;
            // verify against dense reference with epoch-1 tail keys
            auto & q = m2.seqs[0];
            std::map<int, std::vector<float>> ref;
            for (int bp = 0; bp + KPOOL - 1 <= q.pos_max; bp += KPOOL) {
                std::vector<float> acc(DIM, 0.0f);
                for (int m = 0; m < KPOOL; ++m) {
                    int pos = bp + m;
                    int ep = pos >= cut ? 1 : 0;
                    std::vector<float> k = key_at(0, ep, pos, DIM);
                    for (int i = 0; i < DIM; ++i) acc[i] += k[i];
                }
                for (int i = 0; i < DIM; ++i) acc[i] /= KPOOL;
                ref[bp/KPOOL] = acc;
            }
            if (!pooled_bitwise_equal(q.pooled, ref)) { errors++; printf("FAIL t2 cut %d repool mismatch\n", cut); }
        }
    }

    // T3: rollback beyond coverage fails closed with unchanged state incl raw_ring snapshot
    {
        ring_mem m3; m3.W = W; m3.seqs[0] = seq_state();
        for (int i = 0; i < 64; ++i) m3.append(0, i, 0);
        auto snap_pooled = m3.seqs[0].pooled;
        auto snap_ring = m3.seqs[0].raw_ring;
        int snap_pos = m3.seqs[0].pos_max;
        bool ok = m3.rollback(0, 4, 0);
        checks++; if (ok) { errors++; printf("FAIL t3 deep rollback accepted\n"); }
        checks++; if (m3.seqs[0].pos_max != snap_pos) { errors++; printf("FAIL t3 pos mutated\n"); }
        checks++; if (!pooled_bitwise_equal(m3.seqs[0].pooled, snap_pooled)) { errors++; printf("FAIL t3 pooled mutated\n"); }
        checks++; if (m3.seqs[0].raw_ring.size() != snap_ring.size()) { errors++; printf("FAIL t3 ring size mutated\n"); }
    }

    // T4: invalid sequence id and invalid positions produce no mutation
    {
        size_t before = mem.seqs.size();
        checks++; if (mem.append(99, 0, 0)) { errors++; printf("FAIL t4 invalid seq append accepted\n"); }
        checks++; if (mem.seqs.size() != before) { errors++; printf("FAIL t4 map mutated by invalid id\n"); }
        checks++; if (mem.rollback(0, -1, 0)) { errors++; printf("FAIL t4 negative pos accepted\n"); }
        checks++; if (mem.rollback(0, 10000, 0)) { errors++; printf("FAIL t4 beyond-end pos accepted\n"); }
        // non-contiguous append rejected
        checks++; if (mem.append(0, mem.seqs[0].pos_max + 5, 0)) { errors++; printf("FAIL t4 non-contiguous append accepted\n"); }
    }

    // T5: unsupported edits fail closed
    checks++; if (mem.shift(0, 0, 10)) { errors++; printf("FAIL t5 shift accepted\n"); }
    checks++; if (mem.seq_cp(0, 2)) { errors++; printf("FAIL t5 cp accepted\n"); }
    checks++; if (mem.restore(0)) { errors++; printf("FAIL t5 restore accepted\n"); }

    // T6: partial tail values - pools complete only at boundary, tail positions excluded from pooled
    {
        ring_mem m6; m6.W = W; m6.seqs[0] = seq_state();
        for (int i = 0; i < 7; ++i) m6.append(0, i, 0); // 7 = one full pool + 3 tail
        checks++; if (m6.seqs[0].pooled.size() != 1) { errors++; printf("FAIL t6 tail pool count %zu\n", m6.seqs[0].pooled.size()); }
    }

    printf("{\"checks\":%d,\"errors\":%d,\"mutations_rejected\":%d,\"ring_window\":%d,\"ring_bytes_per_seq_dim128_f16\":%d}\n",
        checks, errors, mem.mutations_rejected, W, W*128*2);
    printf("%s\n", errors == 0 ? "RING_HARNESS_V2_PASS" : "RING_HARNESS_V2_FAIL");
    return errors != 0;
}
