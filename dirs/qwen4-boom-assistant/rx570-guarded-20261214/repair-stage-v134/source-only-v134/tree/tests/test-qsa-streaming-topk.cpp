#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

struct topk_entry {
    float   score = -std::numeric_limits<float>::infinity();
    int32_t id    = -1;
};

static bool better_lex(const topk_entry & a, const topk_entry & b) {
    return a.score > b.score || (a.score == b.score && a.id < b.id);
}

static std::vector<topk_entry> canonical_topk(const std::vector<float> & score, int k) {
    std::vector<topk_entry> all;
    all.reserve(score.size());
    for (int32_t i = 0; i < (int32_t) score.size(); ++i) {
        all.push_back({score[i], i});
    }
    std::sort(all.begin(), all.end(), [](const topk_entry & a, const topk_entry & b) {
        return better_lex(a, b);
    });
    all.resize(k);
    return all;
}

static std::vector<topk_entry> streaming_topk(
        const std::vector<float> & q,
        const std::vector<float> & keys,
        const std::vector<float> & weights,
        const std::vector<float> & mask,
        int dim,
        int n_head,
        int n_pool,
        int block,
        int k) {
    if (dim <= 0 || n_head <= 0 || n_pool <= 0 || block <= 0 || k <= 0 || k > n_pool ||
            q.size() != (size_t) n_head*dim || keys.size() != (size_t) n_pool*dim ||
            weights.size() != (size_t) n_head || mask.size() != (size_t) n_pool) {
        return {};
    }
    for (float x : q)       if (std::isnan(x)) return {};
    for (float x : keys)    if (std::isnan(x)) return {};
    for (float x : weights) if (std::isnan(x)) return {};
    for (float x : mask)    if (std::isnan(x)) return {};

    std::vector<topk_entry> state(k);
    int n_state = 0;
    std::vector<float> score_block(block);

    for (int p0 = 0; p0 < n_pool; p0 += block) {
        const int pn = std::min(block, n_pool - p0);
        for (int p = 0; p < pn; ++p) {
            float score = 0.0f;
            for (int h = 0; h < n_head; ++h) {
                float qk = 0.0f;
                for (int d = 0; d < dim; ++d) {
                    qk += q[h*dim + d]*keys[(p0 + p)*dim + d];
                }
                score += std::max(qk, 0.0f)*weights[h];
            }
            score_block[p] = score + mask[p0 + p];
        }
        for (int p = 0; p < pn; ++p) {
            const topk_entry cur{score_block[p], p0 + p};
            if (n_state < k) {
                state[n_state++] = cur;
                continue;
            }
            int worst = 0;
            for (int i = 1; i < k; ++i) {
                if (better_lex(state[worst], state[i])) {
                    worst = i;
                }
            }
            if (better_lex(cur, state[worst])) {
                state[worst] = cur;
            }
        }
    }

    std::sort(state.begin(), state.end(), [](const topk_entry & a, const topk_entry & b) {
        return better_lex(a, b);
    });
    return state;
}

static std::vector<float> dense_scores(
        const std::vector<float> & q,
        const std::vector<float> & keys,
        const std::vector<float> & weights,
        const std::vector<float> & mask,
        int dim,
        int n_head,
        int n_pool) {
    std::vector<float> dense(n_pool);
    for (int p = 0; p < n_pool; ++p) {
        float score = 0.0f;
        for (int h = 0; h < n_head; ++h) {
            float qk = 0.0f;
            for (int d = 0; d < dim; ++d) {
                qk += q[h*dim + d]*keys[p*dim + d];
            }
            score += std::max(qk, 0.0f)*weights[h];
        }
        dense[p] = score + mask[p];
    }
    return dense;
}

static bool same_set(const std::vector<topk_entry> & a, const std::vector<topk_entry> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    std::vector<int32_t> aa;
    std::vector<int32_t> bb;
    for (size_t i = 0; i < a.size(); ++i) {
        aa.push_back(a[i].id);
        bb.push_back(b[i].id);
    }
    std::sort(aa.begin(), aa.end());
    std::sort(bb.begin(), bb.end());
    if (aa != bb) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i].score, &b[i].score, sizeof(float)) != 0) {
            return false;
        }
    }
    return true;
}

struct packed_union {
    std::vector<int32_t> indices;
    std::vector<int32_t> counts;
};

static packed_union dense_mask_union(const std::vector<std::vector<uint8_t>> & visible, int n_kv, int ncols1, int cap) {
    const int n_tokens = (int) visible.size();
    const int n_lists = (n_tokens + ncols1 - 1)/ncols1;
    packed_union out{std::vector<int32_t>((size_t) n_lists*cap, -1), std::vector<int32_t>(n_lists, 0)};
    for (int g = 0; g < n_lists; ++g) {
        int row_count = 0;
        for (int c = 0; c < n_kv; ++c) {
            bool selected = false;
            for (int q = g*ncols1; q < std::min(n_tokens, (g + 1)*ncols1); ++q) {
                selected = selected || visible[q][c] != 0;
            }
            if (selected) {
                if (row_count < cap) {
                    out.indices[(size_t) g*cap + row_count] = c;
                }
                ++row_count;
            }
        }
        out.counts[g] = std::min(row_count, cap);
    }
    return out;
}

static packed_union packed_selection_union(const std::vector<std::vector<int32_t>> & selected, int ncols1, int cap) {
    const int n_tokens = (int) selected.size();
    const int n_lists = (n_tokens + ncols1 - 1)/ncols1;
    packed_union out{std::vector<int32_t>((size_t) n_lists*cap, -1), std::vector<int32_t>(n_lists, 0)};
    for (int g = 0; g < n_lists; ++g) {
        std::vector<int32_t> merged;
        for (int q = g*ncols1; q < std::min(n_tokens, (g + 1)*ncols1); ++q) {
            merged.insert(merged.end(), selected[q].begin(), selected[q].end());
        }
        std::sort(merged.begin(), merged.end());
        merged.erase(std::unique(merged.begin(), merged.end()), merged.end());
        const int count = std::min<int>((int) merged.size(), cap);
        for (int i = 0; i < count; ++i) {
            out.indices[(size_t) g*cap + i] = merged[i];
        }
        out.counts[g] = count;
    }
    return out;
}

static bool expect(bool ok, const char * name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", name);
        return false;
    }
    return true;
}

int main() {
    bool ok = true;

    {
        constexpr int dim = 8;
        constexpr int n_head = 3;
        constexpr int n_pool = 173;
        constexpr int k = 7;
        std::mt19937 rng(1234);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> q(n_head*dim), keys(n_pool*dim), weights(n_head), mask(n_pool, 0.0f);
        for (auto & x : q)      x = dist(rng);
        for (auto & x : keys)   x = dist(rng);
        for (auto & x : weights) x = 1.0f/sqrtf((float) dim);
        mask[17] = -std::numeric_limits<float>::infinity();
        mask[88] = -std::numeric_limits<float>::infinity();

        const auto dense = dense_scores(q, keys, weights, mask, dim, n_head, n_pool);
        const auto ref = canonical_topk(dense, k);
        std::vector<topk_entry> ps;
        for (int32_t i = 0; i < n_pool; ++i) ps.push_back({dense[i], i});
        std::partial_sort(ps.begin(), ps.begin() + k, ps.end(), [](const topk_entry & a, const topk_entry & b) {
            return a.score > b.score;
        });
        ps.resize(k);
        for (int block : {1, 5, 64, 1024}) {
            const auto got = streaming_topk(q, keys, weights, mask, dim, n_head, n_pool, block, k);
            ok &= expect(same_set(got, ref), "streaming top-k equals lexicographic exact reference");
            ok &= expect(same_set(got, ps), "streaming top-k equals dense partial-sort reference without ties");
        }
        ok &= expect(streaming_topk(q, keys, weights, mask, dim, n_head, n_pool, 0, k).empty(), "zero block fails closed");
        std::vector<float> bad_mask = mask;
        bad_mask[3] = std::numeric_limits<float>::quiet_NaN();
        ok &= expect(streaming_topk(q, keys, weights, bad_mask, dim, n_head, n_pool, 5, k).empty(), "NaN mask fails closed");
    }

    {
        constexpr int dim = 1;
        constexpr int n_head = 1;
        constexpr int n_pool = 12;
        constexpr int k = 4;
        std::vector<float> q{1.0f}, weights{1.0f}, mask(n_pool, 0.0f);
        std::vector<float> keys{5, 5, 5, 5, 6, 1, 6, 5, 2, 6, 5, 0};
        const auto dense = dense_scores(q, keys, weights, mask, dim, n_head, n_pool);
        const auto ref = canonical_topk(dense, k);
        const auto got = streaming_topk(q, keys, weights, mask, dim, n_head, n_pool, 3, k);
        ok &= expect(same_set(got, ref), "exact tie handling keeps earliest tied pool ids");
        const std::vector<int32_t> want{4, 6, 9, 0};
        std::vector<int32_t> ids;
        for (const auto & x : got) ids.push_back(x.id);
        ok &= expect(ids == want, "tie result order is deterministic lexicographic order");
    }

    {
        constexpr int n_kv = 37;
        constexpr int n_tokens = 17;
        constexpr int cap = 19;
        std::vector<std::vector<int32_t>> selected(n_tokens);
        std::vector<std::vector<uint8_t>> visible(n_tokens, std::vector<uint8_t>(n_kv, 0));
        for (int t = 0; t < n_tokens; ++t) {
            for (int i = 0; i < 7; ++i) {
                const int32_t c = (t*11 + i*5 + i*i) % n_kv;
                selected[t].push_back(c);
                visible[t][c] = 1;
            }
            std::sort(selected[t].begin(), selected[t].end());
            selected[t].erase(std::unique(selected[t].begin(), selected[t].end()), selected[t].end());
        }
        for (int ncols1 : {1, 8}) {
            const auto dense = dense_mask_union(visible, n_kv, ncols1, cap);
            const auto packed = packed_selection_union(selected, ncols1, cap);
            ok &= expect(dense.indices == packed.indices && dense.counts == packed.counts,
                    "packed selection union matches dense finite-mask scan");
        }
    }

    {
        // target-shaped logical allocation accounting; not an allocation claim
        const uint64_t n_pool = 262273; // live rows plus fixed-shape scratch rows
        const uint64_t n_tokens = 512;
        const uint64_t n_top_pool = 32768;
        const uint64_t block = 1024;
        const uint64_t kpool = 4;
        const uint64_t n_kv = 1048576;
        const uint64_t dense_score = 4*n_pool*n_tokens;
        const uint64_t stream_state = 8*n_top_pool*n_tokens + 4*block*n_tokens;
        const uint64_t dense_mask = 2*n_kv*n_tokens;
        const uint64_t n_sel = kpool*n_top_pool + kpool - 1;
        const uint64_t packed_sel = 4*n_sel*n_tokens;
        ok &= expect(dense_score == 537135104, "target dense score bytes");
        ok &= expect(stream_state == 136314880, "target streaming score state bytes");
        ok &= expect(dense_mask == 1073741824, "target dense mask bytes");
        ok &= expect(packed_sel == 268441600, "target packed selection bytes");
    }

    if (!ok) {
        return 1;
    }
    std::printf("test-qsa-streaming-topk: OK\n");
    return 0;
}
