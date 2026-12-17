#include "../src/llama-qsa-compact.h"

#include <cstdio>
#include <stdexcept>
#include <vector>

#define TEST_ASSERT(cond) do { if (!(cond)) { std::fprintf(stderr, "%s:%d: assertion failed: %s\n", __FILE__, __LINE__, #cond); return 1; } } while (0)

using key_list = std::vector<std::vector<std::vector<uint32_t>>>;

static std::vector<std::vector<uint32_t>> order_keys(const std::vector<std::pair<int32_t, uint32_t>> & cells, uint32_t kpool) {
    std::vector<std::vector<uint32_t>> res;
    for (size_t j = 0; j + kpool <= cells.size(); j += kpool) {
        std::vector<uint32_t> key;
        for (uint32_t k = 0; k < kpool; ++k) {
            key.push_back(cells[j + k].second);
        }
        res.push_back(key);
    }
    return res;
}

static bool throws_error(const key_list & keys, uint32_t capacity, const std::map<std::vector<uint32_t>, uint32_t> & previous = {}) {
    try {
        (void) llama_qsa_compact_assign_pool_rows(keys, capacity, previous);
    } catch (const std::runtime_error &) {
        return true;
    }
    return false;
}

int main() {
    // non-contiguous raw cells can form one pool and keep their row when a later pool is appended
    key_list keys = {{{10, 2, 7, 5}}};
    auto a0 = llama_qsa_compact_assign_pool_rows(keys, 8, {});
    TEST_ASSERT(a0.rows[0][0] == 0);

    keys[0].push_back({3, 11, 0, 8});
    auto a1 = llama_qsa_compact_assign_pool_rows(keys, 8, a0.row_by_key);
    TEST_ASSERT(a1.rows[0][0] == 0);
    TEST_ASSERT(a1.rows[0][1] == 1);
    TEST_ASSERT(a1.row_by_key.size() == 2);

    // a common position shift does not change order-mode keys, so row ids are stable
    std::vector<std::pair<int32_t, uint32_t>> cells = {
        {20, 10}, {21, 2}, {22, 7}, {23, 5},
        {24, 3}, {25, 11}, {26, 0}, {27, 8},
    };
    TEST_ASSERT(order_keys(cells, 4) == keys[0]);
    for (auto & cell : cells) {
        cell.first += 17;
    }
    key_list shifted = {order_keys(cells, 4)};
    auto a_shift = llama_qsa_compact_assign_pool_rows(shifted, 8, a1.row_by_key);
    TEST_ASSERT(a_shift.rows == a1.rows);
    TEST_ASSERT(a_shift.row_by_key == a1.row_by_key);

    // rollback drops the removed key and frees its row; a later block can reuse it deterministically
    key_list rollback = {{{10, 2, 7, 5}}};
    auto ar0 = llama_qsa_compact_assign_pool_rows(rollback, 8, a1.row_by_key);
    TEST_ASSERT(ar0.rows[0][0] == 0);
    TEST_ASSERT(ar0.row_by_key.size() == 1);

    rollback[0].push_back({4, 6, 9, 12});
    auto ar1 = llama_qsa_compact_assign_pool_rows(rollback, 8, ar0.row_by_key);
    TEST_ASSERT(ar1.rows[0][0] == 0);
    TEST_ASSERT(ar1.rows[0][1] == 1);

    // shared cells in several sequences share one pooled row instead of duplicating it
    key_list shared = {
        {{10, 2, 7, 5}, {3, 11, 0, 8}},
        {{10, 2, 7, 5}},
    };
    auto as = llama_qsa_compact_assign_pool_rows(shared, 8, a1.row_by_key);
    TEST_ASSERT(as.rows[0][0] == 0);
    TEST_ASSERT(as.rows[1][0] == 0);
    TEST_ASSERT(as.row_by_key.size() == 2);

    // malformed input and capacity overflow fail closed
    TEST_ASSERT(throws_error({{{}}}, 8));
    TEST_ASSERT(throws_error({{{1, 2, 3, 4}}, {{5, 6, 7, 8}}}, 1));
    TEST_ASSERT(throws_error({{{1, 2, 3, 4}}}, 8, std::map<std::vector<uint32_t>, uint32_t>{{{1, 2, 3, 4}, 8}}));
    TEST_ASSERT(throws_error({{{1, 2, 3, 4}}}, 0));
    TEST_ASSERT(llama_qsa_compact_assign_pool_rows({}, 0, {}).rows.empty());

    std::printf("test-qsa-compact: OK\n");
    return 0;
}
