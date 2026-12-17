#pragma once

#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

// Assign stable rows in the compact pooled-key arena. A key is the tuple of
// global raw cache cells that form one pool; identical pools can share a row.
struct llama_qsa_compact_pool_assignment {
    std::map<std::vector<uint32_t>, uint32_t> row_by_key;
    std::vector<std::vector<uint32_t>> rows;
};

inline llama_qsa_compact_pool_assignment llama_qsa_compact_assign_pool_rows(
        const std::vector<std::vector<std::vector<uint32_t>>> & keys_by_seq,
        uint32_t capacity,
        const std::map<std::vector<uint32_t>, uint32_t> & previous) {
    llama_qsa_compact_pool_assignment res;
    res.rows.resize(keys_by_seq.size());

    bool has_keys = false;
    for (const auto & seq_keys : keys_by_seq) {
        has_keys = has_keys || !seq_keys.empty();
    }
    if (capacity == 0) {
        if (has_keys) {
            throw std::runtime_error("compact QSA pooled-row arena exhausted");
        }
        return res;
    }

    std::set<uint32_t> used;

    auto preserve = [&](const std::vector<uint32_t> & key) -> bool {
        if (res.row_by_key.find(key) != res.row_by_key.end()) {
            return true;
        }
        const auto it = previous.find(key);
        if (it == previous.end()) {
            return false;
        }
        if (it->second >= capacity) {
            throw std::runtime_error("compact QSA pooled-row id exceeds the arena");
        }
        if (!used.insert(it->second).second) {
            throw std::runtime_error("compact QSA pooled-row ownership is ambiguous");
        }
        res.row_by_key[key] = it->second;
        return true;
    };

    for (const auto & seq_keys : keys_by_seq) {
        for (const auto & key : seq_keys) {
            if (key.empty()) {
                throw std::runtime_error("compact QSA pool key is empty");
            }
            preserve(key);
        }
    }

    uint32_t next = 0;
    auto allocate = [&]() -> uint32_t {
        while (next < capacity && used.count(next) != 0) {
            ++next;
        }
        if (next == capacity) {
            throw std::runtime_error("compact QSA pooled-row arena exhausted");
        }
        used.insert(next);
        return next++;
    };

    for (size_t s = 0; s < keys_by_seq.size(); ++s) {
        res.rows[s].resize(keys_by_seq[s].size());
        for (size_t i = 0; i < keys_by_seq[s].size(); ++i) {
            const auto & key = keys_by_seq[s][i];
            auto it = res.row_by_key.find(key);
            if (it == res.row_by_key.end()) {
                const uint32_t row = allocate();
                it = res.row_by_key.emplace(key, row).first;
            }
            res.rows[s][i] = it->second;
        }
    }

    return res;
}
