#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <queue>
#include <stdexcept>
#include <vector>

using namespace std;

struct Node {
    uint64_t weight;
    int parent;
    int left;
    int right;
    int symbol;
};

static vector<uint8_t> build_lengths(const vector<uint64_t>& counts) {
    vector<Node> nodes;
    nodes.reserve(131071);
    priority_queue<pair<uint64_t, int>, vector<pair<uint64_t, int>>, greater<pair<uint64_t, int>>> heap;
    for (int i = 0; i < 65536; i++) {
        if (counts[i]) {
            nodes.push_back({counts[i], -1, -1, -1, i});
            heap.push({counts[i], (int)nodes.size() - 1});
        }
    }
    vector<uint8_t> lengths(65536, 0);
    if (heap.empty()) return lengths;
    if (heap.size() == 1) {
        lengths[nodes[heap.top().second].symbol] = 1;
        return lengths;
    }
    while (heap.size() > 1) {
        auto a = heap.top(); heap.pop();
        auto b = heap.top(); heap.pop();
        int ai = a.second, bi = b.second;
        nodes.push_back({a.first + b.first, -1, ai, bi, -1});
        int pi = (int)nodes.size() - 1;
        nodes[ai].parent = pi;
        nodes[bi].parent = pi;
        heap.push({a.first + b.first, pi});
    }
    for (int i = 0; i < (int)nodes.size(); i++) {
        if (nodes[i].symbol >= 0) {
            int len = 0;
            for (int p = i; nodes[p].parent >= 0; p = nodes[p].parent) len++;
            if (len <= 0 || len > 56) throw runtime_error("unsupported Huffman code length");
            lengths[nodes[i].symbol] = (uint8_t)len;
        }
    }
    return lengths;
}

static void canonical_codes(const vector<uint8_t>& lengths, vector<uint64_t>& codes) {
    vector<pair<int, int>> used;
    for (int i = 0; i < 65536; i++) if (lengths[i]) used.push_back({lengths[i], i});
    sort(used.begin(), used.end());
    codes.assign(65536, 0);
    uint64_t code = 0;
    int prev_len = 0;
    for (auto [len, sym] : used) {
        code <<= (len - prev_len);
        codes[sym] = code;
        code++;
        prev_len = len;
    }
}

int main(int argc, char** argv) {
    if (argc != 5) {
        cerr << "usage: huffman_block_codec encode input.u16 output.qh6 equal_block_symbols\n";
        return 2;
    }
    string mode = argv[1];
    if (mode != "encode") return 2;
    const char* input_path = argv[2];
    const char* output_path = argv[3];
    uint64_t block_symbols = strtoull(argv[4], nullptr, 10);
    ifstream in(input_path, ios::binary);
    if (!in) throw runtime_error("cannot open input");
    in.seekg(0, ios::end);
    uint64_t bytes = in.tellg();
    in.seekg(0, ios::beg);
    if (bytes % 2) throw runtime_error("odd input byte count");
    uint64_t count = bytes / 2;
    if (block_symbols == 0 || count % block_symbols) throw runtime_error("input is not divisible into equal blocks");
    uint64_t nblocks = count / block_symbols;
    vector<uint16_t> vals(count);
    in.read((char*)vals.data(), bytes);
    if ((uint64_t)in.gcount() != bytes) throw runtime_error("short input");
    vector<uint64_t> counts(65536, 0);
    for (uint16_t v : vals) counts[v]++;
    vector<uint8_t> lengths = build_lengths(counts);
    vector<uint64_t> codes;
    canonical_codes(lengths, codes);

    vector<uint8_t> payload;
    payload.reserve(bytes / 2 + 1024);
    vector<uint64_t> bit_offsets(nblocks);
    uint64_t bitbuf = 0;
    int bitcount = 0;
    uint64_t total_bits = 0;
    for (uint64_t i = 0; i < count; i++) {
        if (i % block_symbols == 0) bit_offsets[i / block_symbols] = total_bits;
        uint16_t sym = vals[i];
        int len = lengths[sym];
        if (!len) throw runtime_error("zero-length symbol");
        bitbuf = (bitbuf << len) | codes[sym];
        bitcount += len;
        total_bits += len;
        while (bitcount >= 8) {
            int shift = bitcount - 8;
            payload.push_back((uint8_t)((bitbuf >> shift) & 0xff));
            bitbuf &= ((1ULL << shift) - 1ULL);
            bitcount -= 8;
        }
    }
    uint8_t padding = 0;
    if (bitcount) {
        padding = (uint8_t)(8 - bitcount);
        payload.push_back((uint8_t)(bitbuf << padding));
        total_bits += padding;
    }

    ofstream out(output_path, ios::binary);
    if (!out) throw runtime_error("cannot open output");
    char magic[8] = {'Q','H','U','F','B','L','6','\0'};
    out.write(magic, 8);
    uint64_t header_vals[5] = {count, block_symbols, nblocks, (uint64_t)padding, (uint64_t)payload.size()};
    out.write((char*)header_vals, sizeof(header_vals));
    uint32_t used_count = 0;
    for (uint8_t len : lengths) if (len) used_count++;
    out.write((char*)&used_count, sizeof(used_count));
    for (int sym = 0; sym < 65536; sym++) {
        if (lengths[sym]) {
            uint16_t s16 = (uint16_t)sym;
            out.write((char*)&s16, sizeof(s16));
            out.write((char*)&lengths[sym], 1);
        }
    }
    out.write((char*)bit_offsets.data(), bit_offsets.size() * sizeof(uint64_t));
    out.write((char*)payload.data(), payload.size());
    out.flush();
    if (!out.good()) throw runtime_error("failed to write complete Huffman stream");
    uint64_t table_bytes = sizeof(used_count) + (uint64_t)used_count * 3;
    uint64_t total = 8 + sizeof(header_vals) + table_bytes + bit_offsets.size() * sizeof(uint64_t) + payload.size();
    cout << total << " " << payload.size() << " " << nblocks << "\n";
    return 0;
}
