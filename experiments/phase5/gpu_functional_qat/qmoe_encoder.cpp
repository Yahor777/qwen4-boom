#include <cstdint>
#include <cstddef>

extern "C" int encode_rows(
    const uint8_t* codes,
    int rows,
    int cols,
    const int32_t* trie,
    uint16_t* out,
    int32_t* lens,
    int maxout
) {
    const int root = 65536;
    int outpos = 0;
    for (int row = 0; row < rows; ++row) {
        const uint8_t* src = codes + static_cast<size_t>(row) * cols;
        int node = root;
        int written = 0;
        for (int i = 0; i < cols; i += 2) {
            int num = 3 * static_cast<int>(src[i + 1]) + static_cast<int>(src[i]);
            int next = trie[9 * node + num];
            if (next == -1) {
                if (outpos >= maxout) return -1;
                out[outpos++] = static_cast<uint16_t>(node);
                ++written;
                node = root;
                next = trie[9 * node + num];
                if (next == -1) return -2;
            }
            node = next;
        }
        if (outpos >= maxout) return -1;
        out[outpos++] = static_cast<uint16_t>(node);
        ++written;
        lens[row] = written;
    }
    return 0;
}
