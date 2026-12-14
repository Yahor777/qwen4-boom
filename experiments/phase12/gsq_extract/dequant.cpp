// dequantize raw ggml quantized blocks to fp32 using ggml type traits
// usage: dequant <type_enum> <n_elements> <in.qraw> <out.f32raw>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "ggml.h"

int main(int argc, char** argv) {
    if (argc != 5) { fprintf(stderr, "usage: dequant type n_el in out\n"); return 2; }
    int type_i = atoi(argv[1]);
    int64_t n_el = atoll(argv[2]);
    const char* fin = argv[3];
    const char* fout = argv[4];
    const ggml_type_traits* tr = ggml_get_type_traits((enum ggml_type) type_i);
    if (!tr || !tr->is_quantized || !tr->to_float) { fprintf(stderr, "bad type\n"); return 2; }
    int64_t bs = tr->blck_size;
    size_t tsz = tr->type_size;
    if (n_el % bs) { fprintf(stderr, "n_el not multiple of block\n"); return 2; }
    size_t n_bytes = (size_t)(n_el / bs) * tsz;
    FILE* f = fopen(fin, "rb");
    if (!f) { fprintf(stderr, "open in fail\n"); return 2; }
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if ((size_t)fsz != n_bytes) { fprintf(stderr, "size mismatch: file %ld expected %zu\n", fsz, n_bytes); return 3; }
    std::vector<uint8_t> buf(n_bytes);
    if (fread(buf.data(), 1, n_bytes, f) != n_bytes) { fprintf(stderr, "read fail\n"); return 2; }
    fclose(f);
    std::vector<float> out(n_el);
    tr->to_float(buf.data(), out.data(), n_el);
    FILE* g = fopen(fout, "wb");
    if (!g) { fprintf(stderr, "open out fail\n"); return 2; }
    if (fwrite(out.data(), 4, n_el, g) != (size_t)n_el) { fprintf(stderr, "write fail (disk full?)\n"); fclose(g); return 4; }
    if (fclose(g) != 0) { fprintf(stderr, "close fail\n"); return 4; }
    printf("ok %s: %zu bytes -> %lld floats (type_size %zu, block %ld)\n", fin, n_bytes, (long long)n_el, tsz, (long)bs);
    return 0;
}
