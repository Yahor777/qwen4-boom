// quantize fp32 raw -> ggml low-bit type via production ggml_quantize_chunk.
// usage: quant <type_enum> <n_per_row> <n_rows> <in.f32raw> <out.qraw> [imatrix.f32raw]
// imatrix: fp32 per-input-channel importance (n_per_row floats), passed to ggml_quantize_chunk.
// naive (no imatrix) — lower bound vs GSQ-RCO/importance-aware production quantization.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "ggml.h"

int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: quant <type> <n_per_row> <n_rows> <in> <out> [imatrix]\n"); return 1; }
    int type = atoi(argv[1]);
    int64_t n_per_row = atoll(argv[2]);
    int64_t nrows = atoll(argv[3]);
    const char* fin = argv[4];
    const char* fout = argv[5];
    if (ggml_quantize_requires_imatrix((enum ggml_type)type)) {
        fprintf(stderr, "type %d requires imatrix; naive quantization not meaningful\n", type);
        // proceed anyway: chunk accepts null imatrix for some, but warn loudly
    }
    const struct ggml_type_traits* tr = ggml_get_type_traits((enum ggml_type)type);
    if (!tr) { fprintf(stderr, "unknown type\n"); return 2; }
    int64_t n_el = n_per_row * nrows;
    if (n_per_row % tr->blck_size) { fprintf(stderr, "row not divisible by block %lld\n", (long long)tr->blck_size); return 3; }
    int64_t n_bytes = (n_el / tr->blck_size) * tr->type_size;
    std::vector<float> in(n_el);
    FILE* f = fopen(fin, "rb");
    if (!f) { fprintf(stderr, "open in fail\n"); return 2; }
    if (fread(in.data(), 4, n_el, f) != (size_t)n_el) { fprintf(stderr, "read fail\n"); fclose(f); return 4; }
    fclose(f);
    std::vector<unsigned char> out(n_bytes + 4096);
    std::vector<float> imat;
    const float* imat_ptr = nullptr;
    if (argc > 6) {
        imat.resize(n_per_row);
        FILE* fi = fopen(argv[6], "rb");
        if (!fi) { fprintf(stderr, "open imatrix fail\n"); return 2; }
        if (fread(imat.data(), 4, n_per_row, fi) != (size_t)n_per_row) { fprintf(stderr, "imatrix read fail\n"); fclose(fi); return 4; }
        fclose(fi);
        imat_ptr = imat.data();
    }
    size_t written = ggml_quantize_chunk((enum ggml_type)type, in.data(), out.data(), 0, nrows, n_per_row, imat_ptr);
    if ((int64_t)written != n_bytes) { fprintf(stderr, "size mismatch wrote %zu expected %lld\n", written, (long long)n_bytes); }
    FILE* g = fopen(fout, "wb");
    if (!g) { fprintf(stderr, "open out fail\n"); return 2; }
    if (fwrite(out.data(), 1, written, g) != written) { fprintf(stderr, "write fail\n"); fclose(g); return 4; }
    if (fclose(g) != 0) { fprintf(stderr, "close fail\n"); return 4; }
    printf("ok %s: %lld floats -> %zu bytes\n", fout, (long long)n_el, written);
    ggml_quantize_free();
    return 0;
}
