#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_map>
#include <fstream>
#include <iostream>

static bool read_file(const char * path, void * dst, size_t n) {
    FILE * f = fopen(path, "rb");
    if (!f) return false;
    bool ok = fread(dst, 1, n, f) == n;
    fclose(f);
    return ok;
}
static bool write_file(const char * path, const void * src, size_t n) {
    FILE * f = fopen(path, "wb");
    if (!f) return false;
    bool ok = fwrite(src, 1, n, f) == n;
    fclose(f);
    return ok;
}
int main(int argc, char ** argv) {
    if (argc < 7) {
        fprintf(stderr, "usage: %s TYPE nrows ncols in.f32 packed.out dequant.f32 [imatrix.f32]\n", argv[0]);
        return 2;
    }
    static const std::unordered_map<std::string, ggml_type> types = {
        {"q2_K", GGML_TYPE_Q2_K}, {"q3_K", GGML_TYPE_Q3_K}, {"q4_K", GGML_TYPE_Q4_K},
        {"q5_K", GGML_TYPE_Q5_K}, {"q6_K", GGML_TYPE_Q6_K}, {"q8_0", GGML_TYPE_Q8_0},
        {"iq1_s", GGML_TYPE_IQ1_S}, {"iq2_xxs", GGML_TYPE_IQ2_XXS}, {"iq2_xs", GGML_TYPE_IQ2_XS},
        {"iq2_s", GGML_TYPE_IQ2_S}, {"iq3_xxs", GGML_TYPE_IQ3_XXS}, {"iq3_s", GGML_TYPE_IQ3_S},
        {"iq4_nl", GGML_TYPE_IQ4_NL},
    };
    auto it = types.find(argv[1]);
    if (it == types.end()) { fprintf(stderr, "unknown type %s\n", argv[1]); return 2; }
    ggml_type type = it->second;
    int64_t nr = atoll(argv[2]), nc = atoll(argv[3]), n = nr*nc;
    std::vector<float> src(n), out(n), im;
    if (!read_file(argv[4], src.data(), sizeof(float)*n)) { fprintf(stderr, "cannot read input\n"); return 2; }
    const float * imp = nullptr;
    if (argc > 7) {
        im.resize(nc);
        if (!read_file(argv[7], im.data(), sizeof(float)*nc)) { fprintf(stderr, "cannot read imatrix columns\n"); return 2; }
        imp = im.data();
    }
    size_t packed_size = ggml_row_size(type, nc) * nr;
    std::vector<unsigned char> packed(packed_size);
    size_t used = ggml_quantize_chunk(type, src.data(), packed.data(), 0, nr, nc, imp);
    if (used != packed_size) fprintf(stderr, "warning used=%zu row_size_total=%zu\n", used, packed_size);
    auto traits = ggml_get_type_traits(type);
    if (!traits || !traits->to_float) { fprintf(stderr, "no dequant traits\n"); return 2; }
    size_t row_packed = ggml_row_size(type, nc);
    for (int64_t r = 0; r < nr; ++r) {
        traits->to_float(packed.data() + r*row_packed, out.data() + r*nc, nc);
    }
    if (!write_file(argv[5], packed.data(), packed_size)) { fprintf(stderr, "cannot write packed\n"); return 2; }
    if (!write_file(argv[6], out.data(), sizeof(float)*n)) { fprintf(stderr, "cannot write dequant\n"); return 2; }
    printf("%zu\n", packed_size);
    return 0;
}
