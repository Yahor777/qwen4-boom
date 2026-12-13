// One document per unchunked batch. No model/source modifications.
// Record the final routed branch and the complete next-token distributions.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>

using std::string;
using RowBuffer = std::vector<float>;
namespace fs = std::filesystem;

static void check(bool ok, const string &why) {
    if (!ok) throw std::runtime_error(why);
}

struct Probe {
    int count;
    std::map<string, RowBuffer> data;
    // Packed int4 low nibble first, FP16 scale for each 64 values.
    std::vector<uint8_t> code;
    std::vector<ggml_fp16_t> scales;

    void load(const string &path) {
        std::ifstream in(path, std::ios::binary);
        code.resize(256 * 1024);
        scales.resize(256 * 32);
        check(fs::file_size(path) == code.size() + 2 * scales.size(), "packed length");
        in.read((char *)code.data(), code.size());
        in.read((char *)scales.data(), 2 * scales.size());
        check(in.good(), "short read");
    }

    void replace(RowBuffer &out) {
        auto &logits = data.at("ffn_moe_logits-39");
        for (int row = 0; row < count; ++row) {
            float *scores = logits.data() + row * 256;
            int ids[256];
            for (int i = 0; i < 256; ++i) ids[i] = i;
            std::partial_sort(ids, ids+8, ids+256, [scores](int i, int j) {
                return scores[i] == scores[j] ? i < j : scores[i] > scores[j];
            });
            auto dest = out.data() + row * 2048;
            std::fill_n(dest, 2048, 0.f);
            float sum = 0.f;
            for (int j = 0; j < 8; ++j) {
                float weight = std::exp(scores[ids[j]] - scores[ids[0]]);
                sum += weight;
                for (int g = 0; g < 32; ++g) {
                    int group = ids[j] * 32 + g;
                    float scale = ggml_fp16_to_fp32(scales[group]) * weight;
                    for (int i = 0; i < 32; ++i) {
                        int b = code[group * 32 + i];
                        dest[g*64 + 2*i] += scale * ((b & 15) - 8);
                        dest[g*64 + 2*i + 1] += scale * ((b >> 4) - 8);
                    }
                }
            }
            for (int i = 0; i < 2048; ++i) dest[i] /= sum;
        }
    }
};

static bool callback(ggml_tensor *t, bool ask, void *ptr) {
    static const std::map<string,int> widths = {
        {"ffn_moe_logits-39",256}, {"ffn_moe_out-39",2048},
        {"ffn_out-39",2048}, {"hc_combine-39",8192}, {"l_last-39",8192},
        {"result_norm",2048}
    };
    string name(t->name);
    if (!widths.count(name)) return false;
    if (ask) return true;
    auto &probe = *static_cast<Probe *>(ptr);
    check(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t), name + " layout");
    check(ggml_nelements(t) == probe.count * widths.at(name), name + " row count");
    check(!probe.data.count(name), name + " duplicate");
    auto &v = probe.data[name];
    v.resize(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    if (name == "ffn_moe_out-39" && !probe.code.empty()) {
        probe.replace(v);
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    }
    return true;
}

static void save(const fs::path &path, const void *data, size_t bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(static_cast<const char *>(data), bytes);
    out.close();
    check(out.good(), "failed writing " + path.string());
}

int main(int argc, char **argv) {
    check(argc == 5 || argc == 6, "model ngl docs outdir [packed]");
    llama_backend_init();
    ggml_backend_load_all();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = std::stoi(argv[2]);
    auto *model = llama_model_load_from_file(argv[1], mp);
    check(model, "model load");
    auto *vocab = llama_model_get_vocab(model);
    check(llama_vocab_n_tokens(vocab) == 248320, "vocabulary");
    Probe probe;
    if (argc == 6) probe.load(argv[5]);
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 256;
    cp.n_threads_batch = cp.n_threads = 12;
    cp.cb_eval = callback;
    cp.cb_eval_user_data = &probe;
    auto *ctx = llama_init_from_model(model, cp);
    check(ctx, "init");
    auto *batch = llama_batch_ext_init(ctx);
    std::ifstream docs(argv[3]);
    check(docs.good(), "docs");
    string line;
    while (std::getline(docs,line)) {
        const auto split = line.find('\t');
        check(split != string::npos, "document id");
        const auto id = line.substr(0,split);
        check(id.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") == string::npos, "id");
        const auto dir = fs::path(argv[4]) / id;
        check(fs::create_directories(dir), "output exists");
        const auto text = line.substr(split+1);
        std::vector<llama_token> tokens(text.size()+16);
        int n = llama_tokenize(vocab,text.data(),text.size(),tokens.data(),tokens.size(),true,false);
        check(n > 1, "tokenization");
        n = std::min(n,128);
        probe.count = n;
        probe.data.clear();
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch_ext_clear(batch);
        for (llama_pos pos = 0; pos < n; ++pos) {
            check(llama_batch_ext_add_token(batch,0,tokens[pos]) == pos, "token");
            check(llama_batch_ext_set_pos(batch,pos,&pos), "position");
            check(llama_batch_ext_set_output_logits(batch,pos,true), "logits");
        }
        check(!llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch), "forward");
        auto *logits = llama_get_logits(ctx);
        check(logits, "logit read");
        save(dir/"logits",logits,n*248320*sizeof(float));
        for (auto &[name,values] : probe.data) {
            save(dir/name,values.data(),values.size()*sizeof(float));
            std::cerr << name << " ";
        }
        save(dir/"tokens",tokens.data(),n*sizeof(llama_token));
        std::cerr << id << " " << n << std::endl;
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
