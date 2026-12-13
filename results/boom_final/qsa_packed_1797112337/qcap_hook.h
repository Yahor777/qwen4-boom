// extracted qcap capture hook - shared by perplexity patch and decode-capture tool
#pragma once
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
#include <mutex>
#include <fstream>
#include <cmath>
#include "ggml.h"
#include "ggml-backend.h"

// Binary tensor capture hook for local quantization/adaptation experiments.
// Format per record: fixed header, tensor name, then contiguous fp32 payload in ne0-fastest order.
struct qcap_header {
    char     magic[8];
    uint32_t name_len;
    uint32_t elem_type;
    uint32_t ndim;
    uint32_t flags;
    int64_t  ne[4];
    int64_t  nb[4];
    uint64_t payload_bytes;
};

struct qcap_state {
    bool enabled = false;
    std::string dir;
    std::vector<std::string> names;
    uint64_t records = 0;
    uint64_t max_records = 10000;
    std::mutex mu;
};

static qcap_state & qcap_get_state() {
    static qcap_state state;
    static bool init = false;
    if (!init) {
        init = true;
        const char * dir = getenv("QWEN_CAPTURE_DIR");
        if (dir != nullptr && dir[0] != '\0') {
            state.enabled = true;
            state.dir = dir;
            const char * names = getenv("QWEN_CAPTURE_NAMES");
            std::string list = names != nullptr && names[0] != '\0' ? names :
                "result_norm,ple_embd,ple_gate,ple_gated_value,ple_conv_out,h_nextn";
            size_t pos = 0;
            while (pos <= list.size()) {
                size_t comma = list.find(',', pos);
                std::string item = list.substr(pos, comma == std::string::npos ? comma : comma - pos);
                if (!item.empty()) {
                    state.names.push_back(item);
                }
                if (comma == std::string::npos) {
                    break;
                }
                pos = comma + 1;
            }
            const char * max_records = getenv("QWEN_CAPTURE_MAX_RECORDS");
            if (max_records != nullptr) {
                state.max_records = strtoull(max_records, nullptr, 10);
            }
            fprintf(stderr, "qcap: capturing to %s names=%s max_records=%llu\n",
                    state.dir.c_str(), list.c_str(), (unsigned long long) state.max_records);
        }
    }
    return state;
}

static bool qcap_name_selected(const qcap_state & state, const char * name) {
    if (name == nullptr) {
        return false;
    }
    std::string base(name);
    const size_t dash = base.rfind('-');
    if (dash != std::string::npos) {
        const char * tail = base.c_str() + dash + 1;
        bool numeric = tail[0] != '\0';
        for (const char * p = tail; *p != '\0'; ++p) {
            numeric = numeric && *p >= '0' && *p <= '9';
        }
        if (numeric) {
            base.resize(dash);
        }
    }
    for (const auto & item : state.names) {
        if (base == item || name == item) {
            return true;
        }
    }
    return false;
}

static std::string qcap_filename(std::string name) {
    for (auto & c : name) {
        if (!(c >= 'a' && c <= 'z') && !(c >= 'A' && c <= 'Z') && !(c >= '0' && c <= '9') && c != '_' && c != '-' && c != '.') {
            c = '_';
        }
    }
    return name + ".qcap";
}

static bool qcap_write_tensor(struct ggml_tensor * t) {
    qcap_state & state = qcap_get_state();
    if (!state.enabled || t == nullptr || t->name == nullptr) {
        return true;
    }

    std::vector<float> out;
    {
        std::lock_guard<std::mutex> lock(state.mu);
        if (state.records >= state.max_records) {
            return true;
        }
        state.records++;
    }

    const int64_t n0 = t->ne[0];
    const int64_t n1 = t->ne[1];
    const int64_t n2 = t->ne[2];
    const int64_t n3 = t->ne[3];
    const uint64_t nvals = (uint64_t) n0*n1*n2*n3;
    out.resize(nvals);

    std::vector<char> remote;
    const char * base = (const char *) t->data;
    if (!ggml_backend_buffer_is_host(t->buffer)) {
        remote.resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t, remote.data(), 0, ggml_nbytes(t));
        base = remote.data();
    }

    for (int64_t i3 = 0; i3 < n3; ++i3) {
        for (int64_t i2 = 0; i2 < n2; ++i2) {
            for (int64_t i1 = 0; i1 < n1; ++i1) {
                for (int64_t i0 = 0; i0 < n0; ++i0) {
                    const char * p = base + i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3];
                    float v = 0.0f;
                    if (t->type == GGML_TYPE_F32) {
                        v = *(const float *) p;
                    } else if (t->type == GGML_TYPE_F16) {
                        v = ggml_fp16_to_fp32(*(const ggml_fp16_t *) p);
                    } else if (t->type == GGML_TYPE_BF16) {
                        v = ggml_bf16_to_fp32(*(const ggml_bf16_t *) p);
                    } else if (t->type == GGML_TYPE_I32) {
                        v = (float) *(const int32_t *) p;
                    }
                    out[(size_t) i0 + (size_t) i1*n0 + (size_t) i2*n0*n1 + (size_t) i3*n0*n1*n2] = v;
                }
            }
        }
    }

    qcap_header h{};
    memcpy(h.magic, "QCAP0001", 8);
    h.name_len = (uint32_t) strlen(t->name);
    h.elem_type = (uint32_t) t->type;
    h.ndim = 4;
    h.flags = 1; // payload converted to fp32
    for (int i = 0; i < 4; ++i) {
        h.ne[i] = t->ne[i];
        h.nb[i] = t->nb[i];
    }
    h.payload_bytes = (uint64_t) out.size()*sizeof(float);

    const std::string path = state.dir + "/" + qcap_filename(t->name);
    FILE * f = fopen(path.c_str(), "ab");
    if (f == nullptr) {
        fprintf(stderr, "qcap: failed to open %s\n", path.c_str());
        return true;
    }
    fwrite(&h, 1, sizeof(h), f);
    fwrite(t->name, 1, h.name_len, f);
    if (!out.empty()) {
        fwrite(out.data(), sizeof(float), out.size(), f);
    }
    fclose(f);
    return true;
}


// Low-rank tanh adapter injection for local functional-correction experiments.
// Binary format: magic QADP0001, target length/input/hidden/output/flags/scale,
// target bytes, then fp32 x_mean, x_std, b1, b2, row-major W1 [hidden,input],
// row-major W2 [output,hidden].
struct qadp_state {
    bool enabled = false;
    bool loaded = false;
    std::string path;
    std::string target;
    uint32_t input_dim = 0;
    uint32_t hidden_dim = 0;
    uint32_t output_dim = 0;
    uint32_t flags = 0;
    float scale = 1.0f;
    std::vector<float> x_mean;
    std::vector<float> x_std;
    std::vector<float> b1;
    std::vector<float> b2;
    std::vector<float> w1;
    std::vector<float> w2;
    uint64_t applied = 0;
    uint64_t skipped_nonhost = 0;
    uint64_t skipped_shape = 0;
};

static bool qadp_read(FILE * f, void * dst, size_t bytes) {
    return fread(dst, 1, bytes, f) == bytes;
}

static qadp_state & qadp_get_state() {
    static qadp_state state;
    if (state.loaded) {
        return state;
    }
    state.loaded = true;
    const char * path = getenv("QWEN_ADAPTER_FILE");
    if (path == nullptr || path[0] == '\0') {
        return state;
    }
    FILE * f = fopen(path, "rb");
    if (f == nullptr) {
        fprintf(stderr, "qadp: failed to open %s\n", path);
        return state;
    }
    char magic[8] = {};
    uint32_t target_len = 0;
    if (!qadp_read(f, magic, 8) || memcmp(magic, "QADP0001", 8) != 0 ||
        !qadp_read(f, &target_len, 4) || !qadp_read(f, &state.input_dim, 4) ||
        !qadp_read(f, &state.hidden_dim, 4) || !qadp_read(f, &state.output_dim, 4) ||
        !qadp_read(f, &state.flags, 4) || !qadp_read(f, &state.scale, 4)) {
        fprintf(stderr, "qadp: truncated header in %s\n", path);
        fclose(f);
        return state;
    }
    std::vector<char> target(target_len + 1, 0);
    if (!qadp_read(f, target.data(), target_len)) {
        fprintf(stderr, "qadp: truncated target in %s\n", path);
        fclose(f);
        return state;
    }
    state.target = target.data();
    const size_t nmean = state.input_dim;
    const size_t n1 = state.hidden_dim;
    const size_t nout = state.output_dim;
    state.x_mean.resize(nmean);
    state.x_std.resize(nmean);
    state.b1.resize(n1);
    state.b2.resize(nout);
    state.w1.resize(n1*nmean);
    state.w2.resize(nout*n1);
    const bool ok =
        qadp_read(f, state.x_mean.data(), nmean*sizeof(float)) &&
        qadp_read(f, state.x_std.data(), nmean*sizeof(float)) &&
        qadp_read(f, state.b1.data(), n1*sizeof(float)) &&
        qadp_read(f, state.b2.data(), nout*sizeof(float)) &&
        qadp_read(f, state.w1.data(), n1*nmean*sizeof(float)) &&
        qadp_read(f, state.w2.data(), nout*n1*sizeof(float));
    fclose(f);
    if (!ok) {
        fprintf(stderr, "qadp: truncated weights in %s\n", path);
        return state;
    }
    state.enabled = true;
    state.path = path;
    fprintf(stderr, "qadp: loaded %s target=%s input=%u hidden=%u output=%u scale=%g\n",
            path, state.target.c_str(), state.input_dim, state.hidden_dim, state.output_dim, state.scale);
    return state;
}

static bool qadp_matches(const qadp_state & state, const char * name) {
    return state.enabled && name != nullptr && state.target == name;
}

static float qadp_read_scalar(const char * base, const ggml_tensor * t, int64_t i0, int64_t i1, int64_t i2, int64_t i3) {
    const char * p = base + i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3];
    if (t->type == GGML_TYPE_F32) {
        return *(const float *) p;
    }
    if (t->type == GGML_TYPE_F16) {
        return ggml_fp16_to_fp32(*(const ggml_fp16_t *) p);
    }
    if (t->type == GGML_TYPE_BF16) {
        return ggml_bf16_to_fp32(*(const ggml_bf16_t *) p);
    }
    return 0.0f;
}

static void qadp_write_scalar(char * base, const ggml_tensor * t, int64_t i0, int64_t i1, int64_t i2, int64_t i3, float v) {
    char * p = base + i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3];
    if (t->type == GGML_TYPE_F32) {
        *(float *) p = v;
    } else if (t->type == GGML_TYPE_F16) {
        *(ggml_fp16_t *) p = ggml_fp32_to_fp16(v);
    } else if (t->type == GGML_TYPE_BF16) {
        *(ggml_bf16_t *) p = ggml_fp32_to_bf16(v);
    }
}

static bool qadp_apply(struct ggml_tensor * t) {
    qadp_state & state = qadp_get_state();
    if (!state.enabled || t == nullptr) {
        return true;
    }
    if (!ggml_backend_buffer_is_host(t->buffer)) {
        state.skipped_nonhost++;
        return true;
    }
    const int64_t n0 = t->ne[0];
    const int64_t n1 = t->ne[1];
    const int64_t n2 = t->ne[2];
    const int64_t n3 = t->ne[3];
    if (n0 != (int64_t) state.input_dim || n0 != (int64_t) state.output_dim || n2 != 1 || n3 != 1) {
        state.skipped_shape++;
        return true;
    }
    char * base = (char *) t->data;
    std::vector<float> x(state.input_dim);
    std::vector<float> z(state.hidden_dim);
    std::vector<float> delta(state.output_dim);
    for (int64_t j = 0; j < n1; ++j) {
        for (int64_t i = 0; i < n0; ++i) {
            x[i] = qadp_read_scalar(base, t, i, j, 0, 0);
        }
        for (uint32_t h = 0; h < state.hidden_dim; ++h) {
            double acc = state.b1[h];
            const float * w = state.w1.data() + size_t(h)*state.input_dim;
            for (uint32_t i = 0; i < state.input_dim; ++i) {
                const float xs = (x[i] - state.x_mean[i]) / state.x_std[i];
                acc += (double) w[i]*xs;
            }
            z[h] = tanhf((float) acc);
        }
        for (uint32_t o = 0; o < state.output_dim; ++o) {
            double acc = state.b2[o];
            const float * w = state.w2.data() + size_t(o)*state.hidden_dim;
            for (uint32_t h = 0; h < state.hidden_dim; ++h) {
                acc += (double) w[h]*z[h];
            }
            delta[o] = (float) acc*state.scale;
        }
        for (int64_t i = 0; i < n0; ++i) {
            qadp_write_scalar(base, t, i, j, 0, 0, x[i] + delta[i]);
        }
    }
    state.applied++;
    return true;
}

static bool qcap_eval_hook(struct ggml_tensor * t, bool ask, void * user_data) {
    (void) user_data;
    qcap_state & capture = qcap_get_state();
    qadp_state & adapter = qadp_get_state();
    const bool want_capture = capture.enabled && t != nullptr && qcap_name_selected(capture, t->name);
    const bool want_adapter = t != nullptr && qadp_matches(adapter, t->name);
    if (!want_capture && !want_adapter) {
        return false;
    }
    if (ask) {
        return true;
    }
    if (want_adapter) {
        qadp_apply(t);
    }
    if (want_capture) {
        return qcap_write_tensor(t);
    }
    return true;
}
