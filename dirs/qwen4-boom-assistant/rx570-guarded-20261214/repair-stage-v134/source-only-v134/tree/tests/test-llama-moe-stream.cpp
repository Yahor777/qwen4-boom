#include "../src/llama-mmap.h"
#include "../src/llama-model.h"

#include "ggml-backend.h"
#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

static size_t memory_total(llama_model & model) {
    size_t total = 0;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        total += size;
    }
    return total;
}


static bool proc_status_bytes(size_t & rss, size_t & vsize) {
    std::ifstream in("/proc/self/status");
    if (!in) {
        return false;
    }
    rss = 0;
    vsize = 0;
    std::string key;
    size_t value = 0;
    std::string unit;
    while (in >> key) {
        if (key == "VmRSS:" || key == "VmSize:") {
            in >> value >> unit;
            if (key == "VmRSS:") {
                rss = value*1024;
            } else {
                vsize = value*1024;
            }
        } else {
            in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
        }
    }
    return rss != 0 && vsize != 0;
}


struct smaps_file_bytes {
    size_t rss = 0;
    size_t pss = 0;
    size_t model_rss = 0;
    size_t model_pss = 0;
};

static smaps_file_bytes proc_smaps_file_bytes(const std::string & model_path) {
    smaps_file_bytes res;
    std::ifstream in("/proc/self/smaps");
    if (!in) {
        return res;
    }
    bool file_mapping = false;
    bool model_mapping = false;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line[0] >= '0' && line[0] <= '9' && line.find('-') != std::string::npos) {
            const bool has_path = line.find('/') != std::string::npos;
            file_mapping = has_path;
            model_mapping = has_path && line.find(model_path) != std::string::npos;
            continue;
        }
        if (!file_mapping) {
            continue;
        }
        size_t kb = 0;
        if (sscanf(line.c_str(), "Rss: %zu kB", &kb) == 1) {
            res.rss += kb*1024;
            if (model_mapping) {
                res.model_rss += kb*1024;
            }
        } else if (sscanf(line.c_str(), "Pss: %zu kB", &kb) == 1) {
            res.pss += kb*1024;
            if (model_mapping) {
                res.model_pss += kb*1024;
            }
        }
    }
    return res;
}

static std::string json_escape(const std::string & value) {
    std::string res;
    for (char c : value) {
        switch (c) {
            case '\\': res += "\\\\"; break;
            case '"':  res += "\\\""; break;
            case '\n': res += "\\n"; break;
            case '\r': res += "\\r"; break;
            default:   res += c;
        }
    }
    return res;
}


static void set_test_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

static void unset_test_env(const char * name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::cerr << "usage: " << argv[0] << " MODEL.gguf [OUT.json]\n";
        return 2;
    }
    const std::string path = argv[1];
    const std::string out_path = argc > 2 ? argv[2] : "";

    set_test_env("LLAMA_BOOM_IO_STAGE_BYTES", "1048576");
    set_test_env("LLAMA_BOOM_IO_FAIL_CLOSED", "1");

    llama_backend_init();

    auto load = [&](bool streamed) -> llama_model * {
        if (streamed) {
            set_test_env("LLAMA_BOOM_STREAM_EXPERTS", "1");
            set_test_env("LLAMA_BOOM_IO_LEDGER", "/tmp/test-llama-moe-stream-streamed-ledger.json");
        } else {
            unset_test_env("LLAMA_BOOM_STREAM_EXPERTS");
            set_test_env("LLAMA_BOOM_IO_LEDGER", "/tmp/test-llama-moe-stream-baseline-ledger.json");
        }
        llama_model_params params = llama_model_default_params();
        params.load_mode = LLAMA_LOAD_MODE_DIRECT_IO;
        params.progress_callback = nullptr;
        llama_model * model = llama_model_load_from_file(path.c_str(), params);
        if (model == nullptr) {
            throw std::runtime_error("failed to load model");
        }
        return model;
    };

    try {
        size_t rss0 = 0;
        size_t vm0 = 0;
        proc_status_bytes(rss0, vm0);

        llama_model * baseline = load(false);
        const size_t baseline_bytes = memory_total(*baseline);
        size_t rss_baseline = 0;
        size_t vm_baseline = 0;
        proc_status_bytes(rss_baseline, vm_baseline);
        llama_model_free(baseline);
        size_t rss_after_free = 0;
        size_t vm_after_free = 0;
        proc_status_bytes(rss_after_free, vm_after_free);

        llama_model * streamed = load(true);
        const size_t streamed_bytes = memory_total(*streamed);
        size_t rss_streamed = 0;
        size_t vm_streamed = 0;
        proc_status_bytes(rss_streamed, vm_streamed);
        const smaps_file_bytes smaps_streamed = proc_smaps_file_bytes(path);

        size_t expert_bytes = 0;
        size_t expert_count = streamed->expert_sources.size();
        for (const auto & [name, source] : streamed->expert_sources) {
            const ggml_tensor * tensor = streamed->get_tensor(name.c_str());
            if (tensor == nullptr) {
                throw std::runtime_error("missing streamed tensor metadata: " + name);
            }
            if (tensor->data != nullptr || tensor->buffer != nullptr) {
                throw std::runtime_error("streamed tensor has allocated data or a backend buffer: " + name);
            }
            if (!ggml_is_contiguous(tensor)) {
                throw std::runtime_error("streamed tensor is not contiguous: " + name);
            }
            if (source.nbytes != ggml_nbytes(tensor)) {
                throw std::runtime_error("streamed tensor byte count mismatch: " + name);
            }
            expert_bytes += source.nbytes;
        }
        if (expert_count == 0) {
            throw std::runtime_error("no streamed expert sources were registered");
        }

        const int64_t reduction = (int64_t) baseline_bytes - (int64_t) streamed_bytes;
        if (reduction < (int64_t) (expert_bytes*3/4)) {
            throw std::runtime_error("model memory reduction is too small: baseline=" + std::to_string(baseline_bytes) +
                " streamed=" + std::to_string(streamed_bytes) + " expert_bytes=" + std::to_string(expert_bytes));
        }

        const auto & first = streamed->expert_sources.begin()->second;
        const ggml_tensor * first_tensor = streamed->get_tensor(streamed->expert_sources.begin()->first.c_str());
        const size_t probe_size = first_tensor->nb[2];
        std::vector<uint8_t> expected(probe_size);
        std::vector<uint8_t> actual(probe_size);
        {
            std::ifstream input(first.path, std::ios::binary);
            if (!input) {
                throw std::runtime_error("failed to open GGUF for control read");
            }
            input.seekg((std::streamoff) first.offset);
            input.read((char *) expected.data(), (std::streamsize) probe_size);
            if (!input) {
                throw std::runtime_error("short control read");
            }
        }
        llama_file file(first.path.c_str(), "rb", true);
        if (!file.has_direct_io()) {
            throw std::runtime_error("direct I/O control file did not open unbuffered");
        }
        file.seek(first.offset, SEEK_SET);
        file.read_raw(actual.data(), actual.size());
        if (actual != expected) {
            throw std::runtime_error("direct streamed expert bytes differ from the GGUF control bytes");
        }
        const llama_file_io_stats io_stats = file.io_stats();

        if (!out_path.empty()) {
            std::ofstream out(out_path);
            out << "{\n"
                << "  \"status\": \"PASS_METADATA_ONLY_EXPERT_LOAD\",\n"
                << "  \"model\": \"" << json_escape(path) << "\",\n"
                << "  \"baseline_model_buffer_bytes\": " << baseline_bytes << ",\n"
                << "  \"streamed_model_buffer_bytes\": " << streamed_bytes << ",\n"
                << "  \"buffer_reduction_bytes\": " << reduction << ",\n"
                << "  \"expert_source_count\": " << expert_count << ",\n"
                << "  \"expert_logical_bytes\": " << expert_bytes << ",\n"
                << "  \"probe_expert_bytes\": " << probe_size << ",\n"
                << "  \"probe_direct_stage_peak_bytes\": " << io_stats.stage_allocated_peak_bytes << ",\n"
                << "  \"probe_buffered_read_bytes\": " << io_stats.buffered_read_bytes << ",\n"
                << "  \"probe_fallback_events\": " << io_stats.fallback_events << ",\n"
                << "  \"proc_rss_before_bytes\": " << rss0 << ",\n"
                << "  \"proc_rss_baseline_bytes\": " << rss_baseline << ",\n"
                << "  \"proc_rss_after_baseline_free_bytes\": " << rss_after_free << ",\n"
                << "  \"proc_rss_streamed_bytes\": " << rss_streamed << ",\n"
                << "  \"proc_rss_baseline_delta_bytes\": " << (int64_t) rss_baseline - (int64_t) rss0 << ",\n"
                << "  \"proc_rss_streamed_delta_after_free_bytes\": " << (int64_t) rss_streamed - (int64_t) rss_after_free << ",\n"
                << "  \"proc_vmsize_streamed_bytes\": " << vm_streamed << ",\n"
                << "  \"proc_file_backed_rss_streamed_bytes\": " << smaps_streamed.rss << ",\n"
                << "  \"proc_file_backed_pss_streamed_bytes\": " << smaps_streamed.pss << ",\n"
                << "  \"proc_model_file_backed_rss_streamed_bytes\": " << smaps_streamed.model_rss << ",\n"
                << "  \"proc_model_file_backed_pss_streamed_bytes\": " << smaps_streamed.model_pss << "\n"
                << "}\n";
        }

        llama_model_free(streamed);
        llama_backend_free();
        return 0;
    } catch (const std::exception & err) {
        std::cerr << "FAIL: " << err.what() << "\n";
        llama_backend_free();
        return 1;
    }
}
