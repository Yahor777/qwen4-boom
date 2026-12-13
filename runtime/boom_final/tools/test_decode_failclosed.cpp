#include "llama.h"
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>

int main(int argc,char**argv) {
    if (argc != 2 && argc != 3) {
        std::cerr << "usage: test_decode_failclosed MODEL [N_INPUT_TOKENS]\n";
        return 2;
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_DIRECT_IO;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    mp.n_gpu_layers = -1;
    mp.load_mtp = false;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
    if (!model) {
        std::cerr << "{\"result\":\"model_load_failed\"}\n";
        return 2;
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    int n_input = 4;
    if (argc == 3) {
        n_input = std::atoi(argv[2]);
        if (n_input < 1 || n_input > 256) {
            std::cerr << "{\"result\":\"invalid_input_length\"}\n";
            return 2;
        }
    }
    cp.n_batch = n_input > 8 ? n_input : 8;
    cp.n_ubatch = 8;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.moe_cache_size = 1024ull*1024ull*1024ull;
    cp.moe_cache_cpu_share = 0.0f;
    std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);
    if (!ctx) {
        std::cerr << "{\"result\":\"context_init_failed\"}\n";
        return 2;
    }
    std::unique_ptr<llama_batch_ext,decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx.get()),llama_batch_ext_free);
    if (!batch) {
        std::cerr << "{\"result\":\"batch_init_failed\"}\n";
        return 2;
    }
    const int pattern[] = {17,10,17,28};
    for (int i = 0; i < n_input; ++i) {
        const int n = llama_batch_ext_add_token(batch.get(),0,pattern[i%4]);
        llama_pos pos = i;
        if (n != i || !llama_batch_ext_set_pos(batch.get(),n,&pos) || !llama_batch_ext_set_output_logits(batch.get(),n,i == n_input - 1)) {
            std::cerr << "{\"result\":\"batch_construct_failed\"}\n";
            return 2;
        }
    }
    const int first = llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch.get());
    const int second = llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch.get());
    std::cout << "{\"first_decode_rc\":" << first << ",\"second_decode_rc\":" << second
              << ",\"input_tokens\":" << n_input
              << ",\"failclosed\":" << ((first == -4 && second == -4) ? "true" : "false") << "}\n";
    return first == -4 && second == -4 ? 0 : 1;
}
