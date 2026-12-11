# Phase 13 REPRODUCE

Prereqs: repo checkout, python3.10+, torch CPU, numpy; llama.cpp prebuilt libs at
/home/ubuntu/repos/llama.cpp/build-cpu/bin (build from source commit 8b8662c37 if absent);
canonical dump data/phase8_activation_dump_full; HF cache data/phase5_hf_cache.

1. Ceiling family B: `python3 experiments/phase13/cluster_delta/ceiling_test.py --max-experts 64 --layer 10` (~20s after cache warm)
2. Quant inputs+imatrix: `python3 experiments/phase13/quant_lowbit/prepare_quant_inputs.py` — writes /tmp/p13/ql_inputs
3. Build quantizer: `g++ -O2 -o experiments/phase13/quant_lowbit/quant experiments/phase13/quant_lowbit/quant.cpp -I<llama.cpp>/ggml/include -L<llama.cpp>/build-cpu/bin -lggml-base -lggml -lggml-cpu -Wl,-rpath,<llama.cpp>/build-cpu/bin`
4. Quantize+eval: see /tmp/p13quant_pipeline.sh pattern — ggml_quantize_chunk types 22/16/29/19, then run_phase12_quant_eval.py --quant-dirs name=dir
5. Frontier: run_phase12_prune_pareto.py --quant-dir <typedir> --ks ... per frontier config
6. Allocation: `python3 experiments/phase13/allocation_solver.py`
7. Recovery pilot: `python3 experiments/phase13/recovery_pilot.py` (needs handoff tar.zst, sha256 89b11be5...)
8. Packing: `python3 experiments/phase13/pack_frontier.py` — streams production GGUF ranges, writes /tmp/p13/packed_frontier

Evidence labels: quant/prune curves MEASURED; per-layer allocation for unmeasured layers PROJECTED;
uniform-stride selection UNVERIFIED; published GSQ recovery PUBLISHER.
