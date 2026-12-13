# Astra reproducibility · 2026-12-13

**NO_RELEASE_GO**. Run verification from this directory with Python 3.10+.

~~~bash
sha256sum -c SHA256SUMS
python3 verify.py
~~~

## Inputs and environment

Use a new working directory outside the repository. The original VM scratch root was /home/ubuntu/repos/astra. No external scripts are required for the model. The only external model weights needed for the primary run are the two files in BEST_RUNNABLE_MANIFEST.json. Their SHA-256 values match both the LFS metadata and the local bytes. Use existing copies where available. The optional comparison uses the two assembled release assets from boom-final-20261212-c. Download with the repository download.ps1 into a separate folder, then link the language file as hybrid.gguf and keep the original Q8 projector name. Verify both against the fallback section. No BF16 model is required or evaluated.

Linux x86-64, Xeon Platinum 8259CL, 32 vCPU, Tesla T4, driver 580.196.07, GCC 11.4, CMake 3.31.6, CUDA toolkit 12.8.93, Python 3.10.12, numpy 2.2.6, torch 2.7.1+cu128, psutil 7.2.2, requests 2.34.2, Pillow 11.3.0, gguf-py from the pinned checkout. Provide a normal CUDA toolchain on PATH and its libraries on the runtime search path. Our local CUDA lib directory was /home/ubuntu/repos/astra/cuda/lib. Use free port 19056 on loopback, reserve at least 8 GiB available RAM and 40 GiB free disk throughout. Start the large probes only with at least 80 GiB available RAM. Allow additional disk for captures, build, models and fixture. Use fresh output directories for reruns.

~~~bash
set -eu
repo=/home/ubuntu/repos/qwen4-boom
scripts="$repo/results/astra_one_shot_20261213"
work="$PWD"
tf=wolle-one-checkpoint-Q3_K_XL.gguf
url=https://huggingface.co/gr0010/Qwen4-35B-A3B-TableFree-GGUF/resolve/e78fb7302488b2a59c42cf4c7eb87b8208b61230
for file in "$tf" mmproj-BF16.gguf
do
    if [ ! -f "$file" ]; then
        curl -fL --retry 3 -o "$file.part" "$url/$file"
        mv "$file.part" "$file"
    fi
done
python3 "$scripts/verify.py" --weights .
git clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp.git llama
git -C llama checkout --detach 59b716523f1ba73be12a9f0f51eb4c072b7fa523
patch="$repo/runtime/boom_final/patches/llama_cpp_full_local_diff_59b7165.patch"
echo "783f5c1c6b755c6f8a3ccdfeb07497c02d198091ee2f260934b8173b9f851e71  $patch" | sha256sum -c -
git -C llama apply "$patch"
python3 - "$repo" <<'PY'
import hashlib, json, pathlib, sys
p = pathlib.Path(sys.argv[1]) / 'runtime/boom_final/patches/CANONICAL_RUNTIME_TREE_MANIFEST.json'
assert hashlib.sha256(p.read_bytes()).hexdigest() == '61844c02db89013d455b552a6d588fe095a1fccc835a69fad673821275200cc9'
for item in json.loads(p.read_bytes())['files']:
    assert hashlib.sha256((pathlib.Path('llama')/item['path']).read_bytes()).hexdigest() == item['sha256']
PY
cmake -S llama -B llama/cpu -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF
cmake --build llama/cpu -j 8 --target llama-server
cmake -S llama -B llama/gpu -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF
cmake --build llama/gpu -j 8 --target llama-server
export PYTHONPATH="$work/llama/gguf-py"
python3 "$scripts/ledger.py"
taskset -c 2,3 python3 "$scripts/bench.py" tf gpu 3 joint 2
~~~

These are equivalent build commands for a standard toolkit installation. Build parallelism and local toolchain paths may differ. Source digests, binaries and actual libraries are recorded in the manifest. The 49 entries were checked against the patched sources. Binary equality across hosts is unverified. Keep build outputs separate from the validated source for Windows.

## Measured jobs

The primary run used one server for three 32-token completions, three images, a ten-client barrier and nine short questions. It took 209.30 s including 30.04 s to readiness. HTTP times 9.6241, 9.5800, 9.5651 s include prompt processing 2270.819, 2197.074, 2218.660 ms respectively. Count only returned token IDs with matching tokens_predicted and length stop. Timing fields from the server are diagnostic. The concurrent denominator spans all ten HTTP calls including launch overhead. No speculative mode. Each client supplied a unique repeated marker. All prompts and seeds are in bench.py. The server could reuse internal state even with cache_prompt=false. Process storage reads were warm. No forced OS cache eviction. Offline use was demonstrated with local paths, --offline and loopback. No network sandbox was instrumented.

~~~bash
taskset -c 2,3 python3 "$scripts/capacity.py"
taskset -c 2,3 python3 "$scripts/bench.py" tf gpu 3 long 2
python3 "$scripts/bench.py" tf gpu 30 long
python3 "$scripts/bench.py" hy gpu 30 long
python3 "$scripts/bench.py" tf gpu 30
python3 "$scripts/bench.py" hy gpu 30
python3 "$scripts/bench.py" tf gpu 30 ten
python3 "$scripts/bench.py" tf cpu 0
python3 "$scripts/bench.py" hy cpu 0
python3 "$scripts/bench.py" tf cpu 0 ten
~~~

Each cpu_* or gpu_* JSON contains the launch command, timings, process snapshots and responses. logs.json records server log digests and selected allocation lines. Raw logs stay in scratch. Samples are lower bounds. RSS includes RssFile. Global cache overlaps and includes other processes. proc_read and proc_write are cumulative Linux storage counters, including logging where attributed. Never sum overlapping client deltas. nvidia-smi queried PID memory at roughly 0.4 s or slower alongside 50 ms nominal process polling. CPU seconds are cumulative. Direct PCIe and separate kernel times were unavailable. resources.json summarizes global one-second samples from psutil.virtual_memory, shutil.disk_usage and nvidia-smi. Jobs overlapped with compilation, verification and training. Rate ranges describe these runs only. capacity.json uses two generated tokens after a five-token prompt with the specified allocation. It measures allocation cost and a short forward pass.

## Equal-byte downstream experiment

~~~bash
python3 "$scripts/vocab_check.py"
python3 "$scripts/ple_check.py" > ple.json
python3 "$scripts/docs.py"
g++ -O3 -std=c++17 "$scripts/capture.cpp" -Illama/include -Illama/ggml/include -Lllama/cpu/bin -Wl,-rpath,"$work/llama/cpu/bin" -lllama -lggml -lggml-base -o capture
./capture "$tf" 0 all.tsv tf 2>tf.log
./capture hybrid.gguf 0 held.tsv hy 2>hy.log
OPENBLAS_NUM_THREADS=2 python3 "$scripts/orientation.py" > orientation.json
python3 "$scripts/dictionary.py" > training.log
python3 "$scripts/evaluate.py" > evaluation.log
python3 "$scripts/controls.py" > counterexamples.json
~~~

docs.py selects 28 explicit calibration lines and eight independent held documents. Whitespace including code line breaks is flattened. At most 128 token IDs per fresh document, one batch, explicit positions, full 248320-way logits. captures.json contains input and split hashes. All 36 token streams were distinct. Vocabulary fields match and held rows require identical IDs across runs. Training selects only train_ documents, 2892 rows. No claim of separation from public model pretraining. Suffix orientation and nonlinearities are checked by replaying original MoE outputs on 48 training rows. KL 0.000984 reflects approximate FP16/FP32 arithmetic. Fitting uses 160 Adam updates with 48 samples, seeds 42, 73, 111. Ridge initialization from top-eight softmax routes. Compare local MSE, frozen-grid scale optimization, straight-through KL, masked Gumbel shift KL and zero. Hard INT4 values use low nibble first with bias 8 and FP16 scales per 64. All files are 278528 bytes. training.json records hashes, 50.46 s training wall and 4153094144 bytes peak Torch allocation.

Evaluation reloads each packed dictionary, overwrites the computed MoE output at layer 39 and runs the actual remaining graph. The original experts still execute. It checks route equality and every resulting output against an independent unpack. scores.json stores run wall times, raw logit hashes, forward and reverse KL, top-1 match and NLL per document. Only 440 next-token pairs contribute. Reported PPL is exp of token-weighted NLL. paired.json averages seeds inside documents then resamples eight documents 10000 times with seed 42 and percentile intervals. Descriptive uncertainty only. No best-seed deployment selection.

## Replay and tests

~~~bash
git -C "$repo" fetch origin refs/pull/67/head
git -C "$repo" show b784a72bc2dfa3449f3f7d3f96fb2b03e70763c6:results/boom_final/qsa_packed_1797112337/production_indexer_decode_selections.jsonl > trace
python3 "$scripts/trace_audit.py" > trace93.json
~~~

Compare both 57 MB (57,000,000 B) and 57 MiB (59,768,832 B) caps. Divide each by 4,352 and round down to complete payload slots. PR67 correction v2 at d367a33f06728fd2539782593d7565a7060e4bb6 uses the latter. Check 440,898 hits and 35,262 misses there. Divide total read bytes by 93 positions. The 35,220 distinct sequence/layer/pool keys give a cold first-read bound for this layout, assuming a separate aligned 4,608-byte read on every first touch.

Linux O_DIRECT with 512-byte support is required. The trace hash is mandatory. Payload construction uses an ordinary file plus fdatasync. Read counters exclude fixture creation and negative controls. LRU keys include sequence, epoch, layer and pool. Sequence segments are disjoint. Payload slots exclude object and staging overhead. Tail remains live. The experiment supplies synthetic cache contents for real reference selections. Full prefill, append writes, layer mixing, packed selector order, physical device sectors and concurrent updates remain untested.

From repository root with the above Python dependencies, pytest, zstandard 0.23.0, tokenizers 0.21.4 and safetensors 0.5.3 installed, run

~~~bash
cd "$repo"
codec=experiments/phase6/entropy_expert_coding/huffman_block_codec
if [ ! -x "$codec" ]; then
    g++ -O3 -std=c++17 "$codec.cpp" -o "$codec"
fi
python3 -m pytest -q tests/test_astra_evidence.py tests/test_runtime_manifest_validator.py
PYTHONPATH="src:$work/testdeps:$work/llama/gguf-py" python3 -m pytest -q tests --ignore=tests/test_phase12_moe_quality.py
~~~

43 targeted passed after review. Wider run 258 passed, one failure in test_phase8_reference_correct.py:122 on a tracked 14653647-byte CHANNEL_GRAM.npz. Phase 12 requires /tmp/p12/alloc_IQ2_S.txt from the GSQ allocation and a missing build_pruned_gguf module. An earlier compatibility attempt with the historical phase 3 helper from 89ae1e24fdb01feca8223846088c1b39bb0d9090 gave 249 passes and two failures including missing prune_tensor_bytes. The helper is outside the repository. Repository-wide discovery also executes scripts needing hardcoded local model and server paths. The Windows APIs were mocked. sse.json records two live CPU smoke responses of eight tokens each, supplementary to parser tests. No Windows execution.
