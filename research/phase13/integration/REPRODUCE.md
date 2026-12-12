# Phase13 reproduce

1. Build patched runtime per `research/phase12/integration/LOCAL_TEST.md` or `build.ps1`.
2. Download compact diagnostic profile:

```powershell
powershell -ExecutionPolicy Bypass -File .\download.ps1 -Profile alpha_compact_reference_ud_iq1s_dflash2
```

3. Pack diagnostic layout and bounded custom codec slices:

```powershell
powershell -ExecutionPolicy Bypass -File .\pack.ps1 -PleMaxRows 1024 -MoeLayers 10 -MoeExperts 0,7 -MoeBits 4
```

4. Run server benchmark and exactness probe. `runtime/rc1/tools/spec_exactness_probe.py` is the strict greedy control; it returns exit 2 on FAIL.
5. Optional Linux logits batch probe after building patched llama.cpp:

```bash
g++ -O2 -std=c++17 runtime/rc1/tools/logits_batch_probe.cpp \
  -I/tmp/llama-backport-test/include -I/tmp/llama-backport-test/ggml/include \
  -L/tmp/llama-backport-build/bin -Wl,-rpath,/tmp/llama-backport-build/bin \
  -lllama -lggml -lggml-base -lggml-cpu -o /tmp/logits_batch_probe

g++ -O2 -std=c++17 runtime/rc1/tools/memory_batch_probe.cpp \
  -I/tmp/llama-backport-test/include -I/tmp/llama-backport-test/ggml/include \
  -L/tmp/llama-backport-build/bin -Wl,-rpath,/tmp/llama-backport-build/bin \
  -lllama -lggml -lggml-base -lggml-cpu -o /tmp/memory_batch_probe
```

Optional state-region analysis:

```bash
/tmp/memory_batch_probe /path/to/target-shard1.gguf 8 /tmp/memstate > /tmp/memstate.json
python3 runtime/rc1/tools/analyze_memory_batch_states.py \
  /tmp/memstate.serial.bin /tmp/memstate.batch.bin MEMORY_BATCH_REGION_ANALYSIS.json
```

Rollback-layout variant (`n_rs_seq=1`; the probe adds one single-token flush so pending width-N tokens are committed before comparison):

```bash
/tmp/memory_batch_probe /path/to/target-shard1.gguf 2 /tmp/memrs1f 1 > /tmp/memrs1f.json
python3 runtime/rc1/tools/analyze_memory_batch_states.py \
  /tmp/memrs1f.serial.bin /tmp/memrs1f.batch.bin MEMORY_BATCH_REGION_ANALYSIS_RS1_W2_FLUSH.json
```

6. Run RX570 harness locally:

```powershell
powershell -ExecutionPolicy Bypass -File .\runtime\rc1\LOCAL_KERNEL_COMPARISON_PHASE13.ps1 -SweepBatches
```

Artifacts are diagnostic. Do not call them release candidates: quality and exactness gates are not passed.
