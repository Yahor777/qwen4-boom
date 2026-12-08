# Agent 4: baseline runtime profile

## Scope

Это фактические measurements локального CUDA `llama-cli` на Tesla T4. Это **не** bandwidth-only estimates и **не** RX570/Polaris measurements. Reference model — IQ3_XXS core GGUF + BF16 PLE shard, то есть quantized surrogate, а не original BF16 checkpoint.

Общие параметры:

- binary: `/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-cli`;
- core model: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`;
- `-ngl 99`, `--no-warmup`, `--temp 0`, single-turn generation;
- host RAM RSS не является target RAM footprint;
- `process_read_bytes_delta` — только observable `/proc/pid/io` read bytes, не complete mmap traffic.

## Results

| run | prompt/context | wall s | process read bytes delta | max RSS | max GPU memory | measured speed in runtime log |
|---|---:|---:|---:|---:|---:|---|
| short cold | 128-token prompt, `-c 512`, 32 generated | 33.840 | 15.592 GB | 14.847 GiB | 2.492 GiB | prompt 10.5 tok/s; generation 6.0 tok/s |
| short warm | same, page cache warm | 9.498 | 0 bytes observed | 14.840 GiB | 2.492 GiB | prompt 18.4 tok/s; generation 6.8 tok/s |
| medium warm | 1024-token prompt, `-c 1536`, 32 generated | 65.527 | 56.26 MB observed | 14.847 GiB | 2.518 GiB | prompt 18.4 tok/s; generation 6.8 tok/s |

Interpretation:

1. Cold-start wall time dominated by loading/mapping a 15.5 GB core model; observed read bytes 15.592 GB confirms cold storage traffic.
2. Warm `/proc/pid/io` read bytes are near zero and therefore cannot be used as actual memory traffic. The runtime still pays memory/cache/bandwidth costs invisible to this counter.
3. Decode throughput about 6–7 tok/s on T4/CUDA under these exact runtime parameters. This is measured local research-runtime evidence, not a target-hardware projection.
4. RSS near 15 GiB reflects research process mappings/staging and does not meet target RAM <=2 GiB.
5. Medium-context run used a distinct exact-token 1024-token prompt. Similar visible prompt text is expected because both exact prompts begin from the same WikiText-derived source prefix.

Raw data: `results/parallel/agent4/baseline_*.json` and corresponding `.log` files.
