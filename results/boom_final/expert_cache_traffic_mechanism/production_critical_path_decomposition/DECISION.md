# DECISION: exact production critical-path decomposition

Статус: **PASS для bounded diagnostic decomposition / FAIL для закрытия 100 tok/s**. Это T4/Linux/Vulkan diagnostic evidence, не RX570 proof и не owner-hardware result.

## Гипотеза

После parallel-read overlap нужно знать, что реально остаётся на critical path owner-like streaming decode: direct-I/O wait, pinned upload/sync, Vulkan kernels, CPU graph/runtime или idle gaps. Если dominant cost всё ещё expert bytes, kernel microoptimization premature; если I/O уже скрыт, следующий lever должен быть graph/kernel runtime.

Формула sensitivity только арифметическая:

\[
T_{wall}(f)=T_{measured}-(1-f)T_{exposed-read},\qquad tps(f)=N/T_{wall}(f)
\]

где `f` — hypothetical remaining fraction of expert bytes. Это не measured bandwidth и не claim, что физический SSD масштабируется линейно.

## Протокол и provenance

Модель: `/home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf`, bytes `18,795,708,096`, sha256 `803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2`.

Runtime workspace `/home/ubuntu/llama-pr65-check`, dynamic binaries:

- `llama-server` sha256 `16560d3c6c9376e211161a6fe004c90248840ac1d1307bd5039b0d5d561e2445` (small dynamic executable);
- `libllama.so.1.1.0` sha256 `08baa7a1e0c8916f48298c473cec64150b88a95802ef67558ee778812ca96cab`;
- `libggml-vulkan.so.1.1.1` sha256 `ee546a4a65a6d76cd6d700477dd2f9de969abbeecc7bdc05f22e2a438163e2b5`.

Diagnostic patches в этом artifact:

- `llama-pr65-stream-timing-nohash-v1.patch` sha256 `ab62b237dea0157b569aa1c9de2bead42dc5282eacc3f5c14d440496edb92808`; preimage `llama-moe-cache.cpp` sha256 `8834f19c1488dba5c8e55cd6077a046a2aa9091a3d9edf23e5fae83ec8bf8895`, postimage sha256 `d7bd5700a308cf389d3a5c407ad5bf53bfa3f155151713f7c9f6ab184191d392`. Патч добавляет low-perturbation timing counters и `LLAMA_BOOM_EXPERT_STREAM_STATS_NO_HASH=1`; старый FNV upload hash по умолчанию сохраняется.
- `ggml-vulkan-perf-shape-names-v1.patch` sha256 `7d32b5522c6a0ed4193c94589d3ee6d422b3ff9afe1e8b50805b58ea50098ab2`; preimage `ggml-vulkan.cpp` sha256 `b74c7a4cc6bb535c6cceb4be783aaac505c8f26b249cb7d4634162967fd413f0`, postimage sha256 `1302424d752af56f137c0280073331acc7c36b718876296622e8b5a9fb5d7301`. Патч только добавляет tensor shape в perf names для phase split prompt/decode.

Оба patch dry-run применяются к указанным preimages и воспроизводят postimage sha256.

## Точный запуск

Owner-like shape: strict affinity `taskset -c 0,1`, `--threads 2 --batch 2 --ubatch 2`, `-c 1024`, `--parallel 1`, `--cont-batching`, `-ngl all`, `--lazy-mode on`, `--load-mode dio`, `-cmoe`, `--moe-cache-cpu-share 0`, `--fit off`, `--no-warmup`. Harness включает streaming direct-I/O, fail-closed, exact Vulkan controls (`GGML_VK_BATCH_INVARIANT_MM=1`, `GGML_VK_FORCE_MUL_MAT_VEC_ID=1`, `GGML_VK_FA_FIXED_SPLIT_K=4`) и Polaris-like feature restrictions; это не делает T4 равным RX570.

Воспроизводимые команды из repo root:

```bash
results/boom_final/expert_cache_traffic_mechanism/production_critical_path_decomposition/run_critical_path_matrix.sh
results/boom_final/expert_cache_traffic_mechanism/production_critical_path_decomposition/run_prompt_subtraction_controls.sh
results/boom_final/expert_cache_traffic_mechanism/production_critical_path_decomposition/run_math48_stream_controls.sh
results/boom_final/expert_cache_traffic_mechanism/production_critical_path_decomposition/run_vulkan_profiles.sh
python3 results/boom_final/expert_cache_traffic_mechanism/production_critical_path_decomposition/summarize_critical_path_decomposition.py
python3 results/boom_final/expert_cache_traffic_mechanism/production_critical_path_decomposition/summarize_decode_subtraction.py
```

Script hashes:

- harness `run_streaming_external_mtp_probe.py` sha256 `864486a00bfbe5de14f4374900e72b45bcc06c0210043801553236723e8cc9c0`;
- matrix script `1164ca667d108aff85de8df6374cf4e92f813d5572463279345d85f8d434fbe2`;
- prompt-control script `20a95bdd8abb1e9a195a42fb104b93d8e46cad9c3a20d4989addcbea3d6a5f25`;
- math48-control script `9541e3af8d16a528810044e478dc8a8a34d9ff7473b3a671234f63040abd7a3f`;
- Vulkan profile script `e8f8088f5fffec771bd1099ec638f7b8858380028f5efe4c6c82f691f4857eaf`;
- aggregation scripts `1909ccab617c13ddcae70dc8824a39833118d9f6e30cc07f0c6882b6c8daa925`, `d02024768cb6954c70874fb170de927a7081eda97bd331dc44c2869d1981bef8`.

## Exactness controls

1. Main matrix math+code, `n_predict=48`: token arrays exact default vs parallel for cache1024 и cache3072 (`math=true`, `code=true`).
2. Process read bytes и disk read bytes identical default vs parallel for every case/cache.
3. Math-only n48 controls reproduce main-matrix math tokens exactly and process/disk bytes exactly for all four cache/cache-policy combinations.
4. n1 prompt controls produce first token `[271]`; it exactly equals the first token of the corresponding math48 control in all four combinations.
5. Vulkan-profile n32 token arrays are exact prefixes of unprofiled n48 runs and identical default vs parallel.
6. `LLAMA_BOOM_EXPERT_STREAM_STATS_NO_HASH=1` подтверждён в stats JSON: `stream_hash_enabled=false`, `stream_upload_hash_bytes=0`, FNV остаётся initial offset.

## Main request-level matrix

`math+code`, 96 accepted output tokens per arm. Здесь counters включают prompt+decode; decode-only subtraction ниже точнее для steady-state.

| arm | decode tok/s | end-to-end tok/s | wall s | process/disk MB/output | main-thread read wait ms/output | event sync ms/output | CPU util wall | GPU util avg | process VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cache1024 default | 2.975 | 2.235 | 42.948 | 220.913 | 309.34 | 6.52 | 0.251 | 23.8% | 2814 |
| cache1024 parallel | 3.806 | 2.906 | 33.030 | 220.913 | 232.79 | 12.66 | 0.281 | 30.6% | 2814 |
| cache3072 default | 5.773 | 4.028 | 23.835 | 111.091 | 161.46 | 4.90 | 0.302 | 30.9% | 4862 |
| cache3072 parallel | 6.382 | 4.612 | 20.814 | 111.091 | 126.58 | 11.38 | 0.359 | 31.8% | 4862 |

Parallel/default ratios в этой matrix: cache1024 decode `1.279x`, end-to-end `1.300x`; cache3072 decode `1.106x`, end-to-end `1.145x`.

Parallel helper mostly waits on I/O, не сжигает CPU: cache1024 helper wall `16.313 s`, CPU `0.948 s`; cache3072 helper wall `7.384 s`, CPU `0.453 s`. Thread count +1; VmHWM около `898–900 MiB` во всех arms, parallel overhead примерно `+2 MiB`.

## Decode-only subtraction controls

Для каждого arm сделаны two coherent math controls: n1 prompt-only-equivalent (`predicted_ms=0.001`, первый token from prompt logits) и math48. Разница даёт 47 incremental accepted output tokens после prompt и отменяет startup/prompt read phase. Это лучший decode-critical-path estimator в данном artifact.

| incremental decode arm | decode ms/output | wall ms/output | direct-I/O read ms/output | read share of decode | process MB/output | hit rate | upload event sync ms/output | process CPU ms/output |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cache1024 default | 313.90 | 311.46 | 222.69 | 70.9% | 161.605 | 0.6267 | 5.66 | 74.47 |
| cache1024 parallel | 251.75 | 244.30 | 148.70 | 59.1% | 161.605 | 0.6267 | 11.07 | 71.06 |
| cache3072 default | 161.96 | 158.51 | 90.71 | 56.0% | 75.089 | 0.8265 | 3.73 | 52.98 |
| cache3072 parallel | 158.18 | 155.10 | 75.46 | 47.7% | 75.089 | 0.8265 | 9.89 | 66.17 |

Decode-subtraction parallel/default ratio: cache1024 `1.247x`; cache3072 только `1.024x`. Parallel уменьшает exposed read на `73.99 ms/output` при cache1024, но только на `15.25 ms/output` при cache3072; одновременно event sync растёт примерно на `5–6 ms/output`, а process CPU при cache3072 parallel выше. Поэтому после большого cache hit-rate parallel overlap уже не является основным bottleneck lever.

## Vulkan kernel-stage decomposition

Separate perturbed profiles: cache1024, math, n32, strict same affinity/shape, `GGML_VK_PERF_LOGGER=1`, shape-enhanced diagnostic patch. Non-concurrent perf logger inserts barriers/fences; эти цифры являются diagnostic stage ranking, не unperturbed production wall. Shapes позволили split batch1 decode-like vs batch2 prompt; unknown phase после patch = `0 us`.

Parallel profile decode-like kernel time: `62.38 ms/output` (`1.996 s / 32`). Default profile similar: `63.39 ms/output`. Breakdown parallel, ms per decode-like output:

| stage | decode ms/output | prompt batch2 ms/output |
|---|---:|---:|
| routed expert gate_up+down matmul | 14.32 | 6.54 |
| elementwise/copy/runtime ops | 14.13 | 3.31 |
| attention QKV+flash attention | 8.51 | 3.79 |
| HC up/down/output path | 7.65 | 3.20 |
| attention-or-SSM output projection (same shape, неразличимы) | 4.01 | 1.79 |
| output head | 4.21 | 0.00 |
| Gated DeltaNet + conv | 3.03 | 0.11 |
| shared expert gate/up+down | 2.69 | 0.98 |
| router projection+top-k | 2.11 | 0.74 |
| PLE/indexer bf16 | 0.70 | 0.29 |
| unresolved dense + ssm_beta_alpha | 1.01 | 0.27 |

Крупнейшие elementwise/copy contributors в decode-like phase: `RMS_NORM_MUL RMS_NORM(2048,4,1,1)`, `CPY(524288,1,1,1)`, `SCALE(260,1,1,1)`, `DSV4_HC_POST`, `SILU`, `SIGMOID`, `DSV4_HC_PRE`, `SCALE(4,1,1,1)`. Это указывает на graph-fusion/copy elimination и launch-overhead reduction как реальный kernel/runtime lever после I/O, но не доказывает RX570 benefit.

Сравнение с decode-subtraction: при cache3072 parallel measured direct-I/O read `75.46 ms/output`, а diagnostic decode-like Vulkan kernel time `62.38 ms/output`. Они того же порядка; kernel/runtime больше нельзя игнорировать. При cache1024 parallel read `148.70 ms/output` всё ещё намного больше kernel time.

## Byte ledger

- Decode-subtraction process/disk bytes identical in default/parallel и exactly `161.6049566 MB/output` cache1024, `75.0894189 MB/output` cache3072.
- Logical stream-upload bytes в math48/n1 subtraction closely match process deltas: stats считают payload job bytes, while process/disk are syscall/device-attributed counters; neither is complete physical SSD proof on the owner machine.
- Main loader ledger boundary: startup direct-read request bytes `2,063,828,288`, alignment padding `389,632 B`, fallback events `0`; this ledger excludes streamed-expert runtime traffic and GGUF metadata parsing remains not fully attributed.
- Hit/miss stream counters exact-equal across default/parallel: main matrix cache1024 `21984 hits / 16180 misses`, cache3072 `29778 hits / 8386 misses`; decode incremental hit rates `0.62666` and `0.82653`.

## Hypothetical expert-byte reduction sensitivity

Arithmetic only, using decode-subtraction exposed read time; no hypothetical bandwidth is claimed as measured.

| arm | measured decode tok/s | f=0.75 | f=0.50 | f=0.25 |
|---|---:|---:|---:|---:|
| cache1024 default | 3.186 | 3.873 | 4.937 | 6.808 |
| cache1024 parallel | 3.972 | 4.660 | 5.637 | 7.131 |
| cache3072 default | 6.174 | 7.180 | 8.576 | 10.647 |
| cache3072 parallel | 6.315 | 7.178 | 8.302 | 9.844 |

Вывод: даже hypothetical 4x byte reduction не приближается к 100 tok/s в этой diagnostic environment. Полное удаление measured read wait по той же арифметике дало бы только порядка `10–14` incremental decode tok/s до kernel/runtime optimizations. Это не impossibility proof для RX570/owner hardware, но доказывает, что byte-only optimization текущего runtime недостаточна.

## Train/val/test metrics

Обучения не было: train/val/test quality metrics `N/A`. Validation здесь — exact execution controls выше. Greedy token equality PASS во всех matrix/control comparisons. Sampling/distribution preservation не тестировалась, потому что lane использует greedy exact controls.

## Decision и ranking следующего lever

**PASS для decomposition**: critical path измерен с exact token equality, byte controls и separated diagnostic kernel profile.

Production ranking после overlap:

1. **cache1024:** streamed-expert direct-I/O всё ещё primary bottleneck (`148.70 ms/output` даже с parallel). Следующий lever — byte reduction/hit-rate improvement/prefetch policy, не dense kernel microoptimization.
2. **cache3072:** I/O и kernel/runtime стали co-critical (`75.46` vs `62.38 ms/output`). После overlap следующий real production lever — graph/kernel runtime: fusion/copy/launch-overhead reduction и routed-expert matmul, параллельно с byte/cache economics. Output head (`4.21 ms/output`) не является первым кандидатом.
3. **parallel-read:** valuable at cache1024 (`1.247x` incremental decode), nearly neutral at cache3072 (`1.024x`) because less exposed read remains and sync/CPU overhead grows. Не включать silently as canonical default.

## Limitations

- T4/Linux/Vulkan diagnostic only; no RX570 inference, no owner SSD/Windows/driver evidence.
- Vulkan perf logger non-concurrent mode inserts synchronization/barriers and fences graph completion; kernel numbers are stage-ranking diagnostics, not clean unperturbed wall time.
- Main stream stats clocks are low-perturbation due no-hash mode but not zero-overhead.
- Run-to-run timing spread for identical math48 token/byte workload was `2.5–12.8%` across repeated process invocations; exact bytes/tokens were stable. Therefore ratios are mechanism evidence, not precision benchmark constants.
- Stream I/O decomposition uses subtraction of separate n1/n48 processes. Prompt/token/byte controls match exactly, but timing cancellation assumes prompt phase is unchanged; cache warm-up and host-side noise remain.
- `attention_or_ssm_output_projection` cannot be separated because `attn_output` and `ssm_out` have identical shape/type in Vulkan perf names.
- Process VRAM `4862 MiB` at cache3072 is below the corrected 6 GiB memory-size contract in this diagnostic, but full device/driver/buffer attribution and RX570 feasibility remain unproven.
- No canonical integration, no silent default enablement, no owner PC, no RX570 claim.
