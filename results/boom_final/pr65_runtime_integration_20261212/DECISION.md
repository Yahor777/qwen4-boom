# PR65 runtime integration: ограниченная валидация и execution cost

Дата: 2026-12-12. Worker branch: `devin/boom-worker-speed-20261212-1407`. Измерения выполнены на PR65 branch `devin/boom-final-integration-b65086` у ранее наблюдавшегося HEAD `e94793803f5dfcff4d40ce58169c380b6d827839`; к моменту handoff remote уже advanced до `4cdffc18abdf6682a3b7167993e97c1daef14f4e`. Локальный worktree: upstream llama.cpp `59b716523f1ba73be12a9f0f51eb4c072b7fa523` + PR65 diff + worker runtime deltas. Идентичный CPU_REPACK patch уже есть в текущем PR65; streamed exception propagation и test-only fault injection в `4cdffc18` отсутствуют.

## Verdict

**PASS только для ограниченного runtime-integration evidence** на exact production fallback:

- CPU/CUDA/Vulkan Linux builds с worker deltas компилируются.
- Exact production final GGUF загружается в streamed metadata-only режиме после исправления CPU_REPACK direct-I/O.
- Vulkan polarislike same-backend hostcache-vs-streamed parity: BITEXACT на frozen full-logit captures.
- CUDA same-backend hostcache-vs-streamed parity: BITEXACT по тому же protocol.
- Injected direct-I/O read failure fail-closed с exit code `-4` на Vulkan polarislike и CUDA.
- Compact QSA memory probe проходит на exact production final.
- Joint execution-cost ledger разделяет startup/prefill/decode и logical vs storage-attributed bytes на Linux/T4.

**FAIL/UNVERIFIED для final strict gates.** Это не target RX570 result и не release claim. Decode остаётся disk-bound: около 148.04 MB storage-attributed reads на accepted output token, около 347.8 MB/s decode disk read bandwidth и только 2.349 accepted output tok/s после TTFT в чистом Linux/T4 polarislike server probe. Strict target требует одновременно >=100 accepted output tok/s single request и <=100 MB/s physical SSD. 128K-1M context, ten active concurrent requests, quality/vision equivalence, Windows build execution и complete attributable RAM accounting остаются unverified.

## Flash-order breakthrough follow-up (2026-12-12 23:15 UTC)

После первого handoff root cause packed QSA mismatch локализован: это была не selection/graph integration ошибка, а numerical-order mismatch packed attention относительно CPU flash attention. Pre-fix kernel использовал другой q/k conversion, scalar dot и two-pass softmax; даже ~1e-7 per-layer differences усиливались сетью. Новый patch `llama-qsa-packed-attention-flash-order.patch` повторяет CPU flash one-chunk numerics: тот же q/k conversion, vector-dot implementation, online softmax rescaling и V accumulation.

Validated evidence:

- direct randomized packed-vs-flash attention control с sorted unique cells: `bitdiff=0/8192`, `maxabs=0` (`test_qsa_flash_compare_sorted.out`).
- exact production fallback CPU eager frozen raw capture после patch byte-identical dense capture: sha256 `74d814a4d14925ca8e549ddd5fbf537aeea394f4cf7e93112cca25dec65fe02c` для обоих.
- model-level `test-qsa-packed` на exact production fallback: OK; dense-vs-packed logits `max_abs=0`, `bitwise=248320/248320`, copy `max_abs=0`, mixed two-sequence `max_abs=0`; этот regression использует F32 K/V cache types.
- Vulkan polarislike streamed packed control: generated IDs совпадают `[20,271,17,10]`, logits численно близки (`max_abs` около 3.02e-4), но не bitwise; ожидаемое backend-numerics различие, потому что packed custom attention исполняется CPU code, а dense attention использует backend path.
- CUDA streamed control: generated prefix совпал `[20,271,40,2688]`, но full logits всё ещё семантически расходятся (`max_abs` около 4.303, position argmax mismatch); CUDA packed path нельзя считать exact.

Decision остаётся консервативным: **packed QSA default OFF** до target-backend exactness/performance validation. CPU exactness теперь доказана для bounded one-chunk/ubatch<=8 path, но это не RX570/Vulkan acceptance и не long-context tiled-FA proof. Primary evidence: `current_pr65_qsa/qsa_flashorder_validation.json`; patch sha256 `54bd20b83e91731a00b004fa93d53f6117fe83be21e5e41dc259a0f58b390f25`; combined worker patch v3 sha256 `8feda968aaa33ad155b2394a2d4e22fc66799cda40163bafb7f088368320b332`.

## Canonical PR67 compatibility и performance boundary (2026-12-12 23:40 UTC)

Integration branch advanced до `fbabdcb7c1287617b8581c9f413574fb35865425`; canonical self-contained PR67 full patch sha256 `5ee8b77628f612210f6cf1d0b09dec49765e30dda8573b557542cab5efaba8a8`. Worker patch обновлён до v4: `llama-pr67-worker-runtime-deltas-v4.patch` sha256 `ab539dde49657d6a02e059258de14b5d74fc892846fc6c185723460a43b1dd0d`. v4 добавляет к v3 explicit `LLAMA_QSA_PACKED_ENABLE` в packed benchmark/concurrent/rollback harnesses: после default-off старые tests без этого patch фактически могли прогонять packed arm как dense.

Validated на fresh CPU build canonical PR67+v4:

- patch layering: canonical full apply PASS на reconstructed pristine `59b7165`; v4 apply/reverse PASS поверх canonical;
- `test-qsa-packed`: PASS, logits `max_abs=0`, `bitwise=128/128`, copy/mixed zero;
- rollback harness: dense и packed одинаковы во всех 4 scenarios; in-coverage rollback bitwise `128/128`; cross-ubatch case fail-closed в обоих modes;
- 10 concurrent sequences x ctx2048: every decode-step parity `max_abs=0`, final logits bitwise `15360/15360`; packed prefill RSS delta ниже dense на 6,709,248 B, но packed step mean медленнее (38.52 ms против 24.40 ms, ratio 1.579);
- flash-order packed implementation significantly faster than previous two-pass/scalar packed implementation: median packed prefill примерно 1.9x быстрее на ctx2048/8192 и около 1.4x в доступном ctx32768 evidence; packed decode около 2.8x быстрее ctx2048 и 1.6x ctx8192;
- однако packed-vs-dense speed improvement **not proven**: ctx2048 packed slower, ctx8192/32768 ratios noisy/inconsistent across repetitions. No dense-crossover claim.

Decision: canonical integration correctness PASS, packed performance INCONCLUSIVE. Packed остаётся default OFF; opt-in допустим только experimental. Primary evidence: `current_pr67_qsa/pr67_canonical_validation.json`, benchmark raw JSONs и test logs в том же directory. Это cloud Xeon CPU synthetic random-weight control, не RX570 и не BF16 quality evidence.

## Актуализация по текущему PR65 `4cdffc18`

Этот раздел supersede stale e947-only части ниже там, где они расходятся. Current worktree: pinned llama.cpp `59b716523f1ba73be12a9f0f51eb4c072b7fa523` + current PR65 `4cdffc18abdf6682a3b7167993e97c1daef14f4e` + worker runtime deltas v2.

**Ограниченный PASS для dense-QSA guarded runtime path:**

- CPU/Vulkan/CUDA Linux builds current PR65+worker targets `llama-server`, `llama-completion`, `test-backend-ops`: PASS. Первый CUDA link failure был environment defect (`libcudart/libcublas` transitive library path), повторный build с `LIBRARY_PATH/LD_LIBRARY_PATH` на cu13 lib: PASS.
- q3_K MMID operator controls на current build: CPU 16/16 PASS, CUDA 13/13 PASS, Vulkan polarislike 16/16 PASS (`current_pr65_qsa/test_backend_ops_*.gz`).
- Dense-QSA same-backend hostcache-vs-streamed parity current PR65: Vulkan polarislike BITEXACT и CUDA BITEXACT. Raw generated IDs: Vulkan `[20,271,17,10]`, CUDA `[20,271,40,2688]`; chat generated `[760,1156,16561,328]` на обоих; zero mismatched full-logit rows. Evidence: `current_pr65_qsa/vulkan_dense_hostcache_streamed_summary.json`, `current_pr65_qsa/cuda_dense_hostcache_streamed_summary.json`.
- Current injected direct-I/O fault controls: Vulkan polarislike и CUDA возвращают `first_decode_rc=-4`, `second_decode_rc=-4`, harness PASS (`current_pr65_qsa/failclosed_*.out`).
- Current dense execution-cost ledger exact production fallback: PASS, content sha256 unchanged `70b58f68fcafd04315d2c9cd307c989b29f66012cbf08836ace8bac4ea190cd7`; TTFT 28.711 s, request wall 133.738 s, 256 accepted completion tokens, 1.914 accepted tok/s end-to-end и 2.437 accepted tok/s after TTFT. Decode storage-attributed reads 37,897,355,264 B = 148.04 MB/accepted token; decode disk bandwidth около 360.85 MB/s. Peak RSS 1,208,537,088 B, max process GPU memory 2,858 MiB. Evidence: `current_pr65_qsa/execution_cost_vulkan_dense_polarislike.json`. Это Linux/T4 polarislike control, не RX570.

**Pre-fix FAIL для packed QSA exactness в current PR65 (superseded by flash-order breakthrough выше):**

- Current dense CPU output byte-identical ранее validated e947 CPU baseline (`74d814a4d14925ca8e549ddd5fbf537aeea394f4cf7e93112cca25dec65fe02c`), поэтому dense regression не обнаружен.
- Current packed-default CPU output отличается от dense во всех 1,241,600 captured logits; max abs 3.59625769. Generated greedy prefix `[20,271,40,2688]` совпал случайно, но на position 6 argmax packed `198` против dense `760`; это семантическое расхождение, не noise tolerance.
- Forced-F32 cache control не устраняет mismatch: max abs 3.28994703. Следовательно, это не объясняется только quantized/F16 cache conversion.
- Найден и исправлен отдельный real defect в packed top-k heap: comparator делал root best вместо worst; direct unit до fix выбирал `[0,1,2,3,9]` вместо `[2,3,6,7,9]`, после fix PASS. Однако production packed output после heap fix bitwise unchanged, поэтому heap fix необходим для long-context selection, но не является root cause tiny/logit mismatch.
- Direct randomized packed-attention-vs-flash-attention control в shape dk/dv=128, heads=16, kv_heads=2, tokens=4, kv=256: max abs 1.1920929e-07, mean 1.41922202e-08; analytic multihead/transposed/multitoken tests PASS. В pre-fix analysis root cause ещё не был локализован; это предположение superseded flash-order breakthrough выше: production CPU mismatch объяснялся numerical implementation/order packed attention, а не selection/graph integration в tested cases.
- Вывод: packed QSA нельзя включать default. `llama-qsa-packed-default-off.patch` делает explicit opt-in через `LLAMA_QSA_PACKED_ENABLE`, а `LLAMA_QSA_PACKED_DISABLE` остаётся override. Compile PASS; reverse apply checks для individual и combined v2 patches PASS.
- Post-patch Vulkan polarislike default control без QSA env vars воспроизводит dense streamed capture byte-identically (`vulkan_finaldefault_streamed_raw.json.xz`, compare PASS против dense parity artifact), поэтому default-off behavior подтвержден на финальных binaries, а не только compile-time.

Patch hashes:

- `llama-qsa-select-topk-heap-fix.patch`: sha256 `cd0d9e2083b3157220f64a97dc8c910d615ffadf34ec182fd4e23084b841072a`.
- `llama-qsa-packed-default-off.patch`: sha256 `2c4997724ba4c57a5505bafef022bd1a9911e5e670def9bee8f5e475eaaaee65`.
- combined v2 `llama-pr65-worker-runtime-deltas-v2.patch`: sha256 `5d8b85e461c84a811826673cf2ef03be23a504ed2ba834b891df82aff83d0d0f`, 10,842 B.

Primary pre-fix machine-readable evidence: `current_pr65_qsa/qsa_packed_validation.json`; post-fix evidence: `current_pr65_qsa/qsa_flashorder_validation.json`. RX570 target recipe обновлён: acceptance configuration пока должна использовать dense guard до отдельного target-backend packed exactness PASS.

## Exact production artifact

Model: `/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf`

- bytes: 19,147,716,088
- sha256: `1eeb047f7adc29e99b0aa609996904bfe68800c837455e2fa9290c3f5c6e60e1`

## Source/binary hashes

Worker runtime patch set:

- combined worker patch `runtime/boom_final/patches/llama-pr65-worker-runtime-deltas.patch`: sha256 `618d16163afbd165bdf9038522aa183be836649f75084bfcdadafbddd3a870bf`, 5,508 B.
- CPU_REPACK full-tensor direct-I/O patch: sha256 `74820642cf8d21a6bb8dc1974829652ea59bd12ebe722aa7534acde2d56abd17`, 2,903 B.
- streamed read exception propagation patch: sha256 `c5ed4c004fc294f695e4a8cf12e91aad5d8d8d18acddd8a90ab19c03bbaa46eb`, 740 B.
- test-only injected read failure patch: sha256 `93f0d091e5dddd93a04c65bb16ab35abae520579e6c087df72c42620ec8fc903`, 1,865 B.
- full local diff `PR65 base + worker deltas`: sha256 `1acaa711d752188c18452a294545f5545aabc0786a3f5b3f372a7db5ccd37e7a`, 144,229 B, 29 files changed, 1,498 insertions, 166 deletions.

Финальные CPU library hashes после отката unsuccessful CPU-MoE-cache experiment:

- `build-cpu/bin/libllama.so.1.1.0`: sha256 `e88868b01fd8577505d48f328a987a585e239c1cb8fbd36c1c1309ed40499952`.
- `build-cpu/bin/libggml-cpu.so.1.1.1`: sha256 `d43e97330393d12e81bb272c4378bc7eb30303b841ca47a86e1ecd3be4e30470`.

Representative Vulkan artifact hashes:

- `build-vulkan/bin/llama-server`: sha256 `16560d3c6c9376e211161a6fe004c90248840ac1d1307bd5039b0d5d561e2445`.
- `build-vulkan/bin/libllama.so.1.1.0`: sha256 `02f2725135ea4aea5da315fdcd36b739e426e4e4688f396c10dcd3e63bdc6924`.
- `build-vulkan/bin/libggml-vulkan.so.1.1.1`: sha256 `39d24038b51563658ec44549fe2d9359a25981e2678b93a3c8d051341c30e86e`.

## Backend matrix

| Backend/config | Result | Evidence |
|---|---:|---|
| CPU-only build | PASS compile | `artifacts/build_cpu.log.gz` |
| CPU q3_K MMID backend ops | PASS 16/16 | `artifacts/test_backend_ops_cpu_q3k_mmid.out.gz` |
| CUDA q3_K MMID backend ops | PASS 13/13 | `artifacts/test_backend_ops_cuda_q3k_mmid.out.gz` |
| Vulkan q3_K MMID default/nodot/polarislike | PASS 16/16 each | `artifacts/test_backend_ops_vulkan_q3k_mmid_*.out.gz` |
| CPU exact-final eager generation | PASS, generated `[20,271,40,2688]` | `artifacts/cpu_eager_digest.json`, `artifacts/cpu_eager_exact_final.err.gz` |
| CPU exact-final direct-I/O streamed metadata load | PASS после CPU_REPACK fix | `artifacts/cpu_repack_positive_cpuonly.json` |
| CPU exact-final streamed MoE cache | UNSUPPORTED by design | constructor требует GPU/IGPU backend; см. ниже |
| CUDA same-backend hostcache-vs-streamed full logits | BITEXACT | `artifacts/cuda_SUMMARY.json` |
| Vulkan polarislike same-backend hostcache-vs-streamed full logits | BITEXACT | `artifacts/vulkan_polarislike_SUMMARY.json` |
| Vulkan polarislike injected read failure | PASS fail-closed, rc `-4` дважды | `artifacts/failclosed_final_vulkan_polarislike.out.gz` |
| CUDA injected read failure | PASS fail-closed, rc `-4` дважды | `artifacts/failclosed_final_cuda.out.gz` |
| Compact QSA memory probe exact final | PASS | `artifacts/qsa_memory_scaling_final.json.gz` |

Vulkan polarislike control env:

```sh
GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1
GGML_VK_DISABLE_COOPMAT=1
GGML_VK_DISABLE_COOPMAT2=1
GGML_VK_DISABLE_BFLOAT16=1
GGML_VK_DISABLE_F16=1
```

Это отключает feature paths, недоступные или небезопасные для Polaris-like execution, но не является exact RX570/gfx803 emulation. В частности, T4 subgroup size 32 отличается от GCN subgroup/wavefront size 64, а Vulkan q3_K shader selection имеет subgroup/non-subgroup variants, но не полную Polaris performance model.

## CPU_REPACK direct-I/O defect and fix

Controlled negative до исправления: exact production final CPU direct-I/O load abort в `ggml_backend_cpu_repack_buffer_set_tensor`, потому что bounded chunking вызывал partial `tensor_set`, а CPU_REPACK требует full tensor write (`offset == 0 && size == ggml_nbytes(tensor)`). Evidence: `artifacts/cpu_repack_negative.err.gz`.

Fix semantics: только для CPU non-host repack buffers, logical tensor bytes которых превышают fixed direct-I/O chunk cap, полный tensor читается bounded direct reads во временный full tensor buffer, при включённой validation проверяется complete raw tensor, затем выполняется ровно один full `ggml_backend_tensor_set`. Direct reads остаются chunked/bounded; transient additional host allocation равен largest affected tensor plus configured read stage.

Для этой модели affected q4_K `attn_qkv_gate` tensors: 30 x 14,155,776 B, total 424,673,280 B; largest single full staging tensor 14,155,776 B. Это намного ниже прежнего whole-model baseline.

Exact-final CPU-only positive control после fix:

- baseline direct-I/O model buffer: 19,136,714,080 B;
- streamed metadata-only model buffer: 5,295,510,880 B;
- metadata-only reduction: 13,841,203,200 B;
- external expert sources: 80;
- probe expert bytes: 450,560 B; probe direct stage 451,072 B;
- streamed RSS after close/free: 5,421,215,744 B;
- model file-backed RSS/PSS in probe: 0 B.

Evidence: `artifacts/cpu_repack_positive_cpuonly.json`.

## Same-backend streamed parity

Frozen full-logit capture protocol использует fixed raw prompt IDs `[17,10,17,28]`, forced suffix `[20,198,198,17]`, positions `[3,4,5,6,7]` и fixed chat prompt positions `[25,26,27,28,29]`; prompt cache/speculation/sampler influence disabled. Large raw capture JSONs не скопированы; exact digests находятся в `artifacts/raw_capture_digests.json`.

Vulkan polarislike:

- raw generated `[20,271,17,10]`;
- chat generated `[760,1156,16561,328]`;
- hostcache-vs-streamed full-logit rows mismatched: 0; verdict BITEXACT.
- representative timings/RSS: raw hostcache 30.09 s RSS 14,254,132 KiB; raw streamed 14.87 s RSS 738,612 KiB; chat hostcache 32.81 s RSS 14,254,628 KiB; chat streamed 35.99 s RSS 737,580 KiB.

CUDA:

- raw generated `[20,271,40,2688]`;
- chat generated `[760,1156,16561,328]`;
- hostcache-vs-streamed full-logit rows mismatched: 0; verdict BITEXACT.

CPU eager exact-final generated `[20,271,40,2688]`; это совпадает с CUDA raw IDs, но отличается от Vulkan polarislike raw IDs. Поэтому cross-backend exact numerical equivalence **не установлена**. Parity result означает same-backend storage-path equivalence, а не доказательство одинаковых greedy tokens на CPU/CUDA/Vulkan.

## Streamed fault-injection behavior

Test-only injection `LLAMA_BOOM_IO_TEST_FAIL_AFTER_READS` default OFF. При включении streamed expert read errors propagate as exceptions вместо abort inside cache worker, и context fail-closed.

Exact production final result:

- Vulkan polarislike: два independent runs exited `-4`; no generated output accepted as valid.
- CUDA: два independent runs exited `-4`; no generated output accepted as valid.

Evidence: `artifacts/failclosed_final_vulkan_polarislike.*`, `artifacts/failclosed_final_cuda.*`.

## Compact QSA exact-final memory probe

При context 8192, exact production final:

- RSS after model: 19,323,916,288 B;
- RSS after context: 19,694,026,752 B;
- RSS context delta: 370,110,464 B;
- memory tensor total: 254,902,272 B;
- allocated pooled QSA indexer including scratch: 5,573,120 B против raw indexer memory 20,971,520 B;
- attention K/V each: 83,886,080 B;
- recurrent state: 62,914,560 B.

Это validates compact QSA memory mechanics на small context. Это не доказывает strict <=2 GiB total RAM gate или 128K-1M context gates.

Evidence: `artifacts/qsa_memory_scaling_final.json.gz`.

## CPU MoE cache experiment negative

One-line experimental relaxation позволила MoE cache constructor принимать CPU backend. Она не сохранена. После этого exact-final CPU hostcache/streamed captures segfaulted; eager CPU execution без cache прошёл. Node tracing заканчивается на `MUL_MAT_ID`, consuming cache slot lookup (`ffn_moe_slots` -> `ffn_moe_gate_up`). Evidence: `artifacts/cpu_moe_cache_experiment_trace.err.gz`, `artifacts/cpu_moe_cache_experiment_gdb.out.gz`.

Supported conclusion: CPU-only streamed MoE cache сейчас не является validated backend path; upstream/PR65 cache design GPU/IGPU-oriented. Exact root cause не полностью fixed/validated, поэтому experimental constructor change reverted. Финальный worktree diff hash выше соответствует validated pre-experiment state.

## Joint execution-cost ledger, Linux/T4 polarislike, non-target

Clean quiescent full run artifact: `artifacts/execution_cost_vulkan_polarislike_clean.json`.

Command shape:

```sh
GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1 \
GGML_VK_DISABLE_COOPMAT=1 \
GGML_VK_DISABLE_COOPMAT2=1 \
GGML_VK_DISABLE_BFLOAT16=1 \
GGML_VK_DISABLE_F16=1 \
python3 runtime/boom_final/tools/linux_execution_cost_probe.py \
  --server-exe /home/ubuntu/llama-pr65-check/build-vulkan/bin/llama-server \
  --model /home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf \
  --output /home/ubuntu/pr65_execution_cost_vulkan_polarislike_final_clean.json \
  --threads 4 --context 2048 --batch 8 --ubatch 8 \
  --gpu-layers all --moe-cache-mib 1024 \
  --max-tokens 256 --startup-timeout 300 --request-timeout 600 \
  --extra-server-arg=--fit --extra-server-arg=off
```

Important semantics: `rchar` — logical bytes returned by read-like syscalls; `/proc/pid/io read_bytes` — storage-attributed process I/O; `/proc/diskstats` — whole-device workload evidence и может включать unrelated activity. В этом clean run process and disk read-byte deltas совпали exactly for model-read phases. Accepted tokens — только final completion tokens; rejected speculative/draft tokens не считаются.

Measured values:

| Phase | Wall | Storage-attributed read bytes | Per-token bytes | Read bandwidth | Avg CPU core-equivalent |
|---|---:|---:|---:|---:|---:|
| startup/load | 6.425 s | 3,140,578,304 B | n/a | ~488.9 MB/s avg | 0.458 |
| prefill until first content | 31.859 s | 10,139,799,552 B | 187.774 MB/prompt token (54 prompt tokens) | 318.27 MB/s | 0.455 |
| decode after first content | 108.962 s | 37,897,355,264 B | 148.037 MB/accepted output token (256 tokens) | 347.80 MB/s | 0.570 |
| total request | 140.821 s | 48,037,154,816 B | n/a | ~341.0 MB/s avg | 0.544 |

Latency/throughput:

- TTFT: 31.794 s.
- end-to-end accepted output throughput including prefill: 1.819 tok/s.
- accepted output throughput after TTFT: 2.349 tok/s.
- server-reported predicted throughput: 2.340 tok/s.
- content sha256: `70b58f68fcafd04315d2c9cd307c989b29f66012cbf08836ace8bac4ea190cd7` (same content as earlier diagnostic run).

Resource peaks:

- process VmRSS peak: 1,208,528,896 B;
- RssAnon peak: 404,185,088 B;
- RssFile peak: 804,343,808 B;
- process GPU memory peak: 2,858 MiB;
- total GPU memory peak: 3,072 MiB.

Interpretation:

1. Decode disk-bound by bytes: около 148 MB на accepted output token. Это несовместимо с <=100 MB/s SSD budget при >=100 tok/s примерно на два порядка по required bandwidth и на orders of magnitude по per-token bytes.
2. Наблюдаемые 2.349 tok/s after TTFT примерно в 42.6 раза ниже 100 tok/s ещё до target hardware differences.
3. Tiny-context RSS и tiny-context GPU memory близки или ниже некоторых individual budgets, но это не complete attributable memory evidence. RssFile/file-backed/driver/page-cache attribution, 128K-1M context, ten concurrent requests и Windows/RX570 behavior unverified.
4. T4/Vulkan polarislike — только portability evidence, не RX570 performance evidence.

## Windows/RX570 interface artifact

`RX570_TARGET_RECIPE.md` теперь включает:

- exact guarded single-request server benchmark command;
- compact QSA/context memory command shape;
- fail-closed injection smoke command;
- wave-based ten-concurrent benchmark command через `runtime/boom_final/tools/windows_server_concurrent_benchmark.py`;
- resource/lease guards и explicit non-claims.

Старый `windows_server_benchmark.py --parallel` path отправляет requests sequentially и не должен представляться как ten-active-concurrent evidence.

## Reproducibility artifacts

Primary directory: `results/boom_final/pr65_runtime_integration_20261212/artifacts/`.

Key machine-readable files:

- `execution_cost_vulkan_polarislike_clean.json` — clean joint execution-cost ledger.
- `vulkan_polarislike_SUMMARY.json`, `cuda_SUMMARY.json` — same-backend parity summaries.
- `raw_capture_digests.json` — hashes/sizes of large full-logit captures.
- `cpu_repack_positive_cpuonly.json` — exact-final streamed metadata load ledger.
- `cpu_eager_digest.json` — CPU exact-final eager capture digest.
- `build_artifact_manifest.json` — artifact hash manifest regenerated for final state.

## Canonical PR67+v4 production fallback validation

Artifacts: `current_pr67_qsa/pr67_canonical_validation.json`, `current_pr67_qsa/production_*`, `current_pr67_qsa/execution_cost_vulkan_dense_polarislike.json`.

Measured canonical results on exact production fallback `sha256 1eeb047f7adc29e99b0aa609996904bfe68800c837455e2fa9290c3f5c6e60e1`:

- CPU dense-vs-packed forced-logits capture is byte-identical: `b7b72e07421efe9a0aca5199534c16e5eea89f5bbb22f55bc238acdd5366ee8b`, generated IDs `[20,271,40,2688]`. This validates the bounded CPU one-chunk/ubatch<=8 flash-order path on real production weights; packed still remains default OFF because target-backend exactness/performance is not proven.
- Vulkan polarislike dense hostcache-vs-streamed same-backend capture is bitwise equal for full logits/case data, generated IDs `[20,271,17,10]`. This is T4 portability evidence only, not RX570.
- CUDA dense hostcache-vs-streamed same-backend capture is bitwise equal for full logits/case data, generated IDs `[20,271,40,2688]`. This is T4 portability evidence only, not RX570.
- Vulkan and CUDA injected streamed-read faults after 770 initial reads fail closed exactly: first decode rc `-4`, repeated decode rc `-4`.
- worker v6 (`llama-pr67-worker-runtime-deltas-v6.patch`, sha256 `b6a3b01d056760fdc00e5adc6e81021ca414548ec03f062ff947255c2f1aac04`) keeps the v5 default-off packed-PLE logical row-read injection hook and additionally reads packed-PLE q2 IDs/rows through bounded direct-I/O when fail-closed mode is enabled. With `LLAMA_BOOM_PLE_TEST_FAIL_AFTER_ROWS=1`, Vulkan and CUDA fail closed at row read 2: first decode rc `-4`, repeated decode rc `-4`; with the env unset, final Vulkan/CUDA controls remain byte-identical to their v4/v5 captures (`949a2d5f36ba40d36b8e9a291b1ba57c02e357aa498984efc4b65a16b1058ee3` and `befb2b2ea675f911f6d2472f014c566398a7b21a5e82aa468513bc21dba30de7`). Process-exit accounting is now emitted even when `llama-server` does not destroy the model object. Limitation: this removes mmap dereference from the packed-PLE row path in fail-closed acceptance configuration, but does not make unrelated mmap-backed tensors fault-safe.
- v6 exactness matrix `production_vulkan_exactness_matrix.json`: same-backend Vulkan hostcache-vs-streamed full-logit/case data bitwise PASS for EN/code, RU, math, and the 136-token long prompt at ubatch 8 and 32 (`5/5` supported cases). `long_ub64` fails closed during streamed MoE initialization because the cache lookup explicitly supports only `max_batch=32`; this is a support boundary, not a numerical mismatch.
- v6 CPU packed-QSA boundary `cpu_packed_ubatch_boundary_summary.json`: packed and dense are byte-identical for the 136-token production probe at ubatch 8 and 32, but full logits diverge at ubatch 64 (`248320/248320` mismatches per forced position, max abs up to `3.402`). Post-commit control `cpu_longub64_disable_tiled_fa_control_summary.json` shows dense/packed ub64 become byte-identical with `GGML_CPU_DISABLE_TILED_FA=1`, localizing the mismatch to the tiled-FA numerical path rather than packed expert selection. Packed QSA therefore remains default OFF.
- Cross-shape batch-invariance negative artifact `batch_invariance_ub8_vs_ub32_negative.json`: same-mode full logits at ubatch 8 versus 32 mismatch in every forced-position element on both Vulkan streamed and CPU dense (`248320/248320`; max abs up to `5.047` on CPU). Fixed-shape hostcache-vs-streamed parity still passes. Post-commit CPU localization below identifies tiled MMID plus dense tiled-MM kernel selection as batch-shape breakers, but exact speculative verification across arbitrary shapes remains unproven on Vulkan/RX570.
- q3_K `MUL_MAT_ID` backend controls pass 16/16 on canonical CPU, 16/16 on canonical Vulkan polarislike/T4, and 13/13 on canonical CUDA/T4.
- final v6 joint execution-cost probe (`execution_cost_vulkan_dense_polarislike_v6_directrows.json`, cloud/Linux/T4 Vulkan polarislike non-target): separate prefill `10,140,259,840 B` storage-attributed reads and decode `37,899,525,120 B` for 256 accepted tokens = `148.045 MB/token`; decode throughput `2.557 accepted tok/s` after TTFT, peak RSS `869,507,072 B`, process GPU memory `2858 MiB`. At 100 tok/s the same byte cost implies about `14.80 GB/s` versus the `0.10 GB/s` strict SSD budget, about 148x over budget. Strict speed/bytes remain FAIL; the throughput/TTFT difference from the pre-v6 run is not claimed as a direct-rows speedup because expert traffic dominates and measurements are single-run cloud diagnostics.
- packed-PLE direct-row incremental accounting (`ple_direct_rows_incremental_cost.json`): subtracting matched 4-token and 256-token server probes cancels fixed q2-ID initialization and gives about `362 logical B/token` but `8509 system-request B/token` for 16 rows/token because each 18/36-byte row is amplified by 512-byte unbuffered-I/O alignment. This is small beside the 148 MB/token expert-dominated ledger but is measured logical-vs-system-request evidence, not a physical-sector proof.
- canonical memory probe `10x2048` passes with logical `n_batch=16`, physical `n_ubatch=8`; `n_batch=8,n_seq=10` reproducibly aborts in `output_reserve`. RX570 concurrency recipe therefore uses `-b 16 -ub 8` for ten slots.
- canonical production Vulkan ten-request tiny-context smoke (`-b 16 -ub 8`, ten HTTP-overlapping requests, 8 completion tokens each) completed all 10 requests but took `323.750 s` wall for only `80` accepted output tokens: aggregate `0.247 accepted tok/s`, minimum end-to-end single-request `0.0247 tok/s`, max TTFT `318.495 s`, process reads `98,003,371,520 B`, whole-disk upper-bound read delta `196,006,743,040 B`, peak RSS `2,911,174,656 B` (~2.71 GiB), and one in-wave process VRAM sample `3474 MiB` (>3072 MiB). This is cloud/T4 non-target evidence, but even tiny-context concurrency already violates RAM/VRAM/SSD/speed budgets.
- canonical allocation/memory probe `10x131072` gives RSS context delta `31,917,285,376 B` (~29.73 GiB): attention K/V buffers `26,843,545,600 B` (25.00 GiB), QSA indexer buffers `4,194,355,200 B` (~3.91 GiB), recurrent state `661,585,920 B`, plus compute allocation `868,848,640 B`. Persistent 128K x10 context state alone therefore exceeds the <=2 GiB total attributable RAM budget by roughly 15x before model/runtime memory; strict memory gate FAIL for current layout.
- exact linear scaling artifact `persistent_context_memory_scaling.json`: measured layout uses `20,480 B` attention K/V plus `3,200 B` QSA indexer per context cell = `23,680 B/cell`, before recurrent/model/runtime memory. Therefore even one 128K sequence requires `3,765,370,880 B` including fixed recurrent state, one 1M sequence `25,491,865,600 B`, and ten 128K sequences `31,699,435,520 B`; <=2 GiB supports at most `90,687` total context cells of linear state only. This is independent of expert-streaming speed and rules out the strict memory gate for the current layout.
- latest observed integration canonical patch hash is `783f5c1c6b755c6f8a3ccdfeb07497c02d198091ee2f260934b8173b9f851e71`; it differs from the runtime-validated fbab-era patch `5ee8b77628f612210f6cf1d0b09dec49765e30dda8573b557542cab5efaba8a8` only in cachetype/rollback test additions. Worker v6 (`b6a3b01d056760fdc00e5adc6e81021ca414548ec03f062ff947255c2f1aac04`) applies/reverses PASS on the canonical tree. A fresh final integration build is still required before release claims.

Compressed-expert breakthrough status is consolidated in `compressed_expert_negative_synthesis.json`: dynamic exact-oracle channel truncation still has large local mixture error at 4x-8x reduction, trainable probes lose most oracle recall, same-topology optimistic oracle cache misses remain about `3.33 MB/token` before dense/head/PLE/attention, and rank256-512 shared-basis pilots retain test relative error about `0.73-0.76`. Together with the separate static block-sparse FAIL, there is currently no measured compressed-expert/shared-structure direction with simultaneous order-of-magnitude byte reduction and BF16-like quality evidence.


## Post-v6 batch-invariance localization and CPU exact-mode boundary (2026-12-13)

New artifacts in `current_pr67_qsa/`:

- `batch_invariance_selective_localization.json` / `batch_invariance_disablemmid_long136_raw.tar.xz`: selective CPU controls on the 136-token production probe show that `GGML_CPU_DISABLE_TILED_MMID=1` alone makes ubatch 8 versus 32 forced full-vocabulary logits bitwise equal (all positions `0/248320` mismatches; objects equal after removing only `.ubatch` metadata). Disabling tiled MM alone does not. This localizes the ub8/ub32 cross-batch breaker to tiled MMID kernel selection, not packed expert selection.
- `batch_invariance_multicase_disablemmid.json`: the same disable-MMID control passes bitwise ub8/ub32 object equality for repeated 40-token EN/code, RU and math probes. This is bounded fixed-input evidence, not full natural-corpus or sampling proof.
- `batch_invariance_kernel_selection_shapes.json`: disable-MMID alone makes ub8/ub16/ub32 equal, but ub4 still differs in every forced logit because dense tiled MM itself starts at rows>=8. With both `GGML_CPU_DISABLE_TILED_MMID=1` and `GGML_CPU_DISABLE_TILED_MM=1`, all tested ub4/ub8/ub16/ub32 objects are bitwise equal. This is the strongest current operator-selection evidence.
- `cpu_tiled_mmid_performance_boundary.json`: forcing tiled MMID for every expert row count (`GGML_CPU_TILED_MMID_FORCE=1`) also makes the long136 ub8/ub32 probe bitwise equal, but measured single-run cost is unacceptable for single-request decode: batch1 greedy steps `30.010 s` versus default `13.458 s` (~2.23x slower), and long136 prefill mean `61.877 s` versus default `37.693 s` (~1.64x slower). Therefore force-MMID is only an experimental control, not a speed candidate.
- In the same single-run probe, disable-MMID batch1 output was byte-identical to default and greedy timing was within noise (`14.424 s` vs `13.458 s`); this is expected because batch1 expert row counts are already below the tiled-MMID threshold. An adjacent long136 replication of the conservative exact mode disabling both tiled MM and tiled MMID had mean prefill `34.396 s` versus default `35.525 s` (ratio `0.968`); with default-run variation this establishes no large batched-prefill penalty in this probe, but it is not a speedup claim.
- `llama-pr67-worker-mmid-force-v7.patch` sha256 `21a22e12727ebf92d85ee13aef09614bc6e4c93cf7938a0efa3f0e0e60e12cea`: optional default-off `GGML_CPU_TILED_MMID_FORCE` control, apply/reverse PASS. It is preserved as minimal diagnostic evidence only; do not enable it for performance.
- `vulkan_stream_crossbatch_ub8_ub32_negative.json` / raw archive: Vulkan polarislike streamed ub8/ub32 long136 greedy IDs match, but full logits differ in every compared element (`248320/248320`, max abs up to `1.804`). CPU selective guards therefore do not establish Vulkan/RX570 cross-batch exact verification.

Current conservative CPU exact-verification boundary has been extended after commit `934e839` by `cpu_batchinvariant_exact_mode_validation.json`:

- Required core CPU controls: `GGML_CPU_DISABLE_TILED_MMID=1`, `GGML_CPU_DISABLE_TILED_MM=1`, `GGML_CPU_DISABLE_LLAMAFILE=1`, `GGML_CPU_REPACK_BATCH_INVARIANT=1`; for rows64/ub64-class control add `GGML_CPU_DISABLE_TILED_FA=1`. All controls are default OFF; `GGML_CPU_DISABLE_LLAMAFILE` is the only missing implementation and is supplied by new `llama-pr67-worker-llamafile-disable-v8.patch` sha256 `520c47962be3039a9beb4e6479e5cd844fa8729d34ed77b66d387b0be60e6dd1` (apply/reverse PASS; reverse-check PASS on canonical reconstruction).
- Bounded full-model bitwise PASS: fixed length40 EN/code production probe has full JSON object equality after removing only `.ubatch` across physical ubatch `1/2/4/8/16/32`; normalized object sha256 `6dd240aaadef59a9383f26e9fc6618b9605a9a4b22312c77a162957ccfae3c1e`, generated IDs `[1103,1973,1608,12760]`, zero mismatched full-vocabulary logits at every forced position.
- Bounded long136 PASS: with tiled FA disabled, ub32 and ub64 objects are bitwise equal after removing `.ubatch`; normalized object sha256 `1edc43bf7ff3d620f38586a65f80ba07a23cce058367c288d69e8cf86ea952a1`, generated ID `[271]`, zero mismatched logits at position135.
- Bounded content-matrix PASS: EN/code, RU and math repeated length40 probes are bitwise equal ub1 versus ub32; normalized hashes `6dd240aaadef59a9383f26e9fc6618b9605a9a4b22312c77a162957ccfae3c1e`, `93f0fa6b80d6a5719d2960fb0fb3f475ee03a117036bc8a0fda3735694a7b26b`, `2ff8c8b78b5ad84a6994380c64aa194d254f76c049714c3182c84fb7b90e77a4` respectively.
- Operator decomposition is now evidence-based: tiled MMID explains ub8/32; dense tiled-MM threshold explains ub4/8+; llamafile row-count-dependent GEMM explains ub1/2; the existing q4_K repack fixed-reduction-order GEMV mode removes the rows1-3 versus multiple-of-four GEMM mismatch; tiled FA is the remaining rows64 boundary.
- Single-run cloud/Xeon cost control: long136 prefill exact mode `33.8429/33.8068 s` versus default `36.0313/36.8068 s`; eight batch1 greedy steps exact `2.96003 s` versus default `3.17552 s`. These adjacent single runs establish no material batch1 or batched-prefill penalty in this probe, but they are not a speedup claim and not target evidence.
- Important limitation: this exact mode is bitwise self-consistent across batch shapes, but is not proven bitwise identical to `GGML_CPU_USE_REF`; serialized logits differ from default numerics even when greedy IDs match. It is a validated deterministic verification configuration, not yet proof of reference-bitwise equivalence, sampling distribution preservation, Vulkan behavior, or strict performance.

Raw evidence is preserved in `cpu_batchinvariant_exact_ub1_32_long136_raw.tar.xz` sha256 `5b420d0462e326e58b37d56d3e69b4bcf0c6cab9442ec5780db745e5d2be5ed5` and `cpu_batchinvariant_exact_multicase_raw.tar.xz` sha256 `a6e7570a5ba5db3d80e81db4a7bcbe3b202d5d2e6ab7bec8903b72f5d534cde3`.

## Not done / explicit limitations

- No Windows or owner PC run; coordinator lease не использовался.
- No RX570 hardware evidence. T4/Vulkan feature-disabled results — non-target.
- No complete strict memory attribution. RSS/VRAM tiny-context diagnostics не являются total attributable RAM/VRAM proof.
- No 128K-1M context validation в этом worker handoff.
- No true ten-active-concurrent measurement on target hardware; prepared только reproducible harness/interface.
- No quality/vision benchmark здесь; это runtime correctness/resource integration evidence.
- Cross-backend numerical equivalence не доказана; raw greedy IDs различаются между Vulkan polarislike и CPU/CUDA.
- CPU-only streamed MoE cache unsupported; CPU eager execution нельзя выдавать за streamed-cache parity.
- Packed sparse expert kernel не построен, потому что preceding H-speed oracle/byte screen был negative.
- Strict final integrated gates remain unmet.

## Decision

**PASS_BOUNDED_INTEGRATION / FAIL_STRICT_FINAL / INCONCLUSIVE_TARGET_HARDWARE.**

Integrate CPU_REPACK full-tensor staging patch, streamed exception propagation patch и default-off fault injection hook как runtime correctness controls. Использовать clean execution-cost ledger как current joint non-target baseline. Не integrate experimental CPU-MoE-cache relaxation. Не claim target readiness, пока Windows/RX570 leased run не воспроизведёт guarded recipe и execution-cost gates не улучшатся на orders of magnitude.

## Reference-bitwise CPU batch invariance breakthrough (2026-12-13 04:15 UTC)

Новый bounded PASS supersede прежнюю formulation “exact mode не доказан reference-bitwise” для tested CPU cases. Ключевой факт: `GGML_CPU_USE_REF=1` alone на CPU_REPACK build не является universal reference control, потому что extra-buffer CPU_REPACK kernels всё равно обслуживают quantized weights; в fixed len40 probe это давало совпадающие greedy IDs, но разные full logits для ub1/ub32. Новый default-off patch `llama-pr67-worker-disable-repack-v9.patch` sha256 `fde75502e7066f391840ad9d95376eefa444100376cc6eb453efc049a0ff1334` добавляет diagnostic `GGML_CPU_DISABLE_REPACK=1` (apply/reverse PASS).

Reference-compatible CPU mode:

```text
GGML_CPU_DISABLE_REPACK=1
GGML_CPU_DISABLE_TILED_MMID=1
GGML_CPU_DISABLE_TILED_MM=1
GGML_CPU_DISABLE_LLAMAFILE=1
# plus for rows64/ub64-class control:
GGML_CPU_DISABLE_TILED_FA=1
```

Validated evidence:

- `GGML_CPU_USE_REF=1 GGML_CPU_DISABLE_REPACK=1` ub1/ub32 fixed len40: full-vocabulary logits bitwise equal after removing only `.ubatch`, normalized sha256 `dfbf282b74b6de3dada93725cd42bc075f267030cb35ba1f00eae6bcaa9b4e70`.
- Reference-compatible mode без `GGML_CPU_USE_REF` byte-identical to that reference control for ub32 raw output and normalized-equal across ub1/2/4/8/16/32; all forced-position logits mismatch count 0. Generated IDs `[1103,1973,1608,12760]`.
- Mechanism: this is not scalar reference everywhere. Removing CPU_REPACK makes quantized weights use direct fixed-order SIMD vector kernels; tiled MM/MMID and llamafile row-count-dependent GEMM remain disabled. Therefore `GGML_CPU_USE_REF` и `GGML_CPU_REPACK_BATCH_INVARIANT` не нужны в этой configuration.
- Selective negative controls: no-repack alone, no-repack+no-llamafile only и no-repack+no-tiled only do not match reference at ub32; both llamafile and tiled shape-dependent paths must remain disabled in tested configuration.
- RU explanation и math len40 ub1/ub32: bitwise PASS, mismatch `[0,0,0,0]`; generated IDs respectively `[157066,45527,11,173961]` и `[478,220,21,283]`.
- long136 ub32/ub64 с `GGML_CPU_DISABLE_TILED_FA=1`: bitwise PASS, zero mismatched logits, normalized sha256 `d5b3d77dca09480e819ae0d5b4d32de0a998e6f4998de613256700af80550035`.
- Portable AVX2-only build (`GGML_NATIVE=OFF`, AVX512 family OFF) internally bitwise batch-invariant for ub1/2/4/8/16/32, normalized sha256 `ded02470a85144d2ddec93dc3da610d587818bd8b948392e33b8e485540f1786`. AVX2 не bitwise equal AVX512, что ожидаемо из-за разных SIMD reduction lanes; target-relevant evidence is self-consistency on AVX2.
- Single-run cloud/Xeon batch1 decode cost: default `3.2216 s` for eight greedy steps, previous repack exact mode `3.26027 s`, reference-compatible no-repack `3.305 s` (ratio 1.026 vs default). This is a single non-target noisy run, not a speedup claim. Prefill/multibatch cost and attributable memory/file-cache cost remain unmeasured limitations.

Primary artifact: `current_pr67_qsa/cpu_batchinvariant_reference_compatible_validation.json`; raw archives and performance JSON are in the same directory. Vulkan full-logit crossbatch remains FAIL, so this is CPU-only evidence and not RX570 acceptance.

## Post-breakthrough cost, sampling and Vulkan localization (2026-12-13 05:10 UTC)

New artifacts:

- `current_pr67_qsa/cpu_batchinvariant_reference_compatible_prefill136_cost.json` sha256 `08b9b7fe59133fbc011120a28e81eb80e230f9bcdb8284ddd2e9830b19730c74`: long136 eager CPU prefill mean `42.241s` reference-compatible no-repack versus `34.709s` default in one cloud/Xeon control, ratio about `1.217x`. This is a bounded correctness-mode cost, not a speedup and not target evidence.
- `current_pr67_qsa/cpu_batchinvariant_reference_compatible_decode8_avx2_cost_summary.json` sha256 `17ace6d50985e963ffc12fb415155c80651107d6e1f6573e59736855e8084694`: repeated plus reverse-order AVX2 tiny decode probes show no reproducible large batch1 decode penalty; mean ratios are noise-dominated and are not a speedup claim. AVX2 remains internally batch-invariant but not bitwise equal to AVX512.
- `current_pr67_qsa/cpu_batchinvariant_reference_compatible_sampling_control.json` sha256 `3f9d8ca26f7ce7cd3e68ffbf60baaf4b8f9a6de31f2510665ae5031d07e2717d`: for seeds `123/456/789`, stdout is byte-identical across ubatch `1/8/32` in reference-compatible CPU mode with nonzero temperature/top-k/top-p. Together with bitwise-equal conditional logits this validates batch-shape-independent sampler replay and identical represented categorical distributions for the bounded cases; it is not a statistical quality proof or exhaustive natural-prompt proof.
- `current_pr67_qsa/vulkan_streamed_crossbatch_selective_controls.json` sha256 `da6408776be85e76fc04ca947b79ee130451f77638b6765c4ab2a3caa2f71790` plus raw archives: Vulkan operator-isolation matrix updated. Tiny ub1/ub4 full logits already differ while greedy IDs match. CPU fallback of Gated DeltaNet, flash attention, or both does not make tiny outputs equal. CPU dense-MM fallback makes tiny outputs equal, but long136 CPU dense-MM fallback alone and dense-MM+FA+GDN fallback do not make long outputs equal; those controls leave streamed expert `MUL_MAT_ID` on the GPU cache backend and therefore are not sufficient isolation.
- New diagnostic `runtime/boom_final/patches/llama-pr67-worker-vulkan-batchinvariance-v10.patch` sha256 `5ad4ed8171784cff4da4ff87d1200c658d95c774bc1da442b3dc6873ecf4d4e7`, default OFF. It adds operator-disable diagnostics plus `GGML_VK_BATCH_INVARIANT_MM` dense vector decomposition and `GGML_VK_FORCE_MUL_MAT_VEC_ID`. In long136 Vulkan polarislike streamed mode, enabling both fixed matmul controls keeps greedy IDs equal and reduces ub8-vs-ub32 max full-logit divergence from about `1.804` to about `0.010` (roughly 179x smaller), but the result is still not bitwise equal. Therefore dense/expert matmul kernel selection is now evidenced as the dominant numerical divergence, while a residual non-matmul/attention/recurrent divergence remains unlocalized. This is not yet an exact speculative-verification solution and not RX570 evidence.

Important interpretation: the v10 batch-invariant dense path leaves batch1/ub8 tiny cases byte-identical to baseline in tested cases because those rows already use row-independent vector kernels; its cost should be zero for batch1 decode by construction, but no target performance claim is made. It is a diagnostic/default-off patch until residual bitwise divergence is fixed and validated.

## Vulkan batch-invariance localization breakthrough (2026-12-13 05:35 UTC)

Hypothesis: after fixed-order matmul selection, residual Vulkan cross-batch divergence is caused by shape-dependent flash-attention split-K reduction, not by Gated DeltaNet.

Evidence: long136 ub8-vs-ub32 streamed forced full logits are bitwise equal (`[0,0,0,0]` mismatches) with `GGML_VK_BATCH_INVARIANT_MM=1 GGML_VK_FORCE_MUL_MAT_VEC_ID=1 GGML_VK_DISABLE_FA_SPLIT_K=1` plus reference-compatible CPU flags, entirely without CPU FA/GDN fallback. Individual fallback controls show the same attribution: fixed MM + CPU FA fallback is bitwise PASS, while fixed MM + CPU GDN fallback still differs by only about `0.005-0.007` max abs. Therefore Gated DeltaNet is exonerated for this bounded long136 comparison, and flash-attention split-K is the evidenced residual mechanism.

Boundary: this is T4 polarislike non-target evidence, not RX570. It is a correctness/fixed-order control, not a performance claim: the cost of disabling split-K is not yet measured. The tiny ub1-vs-ub4 incremental-vs-prefill decomposition remains bitwise FAIL even when FA or GDN is individually forced to CPU, so batch invariance is not generally solved. Sampling distribution, long-context gates and target speed/memory/disk gates remain FAIL/unverified.

Decision: keep v10 default OFF as a diagnostic/exactness control. Do not enable it in normal benchmark or acceptance build until multi-domain validation, incremental/prefill boundary, performance cost and native Polaris behavior are measured. Artifact: `current_pr67_qsa/vulkan_streamed_crossbatch_selective_controls.json`.

Addendum 05:44 UTC: the same fixed-mode GPU-resident control is bitwise PASS for EN/code len15, RU len18 and math len26 at streamed ub8-vs-ub32 after normalizing only the physical `ubatch`/`batch` metadata. This broadens the bounded evidence but does not resolve tiny incremental-vs-prefill ub1-vs-ub4, performance cost, sampling distribution or native RX570 behavior.

Addendum 05:42 UTC: fixed split-K is sufficient; fully disabling split-K is not required in the bounded controls. With `GGML_VK_FA_FIXED_SPLIT_K=4`, long136 and EN/code/RU/math ub8-vs-ub32 remain bitwise PASS. This is the preferred diagnostic because it preserves a bounded parallel split reduction with shape-independent fixed order. Tiny ub1-vs-ub4 remains unresolved: ub2/ub4/ub8 are bitwise identical, but ub1 diverges even with FA/GDN CPU fallback or qtok-fold disable, so the residual is outside those tested explanations.

Addendum 05:52 UTC — bounded execution cost of the exact control. In four repeated cloud/T4 server probes (control,fixed,fixed,control; 16 accepted completion tokens each), fixed MM + fixed FA split-K=4 reduced mean TTFT/prefill from `20.213 s` to `16.113 s` (`1.254x`), with identical prefill and decode storage-attributed bytes and byte-identical output content hashes. Decode-after-TTFT changed only from mean `2.762` to `2.863` accepted tok/s and the later control overlaps the fixed range, so no decode speedup is claimed. Decode remains storage-bound (`1,827,634,176 B` for 15 post-TTFT tokens, about `121.8 MB/token`) and strict 100 tok/s remains FAIL. This is non-target evidence only.

Addendum 05:55 UTC — tiny ub1 residual localized further. Forcing dense Vulkan `MUL_MAT` to CPU (`GGML_VK_DISABLE_DENSE_MM=1`) makes tiny ub1-vs-ub4 bitwise PASS. Therefore the current fixed-MM vector decomposition is sufficient for bounded ub2+ long/multi-domain controls but not sufficient for the ub1 incremental/prefill boundary; residual tiny divergence is in dense Vulkan matmul execution, not FA/GDN/qtok. CPU dense-MM fallback is diagnostic only and not a performance/acceptance solution.

Addendum 06:05 UTC — v11 generalized dense-MM decomposition (v11 supersedes/replaces v10; do not apply both). Root cause of the tiny ub1 residual was the scope of v10: per-column vector decomposition handled `ne11>1` only when `ne12*ne13==1`; dense matmul shapes with simultaneous multi-column and batched dimensions still used tiled matmul in ub>1, while ub1 used vector execution. v11 keeps the same default-off diagnostic mode but generalizes one-column fixed-order vector dispatch to those batched shapes. Bounded validation on Vulkan polarislike T4: tiny forced logits bitwise PASS across ubatch 1/2/4/8/16/32 with zero mismatches, long136 ubatch 8/16/32 fixed-split4 regression remains bitwise PASS with zero mismatches, and bounded EN/code len15, RU len18, math len26 ub8-vs-ub32 controls are bitwise PASS. This is backend-internal batch invariance, not CPU-reference equality, not sampling-quality proof, not RX570 proof, and not a performance claim; v11 performance cost is unmeasured and the earlier v10 speedup result must not be carried over. Final v11 patch omits the temporary debug-only print block used to confirm that no dense `MUL_MAT` fell back to tiled execution in the tiny probe.

Addendum 06:10 UTC — v11 bounded performance control. Four ordered Linux/T4 server probes (control,fixed,fixed,control; 54-token coding prompt; 16 accepted tokens each) give mean TTFT/prefill 31.595 s control vs 23.226 s v11 fixed split4, ratio 1.360x, with identical output content hashes. Decode remains far below strict target: 2.278 vs 2.358 accepted tok/s mean, overlapping and not a reliable improvement. Fixed v11 storage-attributed decode bytes are 2,485,044,224 B vs 2,474,222,592 B control (+0.437%), so byte neutrality is not claimed. This is non-target T4 evidence only and does not change strict FAIL.

## Morning continuation closure: numerical controls, active ledger, packed q4.5 feasibility (2026-12-13 06:45 UTC)

### v11 numerical closure

Artifact: `current_pr67_qsa/v11_numerical_closure/vulkan_v11_numerical_closure_summary.json` sha256 `4de985026c9f4ccd0b8be9235fcadac8da40f4f7687cb6e3f26e0eea6a028c02`.

- Fixed-seed bounded sampling control PASS internally: seeds `123/456/789`, temperature `0.8`, top-k `40`, top-p `0.9`, 8 generated tokens, stdout+tokens equal across ubatch `1/4/8`. This is not statistical target-distribution proof.
- Tiny greedy incremental/prefill control PASS internally for ubatch `1/4/8`: fresh prefix plus first 4 generated token IDs reproduces expected suffix exactly.
- Vulkan/streamed rollback harness now runs within explicit max_batch32 support boundary after harness generalization (`QSA_ROLLBACK_NGL/DIO/MOE_CACHE_MIB`, batch/ubatch32, `n_rs_seq=30`). In-coverage rollback30 redecode logits are bitwise `128/128` vs straight-through in both dense and packed modes; out-of-coverage rollback requests fail closed. This is bounded rollback evidence, not application-level speculative rollback proof.
- Cross-backend exact-reference boundary is explicitly negative: CPU reference tiny raw generated IDs `[20,271,40,2688]` vs Vulkan polarislike `[20,271,17,10]`; all `248320/248320` captured logits differ. Therefore v11 remains backend-internal batch invariance only and is not backend-correctness proof.

### Exact tensor-by-tensor active/placement ledger

Artifacts: `results/boom_final/active_placement_ledger/q3d6_final_active_placement_ledger.json` sha256 `68f216712725e3aa59de983bd8e5fd8e5c25d445212c21fa6c61d7d1b4deba95`, generator sha256 `4b35c21ccc583bfd451560f4926b45ca460e99db552625273286ef245ddf0ccc`.

Current production fallback batch1 decode logical weight scan is `2,209,912,448 B/token` (`2107.537 MiB/token`, exact `2.058 GiB/token`; earlier prose mislabeled MiB as GiB):

- Vulkan0 resident dense/output/router/PLE projection: `1,777,373,696 B/token`;
- routed experts top8 logical compute scan: `432,537,600 B/token`;
- token embedding sparse row: `1,152 B/token`;
- packed PLE full table excluded from scan; measured direct rows are `360.786 logical B/token` and `8,510.984 system-request B/token`.

Placement reconciliation matches runtime buffers closely: Vulkan0 resident `1,777,373,696 B`, Vulkan_Host embedding `286,064,640 B`, CPU_Mapped packed PLE `3,232,072,536 B`, external streamed experts `13,841,203,200 B`. Consequence: even replacing current expert scan by Devin2 bank16 q4.5 `283,115,520 B/scan` leaves total about `1.919 GiB/token`; expert banking alone cannot reach realistic `1.1-1.6 GiB/token` effective scan because dense resident scan dominates. This is exact current-layout accounting, not a blanket impossibility claim for trained representations.

Grouped hotspot artifact: `results/boom_final/active_placement_ledger/dense_active_scan_breakdown.json` sha256 `b0bef5bb0c2c27e86c6a8ce11478e16aeee5cd8a6e3739bc48fabf39f2386847`. Largest logical-scan groups are `attn_qkv_gate` 405 MiB/token (19.22%), output head 333.44 MiB (15.82%), routed gate/up experts 275 MiB (13.05%), `ssm_out` 196.88 MiB (9.34%), routed down experts 137.5 MiB (6.52%), attention q 131.25 MiB (6.23%), and paired hc down-inject projections 86.33 MiB each (4.10%). F32 router projection costs 80 MiB/token (3.8%). This gives exact byte hotspots for any trained compressed/conditional dense representation, without claiming compressibility.

### Resident-bank q4.5 packed GEMV feasibility probe

Artifacts: `results/boom_final/gpu_resident_bank_q45/q45_cuda_matrix_summary.json` sha256 `758b65bde9f5339e796484e766d0dcb7062bbf6eba6227cf39b4aedbc4180517`, decision sha256 `dcd3f7a19ebf16d63c586541f071dfb86fbece4bf23dda3c326e1fffa3fddbfa`.

Using the corrected Devin2 contract (`4 slots x 3 GEMV/token`, up/gate `2048->512`, down `512->2048`, active expert bytes `283,115,520 B/scan`):

- CUDA/T4 q4.5 proxy with fp32 activations: median batch1 `41.215 us` up/gate and `34.234 us` down per matrix; expert-only upper bound `53.57 tok/s`, already below 100 before dense/output/state.
- dtype-sensitive fp16xfp16 probe: `9.885/12.477 us`; expert-only upper bound `193.82 tok/s`, but maxabs error about `0.00633` on synthetic control and no exactness/quality proof.
- f16 row-major baseline is faster in wall time (`8.115/8.229 us`) despite 3.55x more bytes, showing unpack/dequant overhead dominates the simple q4.5 kernel.
- Simple CPU AVX2-autovectorized proxy is catastrophic (`1.45-1.88 tok/s` expert-only batch1), but is not an optimized ggml k-quant kernel and must not be used as a blanket CPU impossibility proof.

Decision: keep as feasibility evidence only. Do not integrate before Devin2 quality PASS and final packed layout. Batch>1 measurements are per verification scan only and are not accepted-token throughput claims.

### Row-fast q4.5 Vulkan follow-up

Artifact: `results/boom_final/gpu_resident_bank_q45/portable_q45_microbench_summary.json` updated sha256 `2ed9f7df2522d89879cfbdd2273516ad7fb1bf3e79bbd88c6e275dfcec96e7b6`; matrix sha256 `d2105b3ab27ebd33b236a2cc1f671613957f98c6a1697c11ca1a2625130c90da`.

A new row-fast packed layout keeps exactly the same `18 B/group-row` q4.5 byte budget but transposes each group's four packed bytes into row-fast `uint32` chunks and stores fp16 scales row-fast. The resulting thread-per-output-row Vulkan fp32 kernel uses shared activations, coalesced weight loads and no reduction barriers. On synthetic random matrices on Vulkan/T4, batch1 at workgroup256 measures `5.433 us` up/gate and `3.631 us` down per matrix in the 128-matrix control, versus row-major fp32 `39.58/22.48 us`; expert-only upper bound becomes `431.12 tok/s` rather than `61.49 tok/s`. A longer sustained 1024-matrix x 1000-iteration control measures `5.392/4.848 us`, still `399.82 tok/s` expert-only. Spot correctness against dequantized CPU reference is max relative error `7.68e-7` / max abs `1.38e-6`. Sampled utilization during the sustained control: 436 samples, GPU utilization median 100%, mean nonzero 91.1%, memory-controller utilization mean nonzero 65.6%, max process-visible device memory 809 MiB. Batch2/4 scan controls are recorded separately and are not accepted-token throughput claims.

This is a significant kernel-feasibility positive, but still not production evidence: synthetic weights/activations, Vulkan/T4 only, no RX570 measurement, no trained student quality, no full dense/output/state/accepted-token wall. It also does not solve the dominant dense resident scan (`1,777,373,696 B/token`); it only makes the smaller resident-bank expert scan computationally plausible if a future quality path exists.

Correction/final boundary, 2026-12-13 morning: Devin2's expanded-data verdict is **FAIL** for resident-bank student quality, so these expert-kernel results must not be scaled into integration. In addition, the first row-fast harness overdispatched mostly out-of-range workgroups; corrected dispatch and more production-realistic single-matrix controls are in `results/boom_final/dense_packed_compute/dense_packed_compute_summary.json` sha256 `99148bed31785394b51bf573417dbcb8b51bbb25642b627a18f5387bd07b9431`. The correction does not make the original results optimistic (extra workgroups were overhead), but it replaces them as canonical microkernel evidence.

Corrected dense/output measurements show a stronger compute wall rather than a simple bandwidth wall: memory-only scan controls reach `167-255 GB/s`, while fp32 q4.5 dequant GEMV reaches only about `23-152 GB/s` depending strongly on shape. Best synthetic/T4 isolated-shape measurements include qkv_gate `169 us`/matrix, output head `1.877 ms`/token-scan, hc_down_inject `52.15 us`/matrix, router `27.35 us`/matrix, and split4 tall-matrix improvements. A hypothetical all-q4.5 dense timing model using best shape-specific isolated measurements is already `17.36 ms/token` (~57.6 tok/s compute-only optimistic upper bound) before expert/shared-expert computation, attention/GDN state, PLE/indexer, sampling, launch dependencies, and RX570 conversion. Small-matrix repeated-loop controls can hit L2 and are optimistic. Activation-pair LUT, tilefast, splitfast, qsum bias correction, fp conversion variants, and the current AVX2 prototype are negative or inconsistent; AVX2 two-thread q4.5 is only ~3.2 GB/s. These results are not bitwise exactness evidence and are not production forecasts.

### Cold pager independent reproducibility cross-check

Artifact: `results/boom_final/cold_pager_crosscheck/cold_pager_crosscheck_summary.json` sha256 `54ef745d99506ed435b7f42822dae04c0975b4595c7f618ecae731bf352c8a97`.

Using the PR67-published trace now unblocked in git, an independent Devin4 process/run exactly reproduced Devin3's published O_DIRECT measurements: cache64 packed-perlayer `213,541 B/token`, naive4k `379,628 B/token`, whole-pool coalesced `2,016,772 B/token`; cache256 respectively `54,491/96,874/514,641 B/token`; zero verify errors and negative tests `4/4`. Caveat: this validates reproducibility of the same published prototype/trace, not implementation independence; trace is attention-mass-derived shared across layers and is an upper bound on cross-layer reuse. Cloud Linux only, no Windows/RX570 claim.

Correction after owner/Devin3 audit: those v1 numbers are now reclassified as tag-only LRU simulation, not payload-correct pager evidence, because cache hits were not reverified and the published real-indexer prototype source had stale hardcoded scaling. Devin4 adaptive-scaling cross-check concern was confirmed by Devin3. Do not use the v1 numbers as feasibility evidence.

Independent corrected payload-correct cross-check artifact: `results/boom_final/cold_pager_payload_crosscheck/payload_pager_crosscheck_summary.json` sha256 `72ecb2393fad4ae2d5eaa5ca29c75833f9a64e7e0c4e9625c6cc52b491d6de6b`. Devin4's separate implementation uses `(pool,layer)` keys for slice mode, actual payload bytes, byte-capacity LRU, checked full O_DIRECT reads, verification on every hit/miss, publish only after successful verified read, dynamic denominator `1020`, and 6/6 negative tests including cached-payload corruption and no-publish-on-failed-read. Physical read bytes exactly matched aligned request bytes in all four runs: slice cache64/256 `2,218,671/620,996 B/position`; whole-pool cache64/256 `2,095,189/584,960 B/position`; zero verify/io errors. This matches owner/coordinator semantic replay and Devin3 final pager2 exactly. At 100 positions/s, small cache slice is ~222 MB/s and violates the 100 MB/s budget; 11.14 MiB/sequence cache is ~62.1 MB/s slice or ~58.5 MB/s whole-pool, inside raw budget but consuming most of the strict per-token byte budget. Caveats: one synthetic indexer layer, batch-prefill positions, replicated trace per layer, not production decode-time independent per-layer traces, cloud Linux only.

## v11 decode-byte delta localization, 2026-12-13 morning follow-up

Bounded question: why v11 fixed mode increased storage-attributed decode reads by `10,821,632 B` over control (`2,474,222,592` to `2,485,044,224`, +0.437%) in 16-token server-cost controls.

New evidence in `current_pr67_qsa/v11_moe_cache_trace_analysis/`:

- control/fixed output text hash is identical (`05393e38df77f45b1f047c40a06b17158fc6b38f3056cfe3b4075e1f7984fa71`), so the byte delta is not explained by different output length or visible greedy text.
- expert-selection traces have same record count but diverge during prefill: first difference record 118, layer 38, id position 55, control expert 62 vs fixed expert 70.
- in decode, 499/640 token-layer selections identical, 141 differ across 22/40 layers.
- independent C++ reimplementation of the published MoE cache LRU gives fixed-control +8 expert-pair fills at 790 slots (`10,813,440 B`) and +10 fills at 793 slots (`13,516,800 B`). Measured process delta `10,821,632 B` sits in this range and is only 8 KiB above exactly 8 expert pairs.
- direct-I/O ledger totals and packed-PLE logical reads were identical control/fixed, so this is not evidence of per-read amplification by v11 or changed GGUF/PLE logical layout.

Interpretation: the increase is consistent with numerical divergence changing expert routing and therefore cache-miss ordering/cold expert fills. It is workload-dependent execution-cost divergence, not a demonstrated fixed-kernel read amplification. Exact cost comparisons of numerically different backends must not treat identical storage bytes as guaranteed even when final greedy text matches.

Artifacts: summary json sha256 `6f805cbd8ea07b4100216da662233cfd44a41b6867910966e7467f265660ec2a`; control trace sha256 `34521381e6eadebce0844e90d6c09944096881aecc83e4affd34af0938debb8f`; fixed trace sha256 `b9e8ee5c7c7df7a914b76cf5774999b7319f6761c01076cc87ae4ceb10dc1518`; cache simulator source sha256 `3741c9aaf1d7bd1b32be4f5309ae2d33e89b4c897852d993da4a06c674e340be`. Limitations: one 54-token EN prompt/16 decode tokens, cloud Linux/T4 only, cache slot count reconstructed rather than directly logged.

## v12 direct MoE cache counters, 2026-12-13 morning follow-up

Patch `runtime/boom_final/patches/llama-pr67-worker-moe-cache-stats-v12.patch` sha256 `48302d09027c81a4701aebd5bd5f7a4d239bef62c40fb7405ceed55feefda9a9` adds default-off `LLAMA_MOE_CACHE_STATS_JSON=<path>` machine-readable cache counters at cache destruction. Forward/reverse patch dry-run and Vulkan CMake build pass; production fallback server smoke writes parseable JSON. It is observability-only and is not enabled in canonical launch.

Direct counter validation artifact: `results/boom_final/pr65_runtime_integration_20261212/moe_cache_stats_v12/moe_cache_stats_v12_summary.json` sha256 `dbd28ea6d168847a799b8eebb386558884d93a94e38773e226545c94ad8c3cc5`. For the same control/fixed server-cost runs, actual cache geometry was directly logged as `n_slots=793` both sides. Fixed had exactly +8 `ubatch_le_8` misses and +`10,813,440` streamed logical bytes, exactly `8 x 1,351,680` expert-pair bytes; process-attributed decode reads increased by `10,821,632` B. This replaces reconstructed slot-count evidence with direct runtime counters and confirms cache-miss divergence rather than fixed-kernel read amplification.

Limitations: counters are aggregate prefill+decode unless paired with traces or phase-separated runs; streamed logical bytes are requested bytes, not physical storage bytes; one 54-token EN prompt/16-token decode cloud Linux/T4 validation; no RX570 claim and no strict-gate improvement.

## Production Vulkan per-op timing and streaming bottleneck, 2026-12-13 follow-up

Artifact: `results/boom_final/production_vulkan_perf/production_vulkan_perf_summary.json` sha256 `14368da7aea75b136d43fbc8446ee14bc7a2281dcddb56872905c61951aa7540`.

Bounded production-fallback measurements on Linux cloud/T4 with conservative Polaris-like feature disables show a sharper runtime bottleneck decomposition:

- Bounded expert streaming keeps memory low (sampled process RSS about `0.55 GiB`, VRAM about `3 GiB`) but reaches only about `2.2 tok/s` in short batch1 decode runs.
- Hostcache reaches `11.9-13.6 tok/s`, but touches about `14 GiB` file-backed expert RSS and therefore violates the strict `<=2 GiB` attributable-RAM gate.
- For the same greedy control, hostcache and streaming have identical MoE cache counters: `6495` hits, `4318` misses, `5.836 GiB` copied/uploaded across a 35-token run. The performance difference is therefore the source of misses (host memory vs direct disk), not a different hit rate.
- Streamed logical expert reads average about `166,758,693 B/token = 159.0 MiB/token` in this workload. At `100 tok/s` this alone would be `15.9 GiB/s` before dense/PLE traffic, so the strict `100 MiB/s` physical-byte gate cannot be closed by a small I/O optimization; it requires orders-of-magnitude better reuse or a different compact representation.
- Steady GPU kernel time measured by the Vulkan perf logger is about `65 ms/token` during streaming and `23.8 ms/token` in hostcache. Production q4_K/q5_K/q6_K Vulkan matvec kernels are materially faster than the simple fp32 q4.5 prototype on several large shapes; the earlier synthetic microkernel wall is therefore not a literal production-kernel forecast, though dense compute remains too slow for `100 tok/s` even before memory effects.
- An experimental default-off staged-ring upload prototype was negative: about `65.5 ms/token` steady GPU time and `2.00 tok/s` versus `65.0 ms` and `2.21 tok/s` baseline in the paired perf run. Expert fetch remains on the autoregressive critical path; the ring does not solve the dependency structure and is not recommended.
- A temp1 code-prompt routing trace shows same-layer consecutive top8 overlap mean `0.4489`, exact same top8 in only `0.1665%` of consecutive decode pairs, and mean `54.35` unique experts/layer over the short run. This is weak evidence for exact previous-token prefetching and does not reduce physical bytes by itself.

Instrumentation caveats: perf timestamps required a diagnostic relaxation of an existing Vulkan perf-logger assert in the temporary research tree; no canonical launch flag or default numerics changed. Short cloud/T4 runs are not RX570/Windows evidence, and stdout equality (`sha256 6f8edfeac219731a294822c4d10a69ba47195bfc734845ec79180330ff5b225d`) is only a fixed greedy text control, not a logits exactness matrix. Strict final gates remain unmet.

Roofline companion artifact: `results/boom_final/production_vulkan_perf/dense_runtime_roofline.json` sha256 `0f9560b4b5faff029eae76c702af27243d66566cd2d207741b2a026e543763de`. In the lower-interference hostcache control, median per-token GPU time is approximately `15.86 ms` matmul plus `7.98 ms` non-matmul (`23.8 ms` total, GPU-only upper bound about `42 tok/s`). Effective logical-scan rates for major dense kernels are qkv_gate `191.8 GiB/s`, output head `221.2 GiB/s`, ssm_out `103.1 GiB/s`, and hc_down_inject pair `91.3 GiB/s`. Thus production kernels are already much closer to memory-scan limits than the simple q4.5 prototype; reaching `100 tok/s` requires reducing active bytes/FLOPs or removing dependency latency, not merely replacing the prototype dequant kernel. Small-shape and elementwise/non-matmul costs remain material secondary targets.

MoE miss-cost timing artifact: `results/boom_final/production_vulkan_perf/moe_cache_timing_v13_summary.json` sha256 `a940085def1a5375b50aa1673357ec33af558d05661597fbbf09bd5a38a0f829`. Default-off research counters show streaming cache lookup callbacks total `12.962s` in the 35-token run, decomposed into `10.439s` direct expert file reads and `2.387s` upload submission; this directly places disk reads on the critical path. Hostcache lookup callbacks still total `1.538s` (~44ms/token average), while upload submission is only ~0.46ms/token and selected-id synchronization ~3.1ms/token, leaving substantial cache-planning/deferred-copy host overhead as a secondary bottleneck. These counters do not change canonical defaults and are observability evidence only.


Correction note: the first serialization of `dense_runtime_roofline.json` incorrectly wrote `measured_gpu_only_upper_bound_tok_s` as `0.041946` because the conversion used `1000/us` instead of `1e6/us`; corrected machine-readable hash is `0f9560b4b5faff029eae76c702af27243d66566cd2d207741b2a026e543763de`, value `41.946 tok/s`. The prose interpretation was already correct.

Compact representation execution requirements artifact: `results/boom_final/production_vulkan_perf/compact_representation_execution_requirements.json` sha256 `777e407971dfb187a2e380e14650f636adb33021684564603533a014037df093`. This is explicit arithmetic from measured scans/timings, not a quality claim: current total active scan is `2.058 GiB/token` (`2107.537 MiB`); replacing routed experts with bank16 active slots gives `1.919 GiB/token`; adding hypothetical q4.5 dense hotspot compression gives `1.538 GiB/token`. At `200 GiB/s` ideal scan that is still `7.69 ms/token` before non-matmul/dependency overhead. Since measured non-matmul is about `8 ms/token`, 100 tok/s also requires major fusion/overlap; a practical compact representation likely needs scan near `0.9-1.2 GiB/token` unless backend efficiency improves. This is not a universal impossibility bound and does not integrate any unproven student.

Scale/unary fusion positive candidate, default OFF: `runtime/boom_final/patches/llama-vulkan-hc-scale-unary-fusion.patch` sha256 `8c7d2a650cd4d32b4829163e237f55d767161fb1536e0627009b7fd6a67059db` plus summary `results/boom_final/graph_fusion_analysis/scale_fusion_decision_summary.json`. This is an exactness-preserving graph rewrite (split HC rows before applying the same per-element scale) plus Vulkan fusion of directly adjacent `SCALE -> SIGMOID/SILU`, and it enables the pre-existing `HC_POST_GATE` path. Bounded validation on Linux/T4 polarislike controls: full-logit FNV sequences bitwise equal for ub1 (`15/15`) and ub4 (`6/6`); greedy stdout exact for math/code/English/Russian controls; perf stdout exact. Perf-logger diagnostic medians: scale+sigmoid+silu category `-283.264 us/token` (`-16.9%` in that category), total GPU kernel time `-603.854 us/token` (`23.897 -> 23.293 ms`) in one paired n16 run. Counts: `SCALE 232 -> 104`, `SIGMOID 151 -> 72`, `SILU 81 -> 31`; `HC_POST_GATE` fused 79/token and `SCALE_SILU` 51/token. Hostcache wall throughput was too noisy for attribution and is not the claim. This is not RX570 evidence, not canonical/default, and not yet quality/sampling proof; clean rebuild plus broader batch/context validation is required before coordinator integration. Remaining unfused scale-silu cases (about 29/80) appear allocator/lifetime/overlap limited.

GDN q/k scale-fusion positive candidate, diagnostic only: `runtime/boom_final/patches/llama-vulkan-gdn-qk-scale-fusion.patch` sha256 `27c2f29477aa7108fcc56418664cc1c08b98afa8dfdf9de6628b6d819bb01b8a` plus `results/boom_final/graph_fusion_analysis/gdn_qk_scale/gdn_qk_scale_fusion_decision_summary.json`. The patch eliminates the two scalar SCALE kernels feeding each scan-path GATED_DELTA_NET only when strict runtime invariants hold: output exactly aliases input storage, no non-GDN consumer exists, zero bias, fp32 contiguous same strides, scalar exactly equals the existing GDN output scale, and `n_tokens < 64`; otherwise it falls back. GDN applies the same scalar once while loading q/k. Bounded validation on Linux/T4 polarislike controls: full-logit FNV exact for ub1 (`15/15`) and ub4 (`8/8`), stdout exact. Perf logger grouped by 41 sections/forward over 18 decode forwards: GPU kernel median `23.273 -> 23.089 ms/token` (`-183.6 us/token`), SCALE category `452.3 -> 227.8 us/token` (`-224.5 us/token`); counts remain unchanged because skipped nodes still appear as zero-cost graph nodes. This is a meaningful but small nonmatmul reduction, not RX570 evidence and not canonical/default integration. It uses a custom non-contiguous dependency transformation and needs clean-rebuild plus long-context/batch validation.
