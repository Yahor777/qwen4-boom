# DECISION: within-layer pinned expert upload pipeline v3

## Статус

PASS только как opt-in Vulkan/Linux/T4 diagnostic, не GO и не target/RX570 evidence. Candidate default OFF; строгие owner gates не достигнуты. v3 supersedes v2: в v2 `stream_upload_submit_ns` ошибочно включал diagnostic FNV hashing.

## Гипотеза

В production streamed-MoE path unpinned host memory и per-chunk full backend synchronize сериализуют disk read, CPU staging/copy path и GPU transfer. Bounded N=2 pinned-stage pipeline синхронизируется перед reuse и перед публикацией `slot_map`, сохраняя exact bytes/cache policy.

## Формула и допущения

Expected upper bound экономии на token: serialized unpinned staging/submit cost plus per-chunk transfer wait minus residual event waits. Измерение не моделирует RX570; это diagnostic of host/backend serialization only. Cross-layer overlap не используется из-за eviction/WAR hazards.

## Исходные хэши

- rollup-v5 base `src/llama-moe-cache.cpp`: `486036f5b41ced741400bb19b3a228acbb3cb699164baba00313ce454a72ca5f`
- patched file: `d358f04a78cd8b55bc81f822db26428a8e2d9f531a8ca151263c7e73a4f0f738`
- additive patch `runtime/boom_final/patches/llama-pr65-expert-upload-pipeline-v3.patch`: `5649a7151539bb5d079605c17eadf4dc6a569d9983491da7aa8fe52559cd3760`
- validation JSON `results/boom_final/expert_upload_pipeline/expert_upload_pipeline_validation_v3.json`: `efe5a475a1de435c27ee6aab8f0cba72f2cfa5e62df279e1ad7d970b8a5ba5fe`
- checkpoint: `1eeb047f7adc29e99b0aa609996904bfe68800c837455e2fa9290c3f5c6e60e1`, bytes `19147716088`

## Точный запуск

См. machine-readable `command_template` в validation JSON. Batch shape `-c 512 -b 8 -ub 8`, cache1024, `--temp 0 --seed 123`, polarislike Vulkan controls. `LLAMA_BOOM_EXPERT_STREAM_PIPELINE=1` включает candidate; без неё default path unchanged.

## Результаты T4 diagnostic

n32 repeat matrix:

- baseline unpinned sync: `2.96/2.88/2.93 tok/s`, mean `2.9233`, mean `342.220 ms/token`
- pinned pipeline N=2: `3.49/3.44/3.48 tok/s`, mean `3.4700`, mean `288.020 ms/token`
- mean ratio: `1.1870x`; mean saved: `54.200 ms/token`
- stdout sha256 identical across all n32 rows: `6f8edfeac219731a294822c4d10a69ba47195bfc734845ec79180330ff5b225d`

n12 deterministic controls:

- stdout exact: PASS
- uploaded expert payload FNV1a64 exact: `50e80d40f1408763`, bytes `3299450880`
- stream read requests exact: `4805`
- stream logical read bytes exact: `3299450880`
- uploaded bytes exact: `3299450880`
- hits exact: small-table `1972`, large-table `0`
- misses exact: small-table `2441`, large-table `0`

Corrected n12 timing без diagnostic hash:

- baseline unpinned: read `4980326473 ns`, true `tensor_set_async` submit `1852033516 ns`, backend sync `7071493 ns`
- pinned pipeline2: read `4622358378 ns`, true submit `38602131 ns`, event sync `137426427 ns`
- diagnostic FNV hash `~4.7s` intentionally excluded from production interpretation

После correction основной streamed-expert critical-path term — disk read, а не Vulkan submit/encoding. Pipeline устраняет unpinned synchronous staging cost и overlap'ит transfer; это не решает miss bytes.

## RAM/resource ledger

N=2 pinned host buffers. Measured Linux alignment512: `1050112 B` each, `2100224 B` total. Formula per buffer: `stream_stage_size + 3*read_alignment`; worst 4096 alignment at default 1MiB stage gives `2121728 B` total. Pinned/non-pageable memory counts fully against 2GiB RAM. No device-side double banking; no extra VRAM. Default OFF.

## Sync contract checklist

- C1 PASS: sync on stage-buffer reuse, N=2.
- C2 PASS conservative: no cross-layer overlap; all copies complete before publication/return.
- C3 PASS conservative: explicit host event synchronization, no reliance on bare transfer/compute ordering.
- C4 PASS unchanged: backend synchronize before next `slot_map` host mutation.
- C5 PASS: all expert data events synchronized before `slot_map` upload.
- C6 PASS: read/upload same-thread; no new cross-thread ordering.
- E1 PASS: read failure uses `GGML_ABORT`; no partial slot map publication.
- E3 PASS by construction: no in-flight copy survives callback; eviction overlap not implemented.
- E5 PASS: destructor synchronizes outstanding events before buffer destruction.

## Limitations / non-target boundary

Linux cloud T4 polarislike Vulkan diagnostic only. No RX570/Windows performance or resource claim. One fixed prompt; exactness evidence is stdout plus full uploaded payload hash/cache counters, not broad quality validation. No cross-layer overlap, no producer/consumer disk-read thread, no multi-GPU pipeline. This is not a 100 tok/s route. Integration should be opt-in/profile-controlled diagnostic only after coordinator conflict/compile review.
