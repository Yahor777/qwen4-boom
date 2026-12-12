# DECISION: streamed MoE experts runtime correctness

Статус: **PASS для Linux/T4 runtime-correctness smoke**, решение: **NEEDS_WINDOWS_GUARD**. Это не RX570 и не speed acceptance.

## Гипотеза

Streamed expert execution может работать end-to-end без host-backed expert tensors, если:

1. external metadata-only contexts не участвуют в no-alloc model memory breakdown как backend buffers;
2. physical `n_ubatch` ограничен cache-compatible размером, а logical `n_batch` остаётся большим;
3. empty cropped MoE batch является mathematically empty no-op и не строит router/cache/expert GEMM для нуля output rows;
4. bounded host staging для streaming/direct-I/O учитывается в memory accounting.

## Минимальный patch

`runtime/boom_final/patches/llama-streamed-experts-runtime-fixes.patch`

sha256: `232f7e7f3727bcb418a826269ce407d8c847311ae8e9b2dceeb3f81299fbf113`

Patch применяется поверх pinned upstream `59b716523f1ba73be12a9f0f51eb4c072b7fa523` плюс `llama_cpp_full_local_diff_59b7165.patch` sha256 `1c57b55f735ca8b28e57790fc1626b13caf40d3842959c4dead5cc98118cb9d7`; dry-run `patch -p1 --dry-run` PASS для всех 6 файлов.

Состав:

- `llama-model.cpp`: в no-alloc memory breakdown пропускает contexts с `bufs.empty()`; это semantically correct, потому что external expert tensors metadata-only и не владеют backend memory. Их bytes не resident: device cache banks, slot maps и staging учитываются отдельно в context memory breakdown.
- `llama-context.cpp` + `llama-moe-cache.h/cpp`: при streamed experts clamp physical `n_ubatch` до 32. Logical `n_batch` не обязан быть 8 или 32.
- `llama-graph.cpp`: если MoE input имеет `n_tokens == 0`, возвращает empty `[n_embd,0]` F32 tensor. Это точный empty reduction: normal expert path всегда производит F32 через `ggml_mul_mat_id_ext`; для нуля output rows нет значений, которые могли бы зависеть от router/expert weights. Такой generic no-op корректнее crop-specific workaround в qwen4exp, потому что применим ко всем MoE variants и не меняет nonzero shapes.
- `llama-moe-cache.cpp`: memory breakdown учитывает cache stream stage и bounded per-file direct-I/O stage.
- `test-llama-moe-stream.cpp`: `_putenv_s`/`setenv` portability.

Почему не host fallback для large prefill: external expert tensors имеют `data=nullptr`; ordinary scheduler fallback копирует из `src->data`, поэтому без нового streaming fallback он невозможен. Physical chunking — минимальный correct design. Ранее существовавший `n_tokens==0` guard был валиден для host fallback, но не для streamed metadata-only weights; empty no-op устраняет саму необходимость lookup.

## Positive q3d6 smoke

Модель: `/home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf`

- file bytes: `18795708096`
- sha256: `803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2`

Фиксированный prompt из 38 token IDs: см. `fixed_token_trace.json`. Команда воспроизведения:

```sh
export SMOKE_MOE_CACHE_MIB=1024 LLAMA_PRINT_TOKEN_IDS=1
unset SMOKE_N_UBATCH SMOKE_N_BATCH SMOKE_HOST_EXPERTS
./run_smoke.sh ./stream_smoke MODEL.gguf final3_autoclamp38 -n 2 \
  alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega one two three four five six seven eight nine ten
```

`run_smoke.sh` добавляет `LLAMA_BOOM_STREAM_EXPERTS=1 LLAMA_BOOM_IO_FAIL_CLOSED=1`; harness использует `--load-mode dio` equivalent (`LLAMA_LOAD_MODE_DIRECT_IO`) и GPU offload по умолчанию.

Результат `final3_autoclamp38`:

| факт | значение |
|---|---:|
| rc | 0 |
| n_batch -> n_ubatch | 38 -> clamped 32 |
| prompt eval | 38 tokens, 6369.60 ms |
| generated token IDs | `[42744, 28279]` (` eleven`, ` twelve`) |
| streamed reads | 4485 requests |
| logical GGUF expert bytes | 3062.81 MiB |
| max RSS | 3721584 KiB (3.549 GiB) |
| GPU peak total / baseline | 3233 / 208 MiB |
| GPU peak delta | 3025 MiB |
| wall clock | 15.52 s |

Fit/noalloc probe final2 `llama-completion -ngl all --load-mode dio --moe-cache-mib 1024 -c256 -n1 -p hello` тоже PASS rc0 и вывел `hello，`; это подтверждает, что empty external buffers больше не ломают memory-fit/no-alloc path.

## Normal non-streamed regression/control

Control с теми же prompt/ubatch32, но без `LLAMA_BOOM_STREAM_EXPERTS` и с expert tensors принудительно в host memory (`SMOKE_HOST_EXPERTS=1`):

| режим | generated IDs | max RSS | вывод |
|---|---|---:|---|
| streamed external experts | `[42744, 28279]` | 3.549 GiB | PASS |
| normal host experts control | `[42744, 28279]` | 16.443 GiB | PASS |

Host control имел `CUDA_Host model buffer size = 16219.46 MiB`; streamed mode избегает этого resident weight storage. Host control не является speed baseline для streaming: он быстрее, потому что expert weights уже находятся в RAM.

## Fail-closed behavior

| case | rc | exact behavior |
|---|---:|---|
| stream env + mmap load mode | 1 | `LLAMA_BOOM_STREAM_EXPERTS requires --load-mode dio; mmap or buffered expert streaming is not allowed` |
| zero MoE cache | 1 | `streamed MoE experts require a nonzero MoE cache size` |
| 1 MiB MoE cache | 1 | `MoE cache is too small to hold the experts of one token` |

## Первый traffic/cache bottleneck measurement

Один и тот же 38-token prompt, 1024 MiB cache, streamed mode:

| physical ubatch | logical streamed bytes | prompt tok/s | hit/miss summary |
|---:|---:|---:|---|
| 8 | 4382.81 MiB | 4.07 | hits 1090, misses 3400 |
| 16 | 3980.62 MiB | 4.49 | hits 368+0, misses 617+2471 |
| 32 | 3062.81 MiB | 5.97 | hits 326+0, misses 660+1716 |

Вывод: `-ub8` не является intended optimum. Для этого prompt larger ubatches уменьшают unique/routed expert traffic через intra-batch expert overlap и одновременно быстрее. Поэтому cap32 — correctness-safe minimal fix, но вероятный next bottleneck; не делать вывода о целевой скорости по этим cloud/T4 numbers.

## Хэши runtime

| object | sha256 |
|---|---|
| patch | `232f7e7f3727bcb418a826269ce407d8c847311ae8e9b2dceeb3f81299fbf113` |
| stream_smoke | `edd6a42f814526024082a0c04dcbb68436fe0d6c5e71ef52846240aae3df2c0a` |
| libllama.so.1.1.0 | `28d3ce2bdcb3aeabecf8537d00d640e97a75f59703fc15fb1e769c783b9621ea` |
| llama-completion | `fbc325a0c561a0f7957f537833887a8245c612604a1b993ec0ad14b48e395b97` |
| test-llama-moe-stream | `4040a1dd0ba43af4d31ec9c30457cbd482d3e361d72337fcfe3bedcbee94d3d8` |

## Limitations

- Linux/T4 cloud diagnostic only; не RX570, не Windows, не Vulkan, не target-speed evidence.
- Не проверены long context, sampling distribution, concurrency, MTP exactness.
- `test-llama-moe-stream` скомпилирован, но full q3d6 metadata control не прошёл на T4: full nonstreamed baseline требует ~14.9 GiB VRAM и получает CUDA OOM. CPU-only control упирается в уже существующий unrelated `CPU_REPACK` direct-I/O assertion `size == ggml_nbytes(tensor)`; это не использовалось как negative evidence против streamed runtime.
- `/proc/*/io` capture в helper относится к wrapper process и не используется; byte ledger выше — logical GGUF bytes из MoE cache destructor, не physical disk bytes.
- Private/commit memory attribution Windows не воспроизводился здесь.
