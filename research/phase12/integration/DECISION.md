# Phase12 decision — integration breakthrough без объявления финального релиза

## Короткий вердикт

**CONTINUE / ALPHA DIAGNOSTIC READY FOR LOCAL RUN, но NOT FINAL / NOT SIZE-PASS / NOT SPEED-PASS / NOT END-TO-END-QUALITY-PASS.**

Integration deadlock разорван: теперь есть воспроизводимый patched upstream runtime, real-weight diagnostic download profile, generation/benchmark scripts и matched kernel comparison harness. Однако на этой VM нет GPU и нет скачанной реальной модели, поэтому end-to-end generation и RX570 speed остаются **BLOCKED**, а не выдуманы.

Этот результат нельзя называть финальным Qwen4-Boom release и нельзя выдавать external GGUF за собственную компрессию.

## Что реально сделано

1. Создан `PHASE12_CONTRACT.json`: revisions, tensor inventory, MoE/PLE/router/vision/draft semantics, runtime ABI, GPU ownership, artifact hashes, candidate ledgers и PR dependencies.
2. Создан `GLOBAL_BUDGET.json` и `MANIFEST.json` с exact bytes и SHA256.
3. Добавлен `download.ps1`: скачивает exact Hugging Face revisions и проверяет size+SHA256.
4. `build.ps1` переключён со старого PR33695-only branch на pinned current master `39e0748777b8a47d1cf513f5f094fe7fc27f62df` плюс local backport patch.
5. Создан patch `llama-master-39e074877-dflash2-backport.patch`, SHA256 `82c9a69dbddff890bc8c5f0443cde547d86238acec4ee38a6c16aba256141839`.
6. Patch backports PR33695 DFlash2 target feature-capture semantics в 8 файлов upstream runtime: `common/speculative.cpp`, `src/llama-context.*`, `src/llama-cparams.h`, `src/llama-ext.h`, `src/llama-graph.cpp`, `src/llama-model.cpp`, `src/models/qwen4exp.cpp`.
7. На VM выполнена CPU compile validation patched master: `llama-cli` и `llama-server` собрались успешно; `llama-cli --version` сообщает commit `39e074877`. Это доказывает CPU compile integration и наличие runtime flags в `--help`, но не correctness модели и не speed. Vulkan compile на VM не завершён because upstream CMake requires `glslc`; after SPIRV-Headers installation failure is environmental `Vulkan_GLSLC_EXECUTABLE-NOTFOUND`, not evidence of a patch defect.
8. `run.ps1` и `benchmark.ps1` теперь передают `--lazy-mode`, `--load-mode mmap`, `-cmoe`, `--moe-cache-mib`, `--moe-cache-cpu-share`, `--reasoning-effort`.
9. Добавлен `runtime/rc1/LOCAL_KERNEL_COMPARISON.ps1` для matched old/new shader comparison.
10. `vulkan_int4_bench.cpp` исправлен так, чтобы old Phase9 `int4_routed_matvec.comp` получал корректный dispatch geometry `rows_per_group=128`; иначе comparison был бы методологически невалидным.
11. `ACTUAL_GENERATION.json` намеренно fail-closed: synthetic/mock generation не создана.
12. Подготовлен `GPU_AGENT_TASKS.json`, потому что у этой сессии нет GPU и нет права предполагать неограниченное GPU время у другого агента.

## Ключевой upstream finding

Первоначальное предположение «current master уже содержит достаточно PR33695» было проверено и **опровергнуто**. В current master действительно есть:

- Qwen4 architecture support;
- generic DFlash infrastructure;
- `--lazy-mode`;
- `--load-mode`;
- `-cmoe` / `--n-cpu-moe`;
- `--moe-cache-mib`;
- `--moe-cache-cpu-share`.

Но current master `39e0748777b8a47d1cf513f5f094fe7fc27f62df` **не содержит** PR33695 semantics для `dflash.target.feature_source`, `LLAMA_LAYER_INPUT_ATTN_MIX` и correct Qwen4 `attn_mix` capture. Более того, master в `qwen4exp.cpp` фактически использует mean capture для любого truthy layer-input source, что несовместимо с draft-declared `attn_mix` без patch.

Поэтому старый pinned PR33695 branch нельзя просто сохранить как единственное решение: он не даёт current lazy PLE/MoE-cache improvements. Выбранный integration path — pinned master + минимальный backport correct capture semantics. Это не upstream contribution и не собственная переработка DFlash2 с нуля.

## Remote GGUF metadata verification

Скачаны только exact leading metadata ranges без weight payload: GSQ target shard1 `11,006,722` bytes, mandatory shard2/PLE `173` bytes, Q4_K_M draft `10,950,907` bytes и BF16 draft `10,950,907` bytes. Measured результат:

- target architecture `qwen4exp`: shard1 tensor count `911` total in first shard: `881` main-trunk tensors plus `30` NextN prediction-block tensors; SuperLogic shard2 contains exactly one IQ4_NL `per_layer_token_embd.weight`; ISTA BF16/Q8 ngram files also carry correct split shard2 metadata (`split.no=1`, `split.count=2`, `split.tensors.count=912`); complete split tensor count is exactly `912`;
- draft architecture `dflash`, tensor count `81`;
- draft declared target layers `[20,24,28,32,36]`;
- tokenizer tokens/token_type/merges SHA256 совпадают между GSQ IQ3_XXS target и обоими Gufo Q4_K_M/BF16 drafts; target embedded chat template SHA256 exactly matches published pack `chat_template.jinja` (`fa5c7fb0...`), while the draft template differs and is not the serving template source;
- target metadata contains `block_count=41`, `nextn_predict_layers=1`, therefore trunk block count is exactly `40`; expert count is `256`;
- оба drafts используют legacy key `dflash.target_feature=hc_mixed`, но не newer `dflash.target.feature_source`; patched runtime поэтому использует upstream PR33695 fallback `attn_mix`; это не independently validated feature-correctness evidence до real greedy generation.

SuperLogic README называет `expert-profile-40x256.bin` `84 MB`, но actual published file is `81,944` bytes. Это не сглаживается в contract: ledger использует measured file size `81,944` bytes и считает README claim несоответствием документации.

## Доступные real-weight diagnostic candidates

| candidate | complete diagnostic bytes | vision included | draft included | verdict |
|---|---:|---:|---:|---|
| `alpha_compact_reference_ud_iq1s_dflash2` | 22,415,513,376 | yes | Q4_K_M | smaller diagnostic, quality unverified |
| `alpha_standard_gsq_iq3xxs_dflash2` | 28,201,351,136 | yes | Q4_K_M | practical IQ4_NL PLE diagnostic, PLE quality delta unverified |
| `flash2_engine_diagnostic` | 29,575,984,284 | yes | engine `.pack` | external CUDA-oriented engine path, not RX570 evidence |
| `alpha_standard_gsq_iq3xxs_q8ple_dflash2` | 38,441,580,416 | yes | Q4_K_M | Q8 PLE diagnostic, PLE quality delta unverified |
| `alpha_quality_reference_gsq_iq3xxs_bf16ple_dflash2bf16` | 58,203,137,920 | yes | BF16 | closest quality-reference diagnostic to ISTA measurement |

Все candidates значительно превышают decimal limit `10,000,000,000` bytes. ISTA explicitly states that all model-card results were measured with the **BF16 n-gram/PLE table**. Поэтому `alpha_quality_reference` является первым quality-first diagnostic, несмотря на больший размер. IQ4_NL/Q8 PLE variants остаются compression diagnostics с неизвестной quality delta; нельзя переносить `100.2%` recovery на них без нового measurement.

`alpha_compact` имеет меньший trunk, но у него нет quality approval и он не может считаться лучшим quality-first candidate только из-за размера.

## Pareto frontier на текущий момент

| frontier point | bytes | quality evidence | execution evidence | status |
|---|---:|---|---|---|
| internal mixed6+QMoE+Q4 draft concept | 9,558,427,312 | NO-GO/catastrophic joint surrogate evidence | no working production loader/runtime | not deployable |
| compact UD-IQ1 diagnostic | 22,415,513,376 | unverified | runnable candidate, not yet measured | alpha diagnostic |
| GSQ IQ3_XXS IQ4_PLE diagnostic | 28,201,351,136 | trunk-only external evidence; PLE delta unverified | runnable candidate, not yet measured | smaller practical alpha diagnostic |
| Flash2 engine diagnostic | 29,575,984,284 | external publisher evidence only | RTX4060/CUDA external claim only | hardware-incompatible proof for RX570 |
| GSQ IQ3_XXS Q8_PLE diagnostic | 38,441,580,416 | PLE delta unverified | runnable candidate, not yet measured | intermediate quality/size diagnostic |
| GSQ IQ3_XXS BF16_PLE+BF16 draft reference | 58,203,137,920 | closest to publisher-measured configuration | runnable candidate, not yet measured | quality-first reference diagnostic |

Таким образом, byte target и quality target сейчас не пересекаются. Внутренний ≤10GB concept находится в области bytes-pass/quality-fail; external real GGUF candidates — в области quality-stronger/bytes-fail.

## Agent2/Agent3 candidate decision

PR42 PLE/PVQ и PR44 MQE1 не интегрированы как runtime components в этом phase. Причина не в том, что они игнорируются: они зафиксированы в contract как dependencies и diagnostic evidence, но не удовлетворяют integration criteria из задания. У них нет quality pass, нет production standard-GGUF loader path, нет measured end-to-end gain и нет доказанных working kernels для complete inference. Добавление этих incompatible custom formats в первый runnable build увеличило бы integration risk без measurable benefit. Поэтому первый diagnostic использует standard GGUF external components. MQE1/PLENC1 можно возвращать только после quality evidence, exact loader/kernel implementation и measured gain.

## GPU ownership

На этой VM:

- GPU отсутствует;
- NVIDIA device не виден;
- Vulkan device не виден;
- checkpoint не скачан;
- paid resources не использовались;
- inference diagnostic не выполнялся.

Поэтому GPU tasks оформлены в `GPU_AGENT_TASKS.json` как exact reproducible jobs. Если другой agent имеет GPU, он должен выполнить их отдельно и вернуть raw logs. RTX/CUDA результат не будет RX570 proof.

## RX570/Vulkan execution status

**BLOCKED.** На VM нет Vulkan device. Скомпилированы только host code и shader binaries:

- `vulkan_int4_bench` компилируется;
- q4p20 tiled shader компилируется;
- q4p20 wave64 shader компилируется;
- q4_0 tiled control компилируется;
- Phase9 old `int4_routed_matvec.comp` компилируется.

Это не device execution evidence. User-reported prior Vulkan numbers не использовались как verified measurements и не смешивались с новыми rows.

## RX570 optimization investigation status

| area | current verified status |
|---|---|
| optimized llama.cpp Vulkan kernels | static master audit has qwen4exp-relevant `LIGHTNING_INDEXER`, `TOP_K/TOP_K_MASK`, `GATED_DELTA_NET`, `SSM_CONV`, `CONV_2D_DW` implementations/fusion paths; row-list QSA has mask fallback when unsupported; support remains conditional on shapes/types/device limits, build requires `glslc`, no RX570 timing |
| expert residency/cache/prefetch | `-cmoe`, `--moe-cache-mib`, `--moe-cache-cpu-share` are integrated; cache-hit/prefetch behavior unmeasured |
| CPU AVX2 | native ggml CPU build should use host SIMD on Ryzen, но Ryzen measurement absent |
| hybrid inference | intended diagnostic path is CPU-resident experts + GPU-resident non-expert compute |
| memory-mapped lazy PLE | `--load-mode mmap --lazy-mode on` integrated for large per-layer embedding rows |
| lazy vision loading | no separate lazy vision mechanism found; `mmproj` loads when supplied, otherwise vision unavailable |
| persistent GPU buffers/fused expert operations | upstream ggml implementation not yet benchmarked on Polaris; custom fused expert kernel claims not made |
| subgroup/wave64 | custom q4p20 wave64 shader compile-checked and subgroup-size guarded; tiled fallback exists |
| PCIe/synchronization minimization | MoE cache is intended mechanism, but no PCIe traffic/sync measurement exists |
| adaptive speculative width | upstream exposes fixed draft width controls, not a proven adaptive-width policy; first benchmark must sweep fixed widths `1/2/4/8` before adaptive policy design |

Это investigation status, не performance evidence. Ни один пункт нельзя использовать как RX570 speed claim до local measurements.

## Matched kernel methodology

Исправленная методология разделяет:

1. same-format comparison: Phase9 naive q4_0 row-per-thread vs Phase11 tiled q4_0;
2. separate layout comparison: q4p20 tiled vs q4p20 wave64;
3. replication sensitivity: одно и то же shape при `ExpertReplicas 1,64`;
4. upstream ggml Vulkan comparison: пока не измерено и не экстраполировано.

Все rows должны иметь одинаковые rows/cols/batch/input generation/working set внутри сравниваемой пары. 64-replica Phase9 result нельзя напрямую сравнивать с one-matrix Phase11 result.

## Что не доказано

- End-to-end generation на реальной модели не выполнен на этой VM.
- Greedy equivalence patched master+DFlash2 не измерен.
- Accepted tokens/s, TTFT, p50/p95, acceptance length, RAM/VRAM не измерены.
- Vision inference не выполнен.
- GSQ-RCO publisher quality claims не воспроизведены независимо.
- MoE cache hit rate и lazy PLE SSD traffic на RX570 не измерены.
- Внутренний ≤10GB compressed artifact по-прежнему не имеет quality-passed components.

## Решение

Продолжать от `alpha_quality_reference_gsq_iq3xxs_bf16ple_dflash2bf16` как первого real end-to-end quality-reference diagnostic на пользовательской RX570 или у GPU agent. Параллельно compression work должна использовать `PHASE12_CONTRACT.json` как единый ledger, но MQE1/PLENC1 нельзя считать deployable до нового quality evidence.

**GO запрещён** до тех пор, пока не будут одновременно получены:

1. complete artifact ≤10,000,000,000 bytes;
2. real generation logs;
3. accepted output tok/s ≥100 на Ryzen 5600 + RX570;
4. greedy equivalence или доказанная exact rejection sampling correctness;
5. quality evaluation против исходного Qwen4;
6. vision/reasoning/coding/multilingual/long-context capability evidence.
