# Qwen4-Boom FINAL: честное решение о выпуске

Дата измерений: 2026-12-12. Целевая Windows-машина: Ryzen 5 5600, Radeon RX 570 8GB, 24GB RAM, диск E:. Исследовательская CUDA-машина: Tesla T4; результаты T4 ниже никогда не выдаются за результаты RX570.

## 1. Итоговый статус

**Решение: BEST_PARTIAL, не RELEASE_GO.**

Собран и проверен реальный рабочий комплект Qwen4-Boom на базе именно Qwen4-35B-A3B. Это не переименованная KarLex: языковые весы локально конвертированы из fused BF16, квантованы собственной sensitivity/BF16-imatrix схемой, PLE-таблица упакована собственным гибридным QPLEH01 codec. NextN/MTP-тензоры не входят в fallback package, потому что measured speed benefit отсутствует/отрицателен, а strict exactness доказан только в controlled fixedsplit/exactfull cloud-CPU runtime, не на RX570/default kernels/long context. Runtime использует pinned llama.cpp `59b716523f1ba73be12a9f0f51eb4c072b7fa523` плюс current combined local patch `runtime/boom_final/patches/llama_cpp_full_local_diff_59b7165.patch`. Важная provenance-поправка: существующие Windows streaming worktree/binaries на E: после read-only проверки признаны stale относительно canonical patch SHA256 `e32dfce92a2644b9633b0362e8f7a9d1e25cf0924e94efb6eeeab707a8125d42` (нет current fail-closed/alignment частей); их старые результаты остаются historical diagnostics, новые correctness/resource claims требуют rebuild и новых hashes. Артефакт: `results/boom_final/WINDOWS_STREAMING_BUILD_STALENESS_20261212.json`.

Комплект реально скачивается, проходит exact SHA256 на Windows, запускается и отвечает `391` на smoke `17 x 23`. Однако главные strict gates миссии не выполнены: 100 tok/s, RAM 2GiB, SSD 100MB/s в совместном профиле, качество не хуже оригинального BF16, 128K/1M context и 10 активных параллельных запросов. Поэтому честный статус не может быть RELEASE_GO.

## 2. Два ресурсных профиля, чтобы не смешивать диагностику и выпуск

**FINAL ACCEPTANCE PROFILE — unchanged original simultaneous gates:** Qwen4-35B-A3B only; RAM `<=2 GiB` attributable including file-backed resident/cache; VRAM `<=3 GiB`; `<=2` physical CPU cores; physical SSD traffic `<=100 MB/s`; complete package `<=20,000,000,000` bytes including vision/PLE/MTP/adapters; `>=100` accepted output tok/s single request; 128K-1M context; 10 active concurrent measured requests; offline; quality near/noninferior BF16 teacher; vision. The 10GB package target remains a future aspiration, not a passed gate.

**DEVELOPMENT DIAGNOSTIC PROFILE — not a final gate:** temporary experiments may use up to `6 GiB` attributable RAM including file-backed resident/cache, available RX570 VRAM with at least `512 MiB` desktop/driver headroom, and measured safe E: SSD bandwidth. This profile exists only to accelerate research. Whole-machine available RAM must always remain `>=4 GiB`; own experiments stop proactively at `<=5 GiB`; E: free stays conservatively `>=40 GiB`; no writes/changes on C:, D: or Claude. Every development experiment must have a credible route back to the final gates. No relaxed-development result is final success.

## 3. Финальный выбранный артефакт

- Release: https://github.com/Yahor777/qwen4-boom/releases/tag/boom-final-20261212-c
- Основная модель: `Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf`
- Размер основной модели: `19,147,716,088` bytes
- SHA256 основной модели: `1eeb047f7adc29e99b0aa609996904bfe68800c837455e2fa9290c3f5c6e60e1`
- Vision projector: `mmproj-Qwen4-35B-A3B-Q8_0.gguf`
- Размер projector: `614,194,528` bytes
- SHA256 projector: `c9fef59704ee06d4dfdc462515f7553377c2e49a8ff771b0a6f5d63d3b6ffb21`
- Полный model payload: `19,761,910,616` bytes
- Лимит: `20,000,000,000` bytes decimal
- Запас: `238,089,384` bytes
- SHA256 manifest: `62f99d00682bdc89ab34dac8c4332d2d86bc1704e975778941b2e0ae7d0a309a`

На Windows все 13 частей были проверены по SHA256 до append. Собранный файл совпал точно с целевым SHA256. Доказательство: `results/boom_final/windows_rx570/hybrid_final_download.log`.

Поскольку mmproj уже существовал на машине, фактический network transfer для финального обновления составил только размер основной модели: `19,147,716,088` bytes. Для чистой машины payload составляет `19,761,910,616` bytes. Схема загрузки частей удаляет каждую проверенную часть сразу после append, поэтому пиковое дисковое потребление самого downloader для основной модели равно конечному размеру модели `19,147,716,088` bytes; для чистой машины с mmproj — `19,761,910,616` bytes, без учёта уже существующих пользовательских файлов и runtime binaries.

## 4. Как скачать и запустить на Windows

Из чистого checkout репозитория `Yahor777/qwen4-boom` в PowerShell:

```powershell
.\download.ps1
.\build.ps1
.\start.ps1
```

Текущие defaults уже указывают на release `boom-final-20261212-c` и manifest SHA256 выше. Рекомендуемая рабочая директория на проверенной машине: `E:\qwen4-boom-final`; веса: `E:\qwen4-boom-models`; AVX2 build: `E:\qwen4-boom-llama.cpp-build-avx2`. `start.ps1` теперь по умолчанию запускает guarded direct-I/O streamed-expert diagnostic (`parallel=1`, `ctx=512`, `batch/ubatch=32`, `moe-cache=1024MiB`) и не использует unsafe stock mmap. `smoke.ps1`/`run.ps1` legacy paths fail closed by default, чтобы случайно не запустить unguarded mmap/speculative full model. Это безопасный diagnostic fallback, не strict acceptance.

Overnight cache addendum: `start.ps1` также использует `-ctk q8_0 -ctv f16`. Это conservative memory/uncertain-quality-risk tradeoff: synthetic rollback probes и measured populated-memory reduction positive, но deterministic production full-trunk control показывает nonzero distribution change против f16 уже на ctx2048 (mean KLD порядка `0.033`). Не называть q8 cache production-lossless и не использовать как strict quality evidence; fallback остаётся diagnostic.

Важная поправка runtime: первоначальный Windows CMake build был ошибочно собран с `GGML_AVX=OFF` и `GGML_AVX2=OFF`. Отдельный build был собран с `GGML_NATIVE=OFF`, `GGML_AVX2=ON`, `GGML_BMI2=ON`. В сгенерированном MSVC project проверены compile definitions `GGML_AVX2`, `GGML_FMA`, `GGML_F16C`, `GGML_BMI2`. Все финальные controlled speed numbers ниже относятся именно к этому AVX2 runtime, если не указано обратное.

`build.ps1` в репозитории теперь передаёт `-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_BMI2=ON`, чтобы не воспроизводить scalar build.

## 5. Что именно является собственным улучшением

1. Собственный quantization allocation: q3_K experts, dense q6, BF16 teacher imatrix. Большой q2-derived imatrix был отвергнут после measured regression.
2. Собственный real packed PLE codec QPLEH01 внутри GGUF: большинство строк Q1, выбранные sensitive/frequency rows optimized Q2. Это не симуляция: codec реально читается patched runtime, модель запускается, downstream PPL/KLD измерены.
3. Optimized signed-scale Q2 scan: независимо воспроизведён почти тот же optimum, что у KarLex PLE Q2; exact match `310,805,448 / 320,007,168` blocks (`97.1245%`) для полного optimized Q2 blob.
4. Frequency-aware/error-sensitive hybrid PLE: final selected 10% hybrid. Frequencyscore и forced-q2 selection совпали на `16,000,295 / 16,000,358` rows (`99.999606%`).
5. Fused routed expert execution и fused gate/up прототипы были реализованы и измерены, но не включены в финальный artifact, потому что measured candidates не дали одновременно качество и скорость лучше выбранного q3d6/hybrid варианта.
6. Integrated/external MTP был реализован. В controlled fixedsplit/exactfull cloud-CPU runtime token IDs/content совпали 3/3, но measured speed остался break-even или отрицательным из-за unique expert bytes в batch verification; RX570/default-kernel/long-context exactness не доказан. Поэтому MTP отключён и не включён в fallback package.
7. Selective top-k runtime был реализован и измерен. k4/k8 ускорялся, но heldout PPL деградировал до `7.2696`; k6/k8 тоже не стал release-quality оптимизацией. Он не включён в финальный artifact.
8. Обычный cache tuning прекращён после offline Belady oracle: даже oracle при 1GiB оставляет около `98.4 MB/token` misses против strict `1 MB/token`.

## 5a. Measured program wall для strict active-byte reduction

К концу интеграции quality/compression track закрыт как честная measured evidence wall, а не как отсутствие попыток:

- topK reduction falsified downstream: top4 ещё требует `216.2688 MB/token`, но стоит KLD `0.15027` и примерно +10.5% PPL; top2/top1 катастрофичны;
- broad progressive width стоит +34% teacher-KLD при k384 и +94% при k320, а даёт только 1.14-1.33x traffic reduction;
- текущий fused q3_K GGUF layout не реализует H7 fine-grained saving: scattered k320 direct-I/O physical reads остаются около `92.3%` full expert bytes даже после probed 512-byte alignment;
- mixed-bit allocation, GPTQ/simple-grid, low-rank/affine/packed corrections и exact re-encodable superblock gains отклонены или недостаточны;
- cross-expert sharing/merging structure отсутствует: mean expert около 0.39% energy, pairwise cosine max около 0.004;
- final trained shared-basis falsification: даже independent per-expert truncated SVD без sharing constraint имеет 68-81% weight error на ranks с 9-20x traffic reduction против около 2.3% у q3_K; trained r64 validation mixture `0.906` против q3 floor `0.199`.

Следовательно, ни один измеренный quality-preserving метод сейчас не закрывает roughly 100x strict routed-traffic gap. End-to-end distillation остаётся теоретически открытым, но требует multi-day full-model training infrastructure и не имеет credible strict-gate route в текущем бесплатном ресурсном контуре.

## 6. Качество: точные измеренные числа

Heldout PPL и paired teacher metrics:

| кандидат | PPL | teacher KLD, 2 chunks | same-top, % | размер языковой модели, bytes |
|---|---:|---:|---:|---:|
| BF16 teacher | 5.4098 ± 0.26941 | 0 by definition | 100 | не помещается в бюджет |
| KarLex IQ1_S | 5.6884 | 0.303424 | 80.000 | 19,293,410,912 |
| q2opt-PLE fused-IQ own | 5.6976 ± 0.27992 | 0.270738 | 82.353 | 19,293,407,872 |
| q3d6 BF16-imatrix no-NextN | 5.9156 | 0.215371 | 83.529 | 18,795,708,096 |
| frequency-only hybrid q3d6 | 5.9147 ± 0.29860 | 0.206106 | 84.118 | 18,802,626,472 |
| final 10% hybrid q3d6 | 5.8641 ± 0.29344 | 0.217780 | 85.098 | 19,147,716,088 |

Интерпретация без преувеличения:

- финальный hybrid лучше q3d6 baseline по PPL (`5.8641` против `5.9156`) и slightly лучше по same-top (`85.098` против `83.529`);
- frequency-only hybrid имел лучший KLD `0.206106`, но не улучшил heldout PPL (`5.9147`), поэтому не был выбран;
- финальный hybrid заметно ближе к BF16 teacher по paired KLD/same-top, чем KarLex (`0.217780/85.098` против `0.303424/80.000`);
- по full heldout PPL финальный hybrid всё ещё хуже KarLex (`5.8641` против `5.6884`);
- до BF16 teacher качество не восстановлено (`5.8641` против `5.4098`).

Transparent dev screen, не closed benchmark: final hybrid `17/18`; KarLex `16/18`; q3d6 `16/18`. Единственный провал final hybrid — `math_train` (получено `108`, ожидалось `75`). Это только слабый сигнал, не доказательство превосходства.

## 7. Speed на Windows/RX570

Controlled benchmark methodology после аудита: 3 разных типа заданий, 3 повтора каждого, 256 completion tokens на запрос, одинаковые context2048/parallel1/threads4/affinity logical processors 0-3 (два физических ядра + SMT), server API, final accepted completion tokens only. Отдельно записаны TTFT, decode-after-TTFT, end-to-end, process memory и physical disk counters. Physical disk counter является whole-device upper bound и не является exact per-process attribution.

Измеренный финальный hybrid, CPU-only, AVX2 runtime, cache-controlled rerun:

- valid 256+ completions: `9/9`
- decode-after-TTFT mean: `4.911146518546596` tok/s; warm repeat1-2 mean `5.117216114188233` tok/s
- end-to-end mean: `4.321240964660116` tok/s; warm repeat1-2 mean `4.558836329204277` tok/s
- TTFT mean: `7.409568244452304` s
- server prompt mean: `9.367320946140941` tok/s
- peak RSS: `13,439,676,416` bytes
- peak private bytes: `3,199,844,352` bytes
- physical disk read total delta: `15,336,198,656` bytes за 9 запросов
- physical disk mean per request: `1,665,606,997.3` bytes

Артефакт rerun: `results/boom_final/windows_rx570/rx570_hybrid_final_cpuonly_avx2_bench256_rerun.json`. Первый прогон `6.098050` tok/s сохранён как artifact, но не используется как основной claim: rerun показал, что он был частично завышен page-cache/temporal состоянием.

Fair AVX2 comparison на одном Windows/RX570 host, одинаковых vision/mmproj, affinity logical processors 0-3, `t=4`, `c=2048`, CPU-only:

| модель, AVX2 CPU-only + vision | decode tok/s all | decode warm r1-2 | end-to-end all | peak RSS, bytes |
|---|---:|---:|---:|---:|
| final hybrid rerun | 4.911147 | 5.117216 | 4.321241 | 13,439,676,416 |
| q3d6 control | 5.103272 | 5.410376 | 4.486577 | 13,958,946,816 |
| KarLex IQ1_S + mmproj | 4.138931 | 4.262060 | 3.702993 | 12,082,339,840 |

Вывод без завышения: final hybrid быстрее vision-matched KarLex на `18.66%` all-repeat decode (`+20.06%` warm-only), q3d6 быстрее KarLex на `23.29%` all-repeat decode (`+26.94%` warm-only). При этом final hybrid примерно на `5.42%` медленнее q3d6 warm-only. Преимущество над KarLex остаётся measured, но оно меньше первоначально сообщённого и не является доказательством quality parity.

Предыдущие controlled controls на старом scalar Windows runtime:

| модель/режим | decode tok/s | end-to-end tok/s | TTFT, s |
|---|---:|---:|---:|
| q2opt CPU-only | 4.886998 | 4.371863 | 6.202356 |
| KarLex CPU-only | 5.301114 | 4.668111 | 6.603872 |
| q3d6 CPU-only | 6.193123 | 5.397777 | 6.150277 |
| KarLex Vulkan cache0 | 4.364258 | 3.993350 | 5.484217 |
| q3d6 Vulkan cache0 | 4.928575 | 4.470595 | 5.415389 |

В доступных контрольных измерениях AVX2 не дал KarLex ускорения (`4.1389` vision-matched против старого scalar `5.3011` decode), что согласуется с memory/weight-streaming характером bottleneck. Это не formally isolated ISA experiment, потому что прогоны не были полностью interleaved; кроме того, scalar/AVX2 сравнения не полностью одинаковы по vision profile и cache state.

Final hybrid Vulkan cache0 validation завершена на RX570: `9/9` valid 256-token completions, decode `4.702515` tok/s, end-to-end `4.247732` tok/s, TTFT `6.025022` s, peak process dedicated GPU memory `3,118,354,432` bytes = `2.90419GiB`. Это проходит strict VRAM budget `<=3GiB` по process-dedicated telemetry, но Vulkan медленнее cache-controlled CPU-only rerun (`4.7025` против `4.9111` all-repeat decode tok/s) и требует больше private memory (`5.33GB` против `3.20GB`). Поэтому рекомендуемый practical mode на этой машине — CPU-only AVX2, а Vulkan остаётся рабочим GPU-capable режимом с доказанным VRAM3 telemetry.

Артефакт: `results/boom_final/windows_rx570/rx570_hybrid_final_vulkan_cache0_avx2_bench256.json`.

## 8. Почему strict SSD/RAM/SPEED100 физически не достигнуты

При цели `100 tok/s` и SSD cap `100MB/s` бюджет составляет всего `1MB/token`. Измеренный routing active-byte accounting для Qwen4-35B-A3B:

- corrected q3d6 logical active weight ledger: `2107.536 MiB/token`, of which routed experts at top8 are `412.500 MiB/token` and non-routed dense/output/router/PLE projection traffic is about `1695.036 MiB/token`;
- integrated attnqkvq3+MTP ledger: `2011.911 MiB/token`; densemix transplant diagnostic ledger: `1787.399 MiB/token`;
- ideal 1-bit routed expert read alone remains orders of magnitude above the strict `1MB/token` SSD-derived budget even before dense/output/shared traffic.

Даже совершенное 1-bit представление routed experts не приближается к `1MB/token`. Offline byte-weighted Belady oracle на реальных трассах дал десятки-сотни MB/token misses:

- 512MiB cache: примерно `98.58–146.53 MB/token` misses;
- 1536MiB cache: примерно `50.80–71.67 MB/token` misses.

Поэтому tuning обычного expert cache был прекращён в соответствии с требованием. Это не вопрос выбора LRU/LFU или размера cache: обязательный working set самой архитектуры слишком велик для заданного SSD/RAM budget.

На Linux strict-capped control (не RX570): KarLex при RAM2 + SSD100 + 2CPU дал `0.06 tok/s` в одном реальном 8-token request; cache0 читал `49.63GB` и не завершался за 360s. Это подтверждает collapse под joint caps.

На Windows final controlled run peak RSS был `14.83GB`. RSS не является strict PSS/page-cache attribution и не используется как RAM pass. Private bytes были `3.21GB`, уже выше RAM2 даже без полного cache attribution. Таким образом RAM2 является measured fail для текущего execution layout, а не просто unverified.

## 9. VRAM, CPU и установленный размер

- Физическая карта подтверждена как RX570 8GB через Vulkan heaps `7.75GiB + 256MiB` и DXGI `8,531,038,208` bytes. WMI `AdapterRAM=4GB` был uint32 artifact.
- Strict model VRAM budget остаётся `<=3GiB`.
- Для final hybrid Vulkan cache0 измерен peak process dedicated telemetry `3,118,354,432` bytes = `2.90419GiB`; это ниже strict `3GiB` (`3,221,225,472` bytes). CPU-only всё равно быстрее.
- В CPU-only AVX2 benchmark final hybrid telemetry показала `1,199,005,696` bytes GPU dedicated, хотя вычисления были `-ngl 0`; вероятная причина — инициализация/backend buffers Vulkan runtime. Это не используется как доказательство оптимального GPU execution.
- CPU benchmark использовал 4 logical threads на logical processors 0-3, что соответствует двум физическим ядрам + SMT. Это разумная практическая интерпретация `<=2 physical cores`, но formal SMT/affinity proof остаётся менее строгим, чем hardware isolation.

Минимальный installed footprint:

- model payload: `19,761,910,616` bytes;
- Release binaries directory `E:\qwen4-boom-llama.cpp-build-avx2\bin\Release`: `70,935,552` bytes;
- runtime scripts zip: `476,350` bytes, SHA256 `7de808ceace0569b7f65ae03e9b5385d1d819ce845fef3a2d24e544afa271e6f`;
- итого минимально необходимое measured файловое footprint: `19,832,906,896` bytes;
- запас до decimal 20GB: `167,093,104` bytes.

Это не включает Windows/драйверы/Vulkan system runtime, исходники llama.cpp, build objects, экспериментальные старые модели и research artifacts. Поэтому strict `INSTALLED_SIZE20` зависит от точной трактовки системных зависимостей; model payload безусловно проходит.

## 10. Vision

Q8 mmproj совместим и переиспользован. Финальный Windows/RX570 smoke завершён: `PASS_REAL_API_SMOKE` и `PASS_REAL_VISION_REQUEST`. API smoke прошёл text/code/ru/pl completions. Vision request на synthetic image вернул: `Dominant colors: red, blue, white. Contains text: Yes.`; completion tokens `17`, wall `8.753s`. Это доказывает реальное выполнение mmproj+model на целевой машине, но не является ChartQA/DocVQA/TextVQA quality benchmark.

Артефакты: `results/boom_final/windows_rx570/hybrid_final_ACTUAL_GENERATION.json`, `results/boom_final/windows_rx570/hybrid_final_VISION_SMOKE.json`.

## 11. Parallel 10

Bounded real Windows/RX570 test завершён: сервер запущен с `--parallel 10`, `-c 20480`, 10 слотов по 2048 context; `10/10` short sentinel requests completed, `0` errors, no foreign sentinel leaks, no missing own sentinel. Это честный short isolation pass, но не sustained long-workload proof.

Measured details: aggregate end-to-end `2.74875` tok/s, per-request average `0.27693` tok/s, TTFT p50 `39.009s`, wall to last completion `63.301s`, peak RSS `12,503,523,328` bytes, total accepted completion tokens `174` при max64/request. Низкая aggregate speed подтверждает, что parallel execution не решает memory/weight-streaming bottleneck. Артефакты: `results/boom_final/windows_rx570/hybrid_final_PARALLEL_ISOLATION.json`, `hybrid_final_PARALLEL_BENCH.csv`.

Owner backlog layout-specific warning: q4_0 K/V plus indexer ledger on actual layout is `7200 B/token` per active sequence plus recurrent state, corresponding to about `0.879 GiB` at 128Ki and `7.031 GiB` at 1Mi per sequence. Tensor-derived BF16 architecture upper reference from the GGUF layout is `23,040 B/token` per sequence (`20,480` K/V + `2,560` indexer), or `2.812 GiB` at 128Ki and `22.5 GiB` at 1Mi. These are different layout/precision references, not a universal constant, and neither is included in logical weight active bytes. Both are hard warnings for strict RAM/VRAM/context/concurrency feasibility: long-context KV/indexer state must be explicitly placed/compressed/offloaded in any candidate design rather than assumed free.

## 12. MTP/speculative decoding

Integrated MTP без дублирования embeddings/output был реализован и загружался из одного GGUF, но не принят:

- fixed integrated MTP decode: `6.609` tok/s;
- server-adaptive MTP: `5.610` tok/s;
- external full-vocab draft: `5.772` tok/s;
- no-spec target на q3d4 control: `7.298` tok/s;
- exact token-sequence identity не выполнялась: controlled 256-token content hashes отличались от deterministic target во всех типах заданий.

Вывод: NextN tensors удалены из текущего fallback artifact, MTP отключён. `SPEC_EXACT` честно считается failed для текущего implementation; default exact execution не использует speculation.

Дополнительный audit 2026-12-12 после owner update:

- локальная MTP head не является устаревшей: range-download только MTP tensors показал точное совпадение с текущим HF commit `c93e56b88723044caa5fb44d752795e41f7a0cc8` ("Update MTP weights (1207)") для `9/9` dominant direct matrices (`1,688,207,360` compared bytes, включая routed/shared expert tensors, attention projections и exact concatenated `eh_proj`) и `9/9` small norms после documented BF16→F32/+1 GGUF transform. Полный teacher повторно не скачивался. Артефакты: `results/boom_final/mtp_1207_exact_audit.json`, `runtime/boom_final/tools/audit_mtp_1207_exact.py`.
- native integrated `draft-mtp` на small CPU diagnostic всё ещё не проходит exact token IDs: только `1/3` prompt совпал полностью с no-spec target, хотя draft acceptance был высоким (`48/71`, `46/73`, `36/89`). Повтор специально с `--spec-draft-n-max 1 --spec-draft-n-min 1` дал тот же результат `1/3` exact (`29/33`, `30/32`, `25/37` accepted), значит это не просто слишком длинный draft block. Это implementation/numerics failure, а не evidence устаревшей MTP head. Первоначальное объяснение только batch-shape numerics было проверено и ослаблено: isolated Q3_K CPU matmul batch1/batch2/batch4 совпал bitwise, а no-spec q3d6 server control с `b2048/ub512` против `b64/ub64` дал exact identical token IDs `3/3` на 32 tokens. Это не universal proof для всех backends, но показывает, что простое «batch sizes всегда меняют результат» не объясняет наблюдаемый MTP mismatch. Позднее выяснилось, что прежние isolated matmul controls были слишком узкими: incremental/prefill end-to-end controls показали batch/order-dependent numerics в broader execution path; см. checkpoint после `812529d` ниже. Артефакты: `results/boom_final/integrated_mtp_exact_1207_smallcpu.json`, `results/boom_final/integrated_mtp_exact_nmax1_smallcpu.json`, `results/boom_final/q3d6_batch_shape_determinism.json`.
- server `/metrics` sweep на 128 greedy tokens показал реальную амортизацию full target scans: nmax1 — `70` decode batches на `128` output tokens (`1.83` token/scan, draft tokens/output `0.531`, acceptance/draft-token `0.868`); nmax2 — `54` (`2.37` token/scan, draft/output `0.750`, acceptance `0.781`); nmax3 — `50` (`2.56`, draft/output `0.938`, acceptance `0.658`); nmax5 — `45` (`2.84`, draft/output `1.188`, acceptance `0.553`). Это measured scan/acceptance evidence, но не RX570 speed proof. Артефакт: `results/boom_final/integrated_mtp_metrics_sweep_smallcpu.json`.
- active-traffic model на exact tensor sizes показывает ключевой bottleneck MTP: full-vocab output head (`354,123,776` bytes) читается для каждого draft token. Оценочная стоимость одного MTP draft token в текущем integrated artifact — `412,621,824` bytes включая output head, nonexpert MTP dense `47,684,608` и active routed experts `10,813,440`. Из-за этого оптимум по estimated active bytes находится около nmax2 (`~36%` reduction против normal), а не при очень длинных drafts. Это analytical model, не speed claim. Артефакт: `results/boom_final/mtp_active_traffic_model.json`.

Новый независимый batch-invariance checkpoint после commit `812529d`:

- reference CPU kernels (`GGML_CPU_USE_REF=1`) дали exact incremental-vs-prefill `3/3` short и `2/2` natural long-context controls.
- selective research environment `GGML_CPU_DISABLE_LLAMAFILE/TILED_MM/TILED_MMID/SPLIT_FA/TILED_FA=1` дал exact `2/2` natural long-context controls; short exactness `3/3` уже достигалась первыми тремя controls.
- integrated full-vocab `draft-mtp` дал exact token/content `3/3` для nmax1 и nmax2 только под short selective controls.
- это small-CPU evidence и correction/continuation of previous batch-shape analysis, not robust acceptance or RX570 proof. Независимый owner audit дополнительно ограничивает вывод: five controls пока pass only two long reference prefill replays и не доказывают MTP exactness или same default reference; three-control path fails one long replay. До attribution first divergent op или enabling MTP нужны fixed token IDs plus exact binary/flags/checkpoint hashes. Оно не отменяет measured resource/speed failures, но показывает перспективный путь для Devin4: сначала batch/order-invariant kernels, затем exact MTP speed.

Артефакты: `results/boom_final/kernel_invariance/decision.json`, raw JSON в `results/boom_final/kernel_invariance/`, `runtime/boom_final/patches/llama-cpu-batch-invariance-controls.patch`.

## 12a. Интеграционные active-byte diagnostics после `812529d`

Исправлен ledger: `blk.40` MTP/NextN является resident draft и не считается target-trunk scan per accepted output token; dense PLE projections учитываются per-token, sparse PLE gather учитывается logical row bytes; для hybrid packed PLE q1/q2 состав теперь парсится exact из QPLEH01 header (`10%` q2 rows, `316.8` logical B/token), а scattered direct-I/O amplification указан отдельно analytical-only (`~8.5 KiB/token` при 512B alignment, `~65.8 KiB/token` при 4096B). Corrected logical active estimates без KV/scratch/physical amplification:

| кандидат | logical active weight bytes/token | package+mmproj bytes | measured quality status |
|---|---:|---:|---|
| q3d6 noNextN baseline | 2107.536 MiB | 19,409,902,624 | PPL 5.9156, KLD 0.215371 |
| q3d6/hybrid packed-PLE fallback | 2107.536 MiB | 19,761,910,616 | PPL 5.8641, KLD 0.217780 |
| integrated attnqkvq3 + MTP | 2011.911 MiB | 19,703,349,088 | PPL 5.9754, KLD 0.221005 |
| densemix1 transplant diagnostic | 1787.399 MiB | 19,467,931,488 | PPL 6.0054, KLD 0.245693 |
| densemix2 hybrid-PLE transplant diagnostic | 1787.399 MiB | 19,819,939,520 | PPL 5.9003, KLD 0.241962 |

Densemix candidates — integration diagnostics, не accepted quality candidates. Densemix1 показывает measured tradeoff: 11.2% less logical active bytes than integrated, but worse PPL/KLD. Densemix2 improves PPL relative to densemix1/q3d6 (`5.9003` против `6.0054/5.9156`) and stays inside the 20B package gate with only `180,060,480` bytes spare, but paired teacher KLD remains materially worse (`0.241962`) than q3d6 (`0.215371`), hybrid fallback (`0.217780`) and integrated (`0.221005`). Therefore neither densemix candidate is selected. Exact packed-PLE correction makes densemix2 `1,874,223,932.8` logical B/token versus densemix1 `1,874,223,904.0`; rounded MiB remains `1787.399` for both. Manifests/ledgers: `results/boom_final/densemix1_quant_manifest.json`, `densemix2_quant_manifest.json`, `PARETO_QUALITY_BYTES_ACTIVE.json`, `hybrid_fallback_activebytes_v3.json`.
- decisive numerics control: generic `ngram-simple` speculative verification тоже даёт exact token IDs только `1/3` (`firstdiff 20/64/27`), значит mismatch не специфичен для MTP head. Более сильный control без speculative вообще: если первые 32 generated tokens подать обратно как prefill одним batch и сравнить continuation с incremental generation, exact только `1/3` (`firstdiff 0/32/1`). Это прямое end-to-end доказательство, что текущие kernels/model execution не bitwise batch/incremental invariant. Поэтому strict exact-ID speculative decoding невозможен на текущем execution path независимо от качества draft; нужен batch-invariant kernel/verification design. `-fa off` не исправляет контроль (`1/3`, firstdiff `0/32/26`), значит это не только flash-attention kernel. Token-array input control exact `3/3`, поэтому incremental/prefill mismatch не artefact подачи prompt tokens. Isolated `ggml_mul_mat` q2_K/q3_K/q4_K/q5_K/q6_K/q8_0 batch1/2/4 bitwise exact even with 8 threads, поэтому источник — не generic quantized matmul, а комбинация attention/recurrent/conv/other graph execution numerics. Артефакты: `results/boom_final/ngram_spec_exact_smallcpu.json`, `results/boom_final/incremental_vs_prefill_smallcpu.json`, `results/boom_final/incremental_vs_prefill_faoff_smallcpu.json`.
- upstream llama.cpp commits `a105b1924` и `0a069810e` показывают, что локальный pinned qwen4exp MTP graph был старой версии: `eh_proj` должен быть одним matmul over all streams/tokens, а `nextn.hnorm` — один RMS over full `hc*n_embd`, not per-stream. Эти исправления применены локально как research patch, но exact IDs всё равно `1/3` из-за общей batch/incremental non-invariance; они остаются полезны для correct draft semantics/acceptance, не как exactness fix.
- external reduced32k MTP draft был проверен строже на 3 deterministic prompts/64 tokens: exact token IDs `0/3` и exact content `0/3`; ранняя одно-prompt byte-identical проверка была недостаточной и отклоняется как evidence. Divergence маленькие/semantic-near, но strict exactness fail. Пакетная оценка остаётся полезной: q3d6 `18,795,708,096` + rv32 draft `503,115,744` + mmproj `614,194,528` = `19,913,018,368` bytes, запас `86,981,632` до 20GB; final hybrid + тот же draft уже `20,265,026,360`, не проходит. Артефакт: `results/boom_final/external_rv32_mtp_exact_smallcpu.json`.
- integrated MTP artifact может уместиться в package budget: current research integrated GGUF `19,089,154,560` bytes + mmproj `614,194,528` = `19,703,349,088` bytes, оставляя `296,650,912` bytes до decimal 20GB. Это не release candidate и не quality pass.

## 13. Expert working-set reduction

Fast exact-packed MRCA falsification pilot 2026-12-12 (layer10, реальные BF16 activations, все256 experts, exact ggml Q2_K/Q3_K/Q4_K packing без imatrix, byte-exact quota 13 q4-upgrades +17 q2-downgrades): uniform Q3 baseline local mixture rel loss train/val/test `0.03917/0.03862/0.03597`; exact greedy MRCA `0.02216/0.03415/0.02564`; independent weighted control `0.02554/0.03516/0.02503`; frequency control `0.02316/0.03574/0.02896`; random median ухудшал baseline. MRCA выигрывает independent на train и val, но проигрывает на test (`0.02564` против `0.02503`), поэтому signed covariance сам по себе не принят; mixed-bit allocation остаётся перспективным, MRCA не получает large compute. Артефакт: `results/boom_final/mrca/mrca_l10_exact_pilot.json`.

Проверены независимые направления:

- fixed top-k4/top-k6 в eager research сохраняли часть transparent screen, но были слишком медленными или недостаточно доказанными;
- hot-tier hard masks разрушали качество (`M32 hard`: `0/18`);
- escape `M32 tau=0.5` сохранял `16/18`, но cache misses оставались около `98.7MB/token`;
- selective top-k k4/k8 реально ускорялся в runtime, но heldout PPL ухудшился до `7.2696` против `5.8873` у k8 high-q baseline; отклонён;
- k6/k8 был менее разрушительным, но не дал достаточного quality/speed основания для release.

Следовательно, рабочий набор экспертов пока не удалось сократить без measured деградации интеллекта. Это остаётся главным исследовательским препятствием.

## 14. Сравнение с конкурентами

Практический конкурент — KarLex IQ1_S, потому что LAMQ mobile/CUDA configurations не проходят размер/память/скорость на целевой платформе.

Финальный hybrid по сравнению с KarLex:

- языковая модель меньше на `145,694,824` bytes (`19,147,716,088` против `19,293,410,912`);
- paired BF16-teacher fidelity лучше: KLD `0.217780` против `0.303424`, same-top `85.098%` против `80.000%`;
- heldout PPL хуже: `5.8641` против `5.6884`;
- transparent dev screen лучше на tiny non-proof screen: `17/18` против `16/18`;
- controlled RX570 AVX2 CPU-only speed выше vision-matched KarLex: decode `4.911` против `4.139` tok/s (`+18.66%` all-repeat; `+20.06%` warm-only), end-to-end `4.321` против `3.703` tok/s;

Вывод: final hybrid является лучшим собственным компактным практическим кандидатом по teacher-fidelity/size, но не доказан как строго лучше KarLex по всем качественным метрикам. Нельзя честно объявить полное competitor superiority.

## 15. Что сохранено как fallback

- KarLex остаётся рабочим control/fallback и не удалён.
- q3d6 release-A candidate остаётся воспроизводимым fallback: release `boom-final-20261212-a`, SHA256 `803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2`.
- q2opt release-B candidate остаётся воспроизводимым, но не является рекомендуемым из-за size/speed/quality tradeoff.
- Финальный рабочий artifact не перезаписывает старые пользовательские файлы.

## 16. Точный gate ledger

| gate | статус | измеренное основание |
|---|---|---|
| MODEL_SIZE20 | PASS | payload `19,761,910,616 / 20,000,000,000` bytes |
| INSTALLED_SIZE20 | PARTIAL/interpretation-dependent | minimal measured files `19,832,906,896`, без системных зависимостей/build scratch |
| RUNNABLE_OFFLINE_FULL | PARTIAL PASS | exact Windows hash + smoke `391`; full clean-directory validation not complete |
| QUALITY_ORIGINAL_NONINFERIOR | FAIL | final PPL `5.8641` vs BF16 teacher `5.4098` |
| QUALITY_ORIGINAL_SUPERIOR | FAIL | нет превосходства над BF16 teacher |
| QUALITY_BASE/KarLex parity | MIXED/FAIL | better teacher KLD/same-top, worse heldout PPL |
| SPEED100_RX570_SINGLE | FAIL | current streamed RX570 warm diagnostic `2.22-2.34` tok/s; older nonstreamed AVX2 decode `4.911` tok/s used unsafe high-RSS layout; both orders below `100` |
| RAM2 | FAIL/strict unverified | best tiny streamed 32-token resident candidate `692.8 MiB` is not final/synchronized; older nonstreamed fallback had RSS `12-13+ GiB`; strict file-backed/cache/VRAM backing attribution unresolved |
| VRAM3 | PARTIAL/UNVERIFIED | streamed lazy diagnostic device model+context+compute `2.731 GiB` with 1GiB MoE cache; only ~269MiB nominal margin and no full driver/system-wide attribution |
| CPU2 | PARTIAL | 4 logical threads pinned to logical CPUs 0-3, interpreted as 2 physical cores + SMT |
| SSD100 | FAIL | strict cap collapse measured on Linux; Windows physical disk traffic far above `1MB/token` budget |
| VISION | MEASURED FUNCTIONAL PASS | real synthetic-image request passed on RX570; quality benchmark not run |
| CONTEXT128K | FAIL for joint RAM2/UNVERIFIED standalone | owner q4 KV+indexer layout arithmetic alone `0.879 GiB`/sequence before weights/recurrent overhead; older runtime BF16 context estimate `3.19 GiB`; compact layout required |
| CONTEXT1M | FAIL for joint RAM2/UNVERIFIED standalone | owner q4 KV+indexer layout arithmetic alone `7.031 GiB`/sequence before weights/recurrent overhead; older runtime BF16 estimate `25.06 GiB`; incompatible with strict memory |
| PARALLEL10_ACTIVE | MEASURED SHORT PASS / LONG UNVERIFIED | 10/10 short sentinel requests completed with no cross-talk; aggregate only `2.749` tok/s |
| SPEC_EXACT | UNPROVEN ON TARGET, disabled by default | controlled fixedsplit/exactfull cloud CPU integrated/external MTP exact `3/3` short controls, but RX570/default-kernel/long-context parity open and measured speed break-even/negative |
| JOINT_PROFILE | FAIL | RAM/SSD/speed combination not met |
| COMPETITOR_PARETO | PARTIAL | smaller + better teacher fidelity than KarLex, worse heldout PPL |

## 17. Независимый audit и очистка локального диска

Независимый read-only audit `E:/qwen4-boom-assistant/audit.py` выполнен до и после очистки. После удаления только созданных assistant экспериментальных весов логически освобождено `41,687,828,800` bytes; audit подтвердил рост свободного места на E: с `72.90GiB` до `111.72GiB` и сокращение large-file logical bytes с `80,743,150,328` до `39,055,321,528`. Удалены: незавершённый `fused-q2k-speed` copy `3,598,712,832` bytes, superseded q2opt `19,293,407,872` bytes после проверки release-B recovery, superseded q3d6 `18,795,708,096` bytes после проверки release-A recovery и сохранения benchmark artifacts. Сохранены final hybrid release-C candidate, KarLex fallback/control, vision mmproj, runtime/build/sources и все результаты тестов. Манифест: `results/boom_final/cleanup/local_windows_cleanup_manifest.json`; audit after: `results/boom_final/windows_rx570/karoX_independent_audit_after_cleanup.txt`.

## 17. Практическая рекомендация

Использовать release C как текущий лучший компактный own candidate, если нужен локальный vision-capable Qwen4-35B-A3B derivative на этой машине и приемлема скорость около `4–5 tok/s` end-to-end/decode. Не использовать его как доказанную замену оригинального BF16 по качеству и не заявлять strict mission pass.

Если приоритет — максимальная heldout PPL при том же классе размера, KarLex пока остаётся сильным fallback. Если приоритет — teacher-fidelity/own artifact/меньший размер, выбирать release C.

## 18. Главные воспроизводимые артефакты

- `results/boom_final/windows_rx570/hybrid_final_download.log` — exact Windows download/hash proof
- `results/boom_final/windows_rx570/hybrid_final_avx2_smoke.log` — smoke `391`
- `results/boom_final/windows_rx570/rx570_hybrid_final_cpuonly_avx2_bench256_rerun.json` — cache-controlled 256x3 final benchmark
- `results/boom_final/windows_rx570/rx570_karlex_cpuonly_avx2_mmproj_bench256.json` — vision-matched KarLex AVX2 control
- `results/boom_final/windows_rx570/karoX_independent_audit_after_cleanup.txt` — independent post-cleanup audit
- `results/boom_final/cleanup/local_windows_cleanup_manifest.json` — exact local cleanup ledger
- `results/boom_final/windows_rx570/qwen4-boom-release-manifest.json` — exact release manifest copy
- `results/boom_final/own_quant_matrix/OWN_QUANT_MATRIX.json` — полная measured matrix экспериментов
- `runtime/boom_final/ready_profile.json` — machine-readable final profile

Нельзя выдавать fabricated pass: любые пункты, помеченные UNVERIFIED/PARTIAL/FAIL, нельзя округлять до PASS.

## Devin3 bounded-runtime integration review, 2026-12-12

Accepted into the integration branch as a diagnostic evidence package, not as Windows runtime proof. The handoff validator passes, Python bounded-runtime tests pass 7/7 in the merged staging tree after adding the missing `psutil` dependency, and the llama.cpp bounded-I/O patch applies cleanly against the pinned local tree. The evidence remains cloud Linux/synthetic only. It does not yet prove Windows Job Object enforcement, RX570/Vulkan budgets, file-backed resident/page-cache attribution, physical SSD sector attribution, physical-core topology, compact-QSA runtime layout, full-model exactness, or speed. It is useful infrastructure for the future guarded Windows probe, but the original strict gates remain open.

## Strict streaming feasibility arithmetic, 2026-12-12

Analytical first-order arithmetic is recorded in `results/boom_final/STRICT_STREAMING_FEASIBILITY_ARITHMETIC.json`. At `100 MB/s` and `100 output tok/s`, the entire physical SSD budget is only `1 MB/output token`. Even if dense/output/router/PLE/KV state were free or resident, routed expert traffic alone does not fit at current measured small-diagnostic MTP amortization (`1.83-2.37` output tokens per target scan) except for extreme quality-unproven design points such as about width128 at <=2.5 bpw or width256 at <=1.25 bpw. This is not quality or speed evidence. It means strict gates require simultaneous dense-resident reduction, dynamic/low-bit routed execution, robust exact multi-token verification, and near-1x physical read efficiency; no current candidate is close to RELEASE_GO.

## Final acceptance matrix, 2026-12-12

`results/boom_final/FINAL_ACCEPTANCE_MATRIX.json` is now the machine-readable gate index. It confirms NO_RELEASE_GO: package size and model identity pass only in fallback/partial scope; VRAM, CPU, offline packaging, short parallel isolation and vision are partial; RAM, SSD, speed, BF16 quality, 128K-1M context and exact MTP remain blocking or unproven under the simultaneous original acceptance profile.
