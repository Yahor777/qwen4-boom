# Qwen4-Boom FINAL: честное решение о выпуске

Дата измерений: 2026-12-12. Целевая Windows-машина: Ryzen 5 5600, Radeon RX 570 8GB, 24GB RAM, диск E:. Исследовательская CUDA-машина: Tesla T4; результаты T4 ниже никогда не выдаются за результаты RX570.

## 1. Итоговый статус

**Решение: BEST_PARTIAL, не RELEASE_GO.**

Собран и проверен реальный рабочий комплект Qwen4-Boom на базе именно Qwen4-35B-A3B. Это не переименованная KarLex: языковые весы локально конвертированы из fused BF16, квантованы собственной sensitivity/BF16-imatrix схемой, PLE-таблица упакована собственным гибридным QPLEH01 codec, NextN/MTP-тензоры удалены после измеренного провала exactness/speed. Runtime использует pinned llama.cpp `59b716523f1ba73be12a9f0f51eb4c072b7fa523` плюс обязательный локальный patch `runtime/boom_final/patches/llama-qwen4exp-boom-runtime.patch`.

Комплект реально скачивается, проходит exact SHA256 на Windows, запускается и отвечает `391` на smoke `17 x 23`. Однако главные strict gates миссии не выполнены: 100 tok/s, RAM 2GiB, SSD 100MB/s в совместном профиле, качество не хуже оригинального BF16, 128K/1M context и 10 активных параллельных запросов. Поэтому честный статус не может быть RELEASE_GO.

## 2. Финальный выбранный артефакт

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

## 3. Как скачать и запустить на Windows

Из чистого checkout репозитория `Yahor777/qwen4-boom` в PowerShell:

```powershell
.\download.ps1
.\build.ps1
.\smoke.ps1
.\start.ps1
```

Текущие defaults уже указывают на release `boom-final-20261212-c` и manifest SHA256 выше. Рекомендуемая рабочая директория на проверенной машине: `E:\qwen4-boom-final`; веса: `E:\qwen4-boom-models`; AVX2 build: `E:\qwen4-boom-llama.cpp-build-avx2`.

Важная поправка runtime: первоначальный Windows CMake build был ошибочно собран с `GGML_AVX=OFF` и `GGML_AVX2=OFF`. Отдельный build был собран с `GGML_NATIVE=OFF`, `GGML_AVX2=ON`, `GGML_BMI2=ON`. В сгенерированном MSVC project проверены compile definitions `GGML_AVX2`, `GGML_FMA`, `GGML_F16C`, `GGML_BMI2`. Все финальные controlled speed numbers ниже относятся именно к этому AVX2 runtime, если не указано обратное.

`build.ps1` в репозитории теперь передаёт `-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_BMI2=ON`, чтобы не воспроизводить scalar build.

## 4. Что именно является собственным улучшением

1. Собственный quantization allocation: q3_K experts, dense q6, BF16 teacher imatrix. Большой q2-derived imatrix был отвергнут после measured regression.
2. Собственный real packed PLE codec QPLEH01 внутри GGUF: большинство строк Q1, выбранные sensitive/frequency rows optimized Q2. Это не симуляция: codec реально читается patched runtime, модель запускается, downstream PPL/KLD измерены.
3. Optimized signed-scale Q2 scan: независимо воспроизведён почти тот же optimum, что у KarLex PLE Q2; exact match `310,805,448 / 320,007,168` blocks (`97.1245%`) для полного optimized Q2 blob.
4. Frequency-aware/error-sensitive hybrid PLE: final selected 10% hybrid. Frequencyscore и forced-q2 selection совпали на `16,000,295 / 16,000,358` rows (`99.999606%`).
5. Fused routed expert execution и fused gate/up прототипы были реализованы и измерены, но не включены в финальный artifact, потому что measured candidates не дали одновременно качество и скорость лучше выбранного q3d6/hybrid варианта.
6. Integrated MTP без дублирования embedding/output был реализован, но отключён и затем удалён из финального файла после measured failure: последовательности token IDs не совпадали с target и реального ускорения не было.
7. Selective top-k runtime был реализован и измерен. k4/k8 ускорялся, но heldout PPL деградировал до `7.2696`; k6/k8 тоже не стал release-quality оптимизацией. Он не включён в финальный artifact.
8. Обычный cache tuning был прекращён после offline Belady oracle: даже oracle не приближается к `1MB/token`.

## 5. Качество: точные измеренные числа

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

## 6. Speed на Windows/RX570

Controlled benchmark methodology после аудита: 3 разных типа заданий, 3 повтора каждого, 256 completion tokens на запрос, одинаковые context2048/parallel1/threads4/affinity logical processors 0-3 (два физических ядра + SMT), server API, final accepted completion tokens only. Отдельно записаны TTFT, decode-after-TTFT, end-to-end, process memory и physical disk counters. Physical disk counter является whole-device upper bound и не является exact per-process attribution.

Измеренный финальный hybrid, CPU-only, AVX2 runtime:

- valid 256+ completions: `9/9`
- decode-after-TTFT mean: `6.098050058095005` tok/s
- end-to-end mean: `5.268141116002141` tok/s
- TTFT mean: `6.927441644443509` s
- server prompt mean: `10.382197619882165` tok/s
- startup: `9.266037099994719` s
- peak RSS: `14,825,832,448` bytes
- peak private bytes: `3,211,497,472` bytes
- physical disk read total delta: `8,905,091,072` bytes за 9 запросов
- physical disk mean per request: `983,850,211.6` bytes

Артефакт: `results/boom_final/windows_rx570/rx570_hybrid_final_cpuonly_avx2_bench256.json`.

Fair AVX2 comparison на одном Windows/RX570 host и одинаковых settings завершён:

| модель, AVX2 CPU-only | decode tok/s | end-to-end tok/s | TTFT, s | peak RSS, bytes | peak private, bytes |
|---|---:|---:|---:|---:|---:|
| final hybrid | 6.098050 | 5.268141 | 6.927442 | 14,825,832,448 | 3,211,497,472 |
| KarLex IQ1_S | 4.943666 | 4.397447 | 6.454222 | 12,757,999,616 | 1,989,783,552 |

Таким образом final hybrid в этом controlled AVX2 comparison быстрее KarLex на `23.35%` по decode-after-TTFT и на `19.80%` по end-to-end, одновременно занимая на `145,694,824` bytes меньше. Это реальное measured speed/size преимущество, но не доказательство quality parity: по heldout PPL KarLex лучше.

Предыдущие controlled controls на старом scalar Windows runtime:

| модель/режим | decode tok/s | end-to-end tok/s | TTFT, s |
|---|---:|---:|---:|
| q2opt CPU-only | 4.886998 | 4.371863 | 6.202356 |
| KarLex CPU-only | 5.301114 | 4.668111 | 6.603872 |
| q3d6 CPU-only | 6.193123 | 5.397777 | 6.150277 |
| KarLex Vulkan cache0 | 4.364258 | 3.993350 | 5.484217 |
| q3d6 Vulkan cache0 | 4.928575 | 4.470595 | 5.415389 |

В доступных контрольных измерениях AVX2 не дал KarLex ускорения (`4.9437` против старого scalar `5.3011` decode), что согласуется с memory/weight-streaming характером bottleneck. Это не formally isolated ISA experiment, потому что прогоны не были interleaved; однако выигрыш final hybrid нельзя объяснить только флагом AVX2: scalar q3d6 уже показывал `6.1931` decode tok/s.

Final hybrid Vulkan cache0 validation завершена на RX570: `9/9` valid 256-token completions, decode `4.702515` tok/s, end-to-end `4.247732` tok/s, TTFT `6.025022` s, peak process dedicated GPU memory `3,118,354,432` bytes = `2.90419GiB`. Это проходит strict VRAM budget `<=3GiB` по process-dedicated telemetry, но Vulkan медленнее CPU-only (`4.7025` против `6.0981` decode tok/s) и требует больше private memory (`5.33GB` против `3.21GB`). Поэтому рекомендуемый practical mode на этой машине — CPU-only AVX2, а Vulkan остаётся рабочим GPU-capable режимом с доказанным VRAM3 telemetry.

Артефакт: `results/boom_final/windows_rx570/rx570_hybrid_final_vulkan_cache0_avx2_bench256.json`.

## 7. Почему strict SSD/RAM/SPEED100 физически не достигнуты

При цели `100 tok/s` и SSD cap `100MB/s` бюджет составляет всего `1MB/token`. Измеренный routing active-byte accounting для Qwen4-35B-A3B:

- dense always-active backbone: около `1777MB/token`;
- routed experts at top8: около `358MB/token`;
- ideal 1-bit routed expert read alone: около `120MiB/token` ещё до dense/output/shared traffic.

Даже совершенное 1-bit представление routed experts не приближается к `1MB/token`. Offline byte-weighted Belady oracle на реальных трассах дал десятки-сотни MB/token misses:

- 512MiB cache: примерно `98.58–146.53 MB/token` misses;
- 1536MiB cache: примерно `50.80–71.67 MB/token` misses.

Поэтому tuning обычного expert cache был прекращён в соответствии с требованием. Это не вопрос выбора LRU/LFU или размера cache: обязательный working set самой архитектуры слишком велик для заданного SSD/RAM budget.

На Linux strict-capped control (не RX570): KarLex при RAM2 + SSD100 + 2CPU дал `0.06 tok/s` в одном реальном 8-token request; cache0 читал `49.63GB` и не завершался за 360s. Это подтверждает collapse под joint caps.

На Windows final controlled run peak RSS был `14.83GB`. RSS не является strict PSS/page-cache attribution и не используется как RAM pass. Private bytes были `3.21GB`, уже выше RAM2 даже без полного cache attribution. Таким образом RAM2 является measured fail для текущего execution layout, а не просто unverified.

## 8. VRAM, CPU и установленный размер

- Физическая карта подтверждена как RX570 8GB через Vulkan heaps `7.75GiB + 256MiB` и DXGI `8,531,038,208` bytes. WMI `AdapterRAM=4GB` был uint32 artifact.
- Strict model VRAM budget остаётся `<=3GiB`.
- Для final hybrid Vulkan cache0 измерен peak process dedicated telemetry `3,118,354,432` bytes = `2.90419GiB`; это ниже strict `3GiB` (`3,221,225,472` bytes). CPU-only всё равно быстрее.
- В CPU-only AVX2 benchmark final hybrid telemetry показала `1,199,005,696` bytes GPU dedicated, хотя вычисления были `-ngl 0`; вероятная причина — инициализация/backend buffers Vulkan runtime. Это не используется как доказательство оптимального GPU execution.
- CPU benchmark использовал 4 logical threads на logical processors 0-3, что соответствует двум физическим ядрам + SMT. Это разумная практическая интерпретация `<=2 physical cores`, но formal SMT/affinity proof остаётся менее строгим, чем hardware isolation.

Минимальный installed footprint:

- model payload: `19,761,910,616` bytes;
- Release binaries directory `E:\qwen4-boom-llama.cpp-build-avx2\bin\Release`: `70,935,552` bytes;
- runtime scripts zip: `60,728` bytes, SHA256 `417747ee29d9468a473e9c9e2c5d6315b2d0620feac71fd6e48888208be9838d`;
- итого минимально необходимое measured файловое footprint: `19,832,906,896` bytes;
- запас до decimal 20GB: `167,093,104` bytes.

Это не включает Windows/драйверы/Vulkan system runtime, исходники llama.cpp, build objects, экспериментальные старые модели и research artifacts. Поэтому strict `INSTALLED_SIZE20` зависит от точной трактовки системных зависимостей; model payload безусловно проходит.

## 9. Vision

Q8 mmproj совместим и переиспользован. Финальный Windows/RX570 smoke завершён: `PASS_REAL_API_SMOKE` и `PASS_REAL_VISION_REQUEST`. API smoke прошёл text/code/ru/pl completions. Vision request на synthetic image вернул: `Dominant colors: red, blue, white. Contains text: Yes.`; completion tokens `17`, wall `8.753s`. Это доказывает реальное выполнение mmproj+model на целевой машине, но не является ChartQA/DocVQA/TextVQA quality benchmark.

Артефакты: `results/boom_final/windows_rx570/hybrid_final_ACTUAL_GENERATION.json`, `results/boom_final/windows_rx570/hybrid_final_VISION_SMOKE.json`.

## 10. Parallel 10

Bounded real Windows/RX570 test завершён: сервер запущен с `--parallel 10`, `-c 20480`, 10 слотов по 2048 context; `10/10` short sentinel requests completed, `0` errors, no foreign sentinel leaks, no missing own sentinel. Это честный short isolation pass, но не sustained long-workload proof.

Measured details: aggregate end-to-end `2.74875` tok/s, per-request average `0.27693` tok/s, TTFT p50 `39.009s`, wall to last completion `63.301s`, peak RSS `12,503,523,328` bytes, total accepted completion tokens `174` при max64/request. Низкая aggregate speed подтверждает, что parallel execution не решает memory/weight-streaming bottleneck. Артефакты: `results/boom_final/windows_rx570/hybrid_final_PARALLEL_ISOLATION.json`, `hybrid_final_PARALLEL_BENCH.csv`.

## 11. MTP/speculative decoding

Integrated MTP без дублирования embeddings/output был реализован и загружался из одного GGUF, но не принят:

- fixed integrated MTP decode: `6.609` tok/s;
- server-adaptive MTP: `5.610` tok/s;
- external full-vocab draft: `5.772` tok/s;
- no-spec target на q3d4 control: `7.298` tok/s;
- exact token-sequence identity не выполнялась: controlled 256-token content hashes отличались от deterministic target во всех типах заданий.

Вывод: NextN tensors удалены, MTP отключён. `SPEC_EXACT` честно считается failed для MTP; default exact execution не использует speculation.

## 12. Expert working-set reduction

Проверены независимые направления:

- fixed top-k4/top-k6 в eager research сохраняли часть transparent screen, но были слишком медленными или недостаточно доказанными;
- hot-tier hard masks разрушали качество (`M32 hard`: `0/18`);
- escape `M32 tau=0.5` сохранял `16/18`, но cache misses оставались около `98.7MB/token`;
- selective top-k k4/k8 реально ускорялся в runtime, но heldout PPL ухудшился до `7.2696` против `5.8873` у k8 high-q baseline; отклонён;
- k6/k8 был менее разрушительным, но не дал достаточного quality/speed основания для release.

Следовательно, рабочий набор экспертов пока не удалось сократить без measured деградации интеллекта. Это остаётся главным исследовательским препятствием.

## 13. Сравнение с конкурентами

Практический конкурент — KarLex IQ1_S, потому что LAMQ mobile/CUDA configurations не проходят размер/память/скорость на целевой платформе.

Финальный hybrid по сравнению с KarLex:

- языковая модель меньше на `145,694,824` bytes (`19,147,716,088` против `19,293,410,912`);
- paired BF16-teacher fidelity лучше: KLD `0.217780` против `0.303424`, same-top `85.098%` против `80.000%`;
- heldout PPL хуже: `5.8641` против `5.6884`;
- transparent dev screen лучше на tiny non-proof screen: `17/18` против `16/18`;
- controlled RX570 AVX2 CPU-only speed выше: decode `6.098` против `4.944` tok/s (`+23.35%`), end-to-end `5.268` против `4.397` tok/s (`+19.80%`);

Вывод: final hybrid является лучшим собственным компактным практическим кандидатом по teacher-fidelity/size, но не доказан как строго лучше KarLex по всем качественным метрикам. Нельзя честно объявить полное competitor superiority.

## 14. Что сохранено как fallback

- KarLex остаётся рабочим control/fallback и не удалён.
- q3d6 release-A candidate остаётся воспроизводимым fallback: release `boom-final-20261212-a`, SHA256 `803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2`.
- q2opt release-B candidate остаётся воспроизводимым, но не является рекомендуемым из-за size/speed/quality tradeoff.
- Финальный рабочий artifact не перезаписывает старые пользовательские файлы.

## 15. Точный gate ledger

| gate | статус | измеренное основание |
|---|---|---|
| MODEL_SIZE20 | PASS | payload `19,761,910,616 / 20,000,000,000` bytes |
| INSTALLED_SIZE20 | PARTIAL/interpretation-dependent | minimal measured files `19,832,906,896`, без системных зависимостей/build scratch |
| RUNNABLE_OFFLINE_FULL | PARTIAL PASS | exact Windows hash + smoke `391`; full clean-directory validation not complete |
| QUALITY_ORIGINAL_NONINFERIOR | FAIL | final PPL `5.8641` vs BF16 teacher `5.4098` |
| QUALITY_ORIGINAL_SUPERIOR | FAIL | нет превосходства над BF16 teacher |
| QUALITY_BASE/KarLex parity | MIXED/FAIL | better teacher KLD/same-top, worse heldout PPL |
| SPEED100_RX570_SINGLE | FAIL | final AVX2 CPU decode `6.098` tok/s |
| RAM2 | FAIL/strict unverified | peak RSS `14.83GB`, private `3.21GB`; strict page-cache accounting impossible under current layout |
| VRAM3 | MEASURED PASS by process-dedicated telemetry | final Vulkan cache0 peak `2.90419GiB`; boundary: not full system-wide attribution |
| CPU2 | PARTIAL | 4 logical threads pinned to logical CPUs 0-3, interpreted as 2 physical cores + SMT |
| SSD100 | FAIL | strict cap collapse measured on Linux; Windows physical disk traffic far above `1MB/token` budget |
| VISION | MEASURED FUNCTIONAL PASS | real synthetic-image request passed on RX570; quality benchmark not run |
| CONTEXT128K | FAIL for joint RAM2/UNVERIFIED standalone | context memory alone measured about `3.19GiB` before weights at 128K, already above RAM2 |
| CONTEXT1M | FAIL for joint RAM2/UNVERIFIED standalone | context memory alone measured about `25.06GiB` before weights at 1M |
| PARALLEL10_ACTIVE | MEASURED SHORT PASS / LONG UNVERIFIED | 10/10 short sentinel requests completed with no cross-talk; aggregate only `2.749` tok/s |
| SPEC_EXACT | FAIL for MTP, disabled by default | measured token-sequence mismatch and no speedup |
| JOINT_PROFILE | FAIL | RAM/SSD/speed combination not met |
| COMPETITOR_PARETO | PARTIAL | smaller + better teacher fidelity than KarLex, worse heldout PPL |

## 16. Практическая рекомендация

Использовать release C как текущий лучший компактный own candidate, если нужен локальный vision-capable Qwen4-35B-A3B derivative на этой машине и приемлема скорость около `5–6 tok/s` end-to-end/decode. Не использовать его как доказанную замену оригинального BF16 по качеству и не заявлять strict mission pass.

Если приоритет — максимальная heldout PPL при том же классе размера, KarLex пока остаётся сильным fallback. Если приоритет — teacher-fidelity/own artifact/меньший размер, выбирать release C.

## 17. Главные воспроизводимые артефакты

- `results/boom_final/windows_rx570/hybrid_final_download.log` — exact Windows download/hash proof
- `results/boom_final/windows_rx570/hybrid_final_avx2_smoke.log` — smoke `391`
- `results/boom_final/windows_rx570/rx570_hybrid_final_cpuonly_avx2_bench256.json` — controlled 256x3 final benchmark
- `results/boom_final/windows_rx570/qwen4-boom-release-manifest.json` — exact release manifest copy
- `results/boom_final/own_quant_matrix/OWN_QUANT_MATRIX.json` — полная measured matrix экспериментов
- `runtime/boom_final/ready_profile.json` — machine-readable final profile

Нельзя выдавать fabricated pass: любые пункты, помеченные UNVERIFIED/PARTIAL/FAIL, нельзя округлять до PASS.
