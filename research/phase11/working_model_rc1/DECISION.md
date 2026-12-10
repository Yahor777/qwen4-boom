# Phase 11 — Working Model RC1 Decision

## Вердикт

**Полный Qwen4-Boom RC1 ≤10GB не собран и не может быть честно объявлен рабочим.** Причина не в скриптах сборки, а в отсутствии качественных compressed component artifacts: последние Agent2/Agent3 результаты являются NO-GO или diagnostic-only. Поэтому любая «полная модель» в этой ветке была бы фиктивной или quality-unapproved. Я не подставлял mock weights и не выдаю reference runtime за compressed RC1.

Собранный результат — максимально готовый runnable integration component:

1. формальный `RC1_CONTRACT.json` с tensor inventory, router semantics, codec/status boundary, byte budgets и conformance hashes;
2. fail-closed streaming pipeline/bundle builder/validator;
3. Windows `build.ps1`, `run.ps1`, `benchmark.ps1` для реального upstream DFlash2 runtime PR33695;
4. q4p20 tiled portable и wave64 subgroup Vulkan INT4 kernel sources plus independent CPU reference tests;
5. microbenchmark script без прежней PowerShell `$Args` ошибки.

## Обязательные статусы

| status | значение | основание |
|---|---|---|
| BUILD_READY | **PARTIAL_REFERENCE_RUNTIME_ONLY** | upstream PR33695 build/run scripts готовы; final compressed model builder blocked |
| MODEL_GENERATES | **NOT_VERIFIED_ON_VM / USER_RUNNABLE_REFERENCE** | на VM нет GPU и нет full target GGUF; scripts запускают реальные внешние GGUF на ПК пользователя |
| SIZE_PASS | **ANALYTICAL_ONLY** | mixed6+QMoE+Q4 draft = 9,558,427,312 bytes, но компоненты не quality-approved |
| SPEED_PASS | **UNVERIFIED_AND_ADVERSE_KERNEL_EVIDENCE** | user-reported Vulkan INT4 logical throughput 1.98–10.05GB/s; optimized kernels не измерены на RX570 |
| QUALITY_PASS | **NO / UNVERIFIED** | PR36/PR39 NO-GO; нет end-to-end compressed target KLD/PPL/generation evidence |

## Component compatibility coordination

### Agent2 / experts

PR36 handoff закрывает budget-feasible expert dictionary/recombination: даже non-deployable per-token NNLS oracle при k=125 имеет validation mean relL2 около 0.188 и p90 около 0.557. Это не deployable artifact. Следовательно, compressed expert input в RC1 manifest имеет статус `MISSING_QUALITY_PASSED_COMPRESSED_ARTIFACT`.

### Agent3 / PLE

PR39 handoff: лучший equal-byte PVQ diagnostic даёт только 12.20% validation output mean reduction и 5.56–7.91% unseen/independent Value improvement, ниже 20% gate. PR35 mixed6 exact layout даёт около 13% output-error reduction. Следовательно, compressed PLE input также не является quality-passed deployable artifact.

### Agent1 / DFlash2

Upstream PR33695 pinned at `a659fb2e6456dc0390f723425e8516f10fdd5a1f` теперь используется как reference runtime. Он не доказывает compressed-target compatibility: embedding/LM-head reuse, feature taps и acceptance должны быть проверены именно на final compressed target. Tokenizer equality между official draft Q8 GGUF и reference target metadata уже measured, но это только tokenizer compatibility.

### PR40 joint quality evidence

Параллельный [PR #40](https://github.com/Yahor777/qwen4-boom/pull/40) появился после старта этой ветки и уже занял имя `devin/phase11-working-model-rc1`; эта runtime-integration ветка поэтому называется `devin/phase11-runtime-integration` и не перезаписывает чужую работу. PR40 даёт более сильное measured negative evidence: в controlled surrogate joint compressed PLE+MoE mean KLD `0.118875629` и worst-domain mean KLD `0.289450966` против gates `0.03/0.05`. Есть limited subadditive interaction relative to additive prediction, но joint хуже каждого компонента отдельно. Это подтверждает, что compensation не превращает текущие компоненты в RC1.

## Hardware evidence update

User-supplied Phase11 summary сообщает local RX570 measurements:

- 576 CPU configurations;
- 12/12 Vulkan INT4 PASS;
- 3/3 QSA FP32 PASS;
- native FP16 QSA blocked;
- Vulkan INT4 logical weight throughput 1.98–10.05GB/s;
- width512 batch4 64 replicated matrices: up 5.10624ms, down 19.02384ms.

Raw CSV/artifact не находится в этом repository/attachment, поэтому статус здесь — **USER_REPORTED_MEASURED_SUMMARY**, не independently verified measurement. Даже принимая верхние 10.05GB/s, sensitivity в `GLOBAL_BUDGET.json` показывает 11.36ms routed-expert weight traffic для одного token без reuse и 37.17ms для width8 step при conditional extrapolation layer10 locality. Это не full-model prediction, но оно показывает, что исходный naive kernel insufficient; theoretical 145.6GB/s нельзя использовать как measured kernel throughput.

## Implemented Vulkan runtime work

Новые sources:

- `experiments/phase11/working_model_rc1/vulkan/int4_q4p20_tiled.comp` — portable tiled parallel reduction, 256 threads/workgroup, row/block tiling, shared-memory reduction, weight reuse across batch lanes 1–8;
- `int4_q4p20_wave64_subgroup.comp` — subgroup-aware specialization for subgroup size 64, portable fallback остаётся tiled shader;
- `int4_q4_0_tiled.comp` — exact q4_0 layout control;
- `vulkan_int4_bench.cpp` — Vulkan benchmark harness with random non-unit scales, padding masking and CPU-reference validation;
- `int4_q4p20_cpu_reference.cpp` — CPU-only independent reference test.

Measured on this VM:

- shaders compile with `glslangValidator --target-env vulkan1.1`;
- CPU reference: 5/5 PASS, включая rows/cols padding cases, non-unit scales, batch1/2/4/8;
- Vulkan execution: **BLOCKED**, `vkCreateInstance` fails because VM has no Vulkan device/driver.

Не реализовано и поэтому не заявлено: production fused gate/up/SwiGLU/down kernel, persistent-buffer full runtime, actual Agent2/Agent3-format kernels. Причина: quality-passed actual formats отсутствуют; q4p20 является explicit experimental repacked proof-of-correctness/performance format, не доказательством QMoE correctness.

## Reference runtime boundary

`build.ps1`, `run.ps1`, `benchmark.ps1` позволяют пользователю проверить upstream DFlash2 с реальными GGUF. Reference target UD-IQ1_S — около 21.27GB и потому не является RC1 size candidate. Эти scripts полезны для выяснения:

- загружается ли upstream PR33695 на Windows/RX570;
- работают ли target+draft together;
- какие acceptance length и accepted output tokens/s у реальной конфигурации;
- совпадают ли exact greedy texts baseline/speculative в server harness.

Они не закрывают compressed RC1 quality/size/speed.

## Exact blockers to full RC1

1. Quality-passed compressed expert artifact plus exact codec spec/loader.
2. Quality-passed compressed PLE artifact plus exact codec spec/loader.
3. Compressed target container/GGUF compatible with llama.cpp/qwen4exp and DFlash feature taps.
4. End-to-end target-only generation on compressed artifact.
5. Greedy equivalence target-only vs speculative at least on fixed prompt battery; ideally logits-level equivalence.
6. RX570 application-level Vulkan measurements for actual formats, including fused or unfused expert path.
7. Peak RAM/VRAM measurement on target machine; portable harness currently measures RSS only when `psutil` exists and does not measure VRAM portably.
8. Vision/mmproj integration validation.

## Decision

**CONTINUE INTEGRATION, DO NOT DECLARE RC1.** Следующий правильный шаг на ПК пользователя — собрать upstream reference runtime и выполнить `LOCAL_MICROBENCH.ps1` + `benchmark.ps1`. Результаты решат, является ли bottleneck только naive kernel или DFlash2/VRAM/runtime тоже блокирует путь. Параллельно compressed experts/PLE должны получить новый quality-positive codec; без этого RC1 невозможен независимо от runtime engineering.
