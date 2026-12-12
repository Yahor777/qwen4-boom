# Phase 2 final report: функциональная компрессия Qwen4-35B-A3B

Дата завершения исследовательской части: 2026-12-07. Ветка: `devin/phase2-functional-compression`. Подробности находятся в отдельных файлах `research/phase2/*.md`; здесь — итоговое решение и machine-readable summary.

## 1. Что реально удалось выполнить

Выполнено:

- восстановлено состояние репозитория после Phase 1 и создана отдельная ветка Phase 2;
- активирован NVIDIA T4 только в текущей VM; blueprint не изменён;
- собран CPU и CUDA llama.cpp локально;
- получен working full-model inference через GGUF split artifact: ISTA IQ3_XXS core + BF16 PLE;
- измерены generation/prompt-processing/perplexity baseline;
- созданы строго разделённые calibration/validation/heldout текстовые splits;
- восстановлен exact static PLE hash access trace без model inference;
- собраны реальные routing ids и activation vectors через llama.cpp eval callbacks;
- выполнен activation covariance/low-rank screen;
- выполнен routing frequency и trace-driven expert cache analysis;
- выполнен углублённый PLE quantization tournament;
- выполнен end-to-end surrogate PPL evaluation для custom 1-bit и 2-bit PLE compression;
- выполнены AVX2 decode microbenchmarks без смешивания их с RX570 claims;
- вычислены hash основных artifacts и проверено exact restoration patched BF16 rows;
- написаны Russian reports и machine-readable results;
- существующие тесты проходят: 6/6.

Не выполнено:

- полный BF16 reference inference из-за disk/resource constraints;
- code/math/multilingual/long-context benchmark suite;
- production compressed PLE runtime;
- RX570/Vulkan measurement;
- full speculative decoding evaluation;
- production expert compression implementation.

## 2. Доступность T4

T4 доступна и работает в этой VM. Проверено через PyTorch CUDA и llama.cpp CUDA build. Driver 580.196.07, user-space CUDA toolkit 12.8, T4 compute capability 7.5, memory около 14.56 GiB.

Однако T4 использована только как research accelerator. Все performance conclusions для target hardware не переносятся на RX570. Особенно важно: measured T4 generation rate не является RX570 estimate.

## 3. Ошибки и ограничения Phase 1

Основные исправленные/учтённые ограничения:

- Phase 1 оценивала веса слишком сильно по storage/Frobenius error, без end-to-end evidence;
- NumPy advanced indexing был неверно близок к выводу о фундаментальной медленности LUT; Phase 2 отделил arithmetic decode от memory system;
- не было calibration/validation/heldout discipline;
- не было реальных activations/routing traces;
- не было полноценного inference baseline;
- dictionary/LUT conclusions были слишком premature;
- byte entropy и uint16 entropy первоначально требовали аккуратного различения;
- performance model требовал разделения residency modes.

Полный разбор: `research/phase2/PHASE1_REVIEW.md`.

## 4. Полноценный inference baseline

Working configuration:

- ISTA GSQ-RCO IQ3_XXS core split;
- BF16 PLE shard через symlink;
- llama.cpp local commit `8b8662c3707ca0b23bfb8ff69096d34e089e8b3d`;
- CUDA build на T4.

Smoke generation был coherent; `llama-bench` дал pp32 около 41.25 tokens/s и tg32 около 13.09 tokens/s на T4 configuration. Это не RX570 result.

Full bounded WikiText heldout BF16-PLE baseline: PPL 7.4901 ± 0.1332. Validation baseline: 4.4655 ± 0.3203.

Resource measurements показывают large host-memory footprint: validation PPL process RSS max около 17.15 GB, heldout PPL RSS max около 23.60 GB, GPU memory max около 3.00 GB. Это уже несовместимо с RAM ≤2 GiB target в текущем llama.cpp режиме; mmap/page-cache accounting и runtime design требуют отдельного strict measurement, но фактический baseline далёк от target.

Подробности: `research/phase2/BASELINE.md`.

## 5. Activation-space результаты

Реальные activations собраны через eval callbacks. Gate/up inputs identical, как ожидалось. Covariance spectra показывают не white-noise structure, но bounded effective dimension остаётся существенной:

- gate/up input effective rank median около 97;
- rank для 90% covariance energy median около 254.5;
- down-proj input rank90 median около 183.5.

Activation-aware down-proj SVD на disjoint calibration halves дал высокие errors даже при rank128: обычно 52–60%. Rank128 для input dim512 уже стоит 31.25% factor size без overhead. Следовательно low-rank alone не является quality-preserving aggressive compression path.

Подробности: `research/phase2/ACTIVATION_SPACE.md`.

## 6. Cooperative Expert Compression результаты

Routing skew реален, но insufficient:

- mean normalized entropy across layers 0.7733;
- mean top32 coverage 66.9%;
- mean top64 coverage 84.7%;
- long tail remains.

Temporal locality есть: adjacent same-layer overlap 45.96%.

Trace-driven compressed object cache:

- 1 GiB LRU byte hit 66.1%;
- 2 GiB LRU 80.5%;
- 4 GiB LRU 91.4%;
- loose oracle upper bound при 1 GiB только 81.3%.

Frequency/co-location не дали доказанного compression advantage. Простое удаление rare experts не доказано безопасным.

Подробности: `research/phase2/COOPERATIVE_EXPERTS.md`.

## 7. N-gram результаты

PLE hash trace показывает very sparse access: top 0.1% unique rows покрывает только около 9.4–9.7% accesses. Поэтому small hot-row cache малоэффективен.

Главный положительный результат Phase 2: custom scalar Lloyd quantization с BF16 row scale.

Validation:

- BF16 PPL 4.4655;
- scalar 2-bit PPL 4.5161;
- scalar 1-bit PPL 4.5926;
- GGUF Q2_0 PPL 4.6166;
- existing IQ4_NL PPL 4.4142.

Full heldout:

- BF16 PPL 7.4901;
- scalar 2-bit PPL 7.5805 (+1.21%);
- scalar 1-bit PPL 7.7626 (+3.64%).

Размеры PLE:

- BF16 38.145 GiB;
- scalar 2-bit 5.067 GiB;
- scalar 1-bit 2.682 GiB.

Это bounded WikiText evidence, не universal proof сохранения общих capabilities. Однако это первое измеренное end-to-end подтверждение, что PLE обладает существенной functional redundancy.

AVX2 scalar2 decode arithmetic эквивалентен примерно 0.85M tokens/s на Xeon benchmark при 16 lookups/token; это не bottleneck. Не является RX570 measurement.

Подробности: `research/phase2/NGRAM_ANALYSIS.md`.

## 8. Лучшие кандидаты турнира

Лучший quality/size candidate с end-to-end evidence:

**ISTA IQ3_XXS core + scalar Lloyd 2-bit PLE**: logical size около 19.53 GiB, heldout PPL 7.5805.

Более aggressive candidate:

**ISTA IQ3_XXS core + scalar Lloyd 1-bit PLE**: logical size около 17.14 GiB, heldout PPL 7.7626.

Existing IQ4_NL PLE качественнее, но слишком велик как final compression point. GGUF Q2_0/Q1_0 не лучше custom scalar Lloyd в performed comparisons. PQ показывает competitive weight error, но не имеет end-to-end evidence.

Полный tournament: `research/phase2/COMPRESSION_TOURNAMENT.md`.

## 9. Измеренные пределы железа

Для target envelope главный предел — routed experts.

Current compressed routed experts основных 40 layers: около 11.277 GiB. Uniform active routed bytes/token: около 360.9 MiB compressed bytes перед cache hits.

Bandwidth-only upper bounds при SSD 100 MB/s:

- 1 GiB LRU: около 0.82 tokens/s;
- 1 GiB loose oracle upper bound: около 1.48 tokens/s;
- 4 GiB LRU: около 3.23 tokens/s;
- 4 GiB loose oracle upper bound: около 5.19 tokens/s.

Даже memory-resident streaming требует ~36.1 GB/s routed expert traffic для 100 tokens/s, близко к theoretical DDR4-3200 dual-channel peak, без остального compute. Arithmetic потребность порядка 600–760 GFLOPS useful dense-equivalent для 100 tokens/s, что неправдоподобно в заданном бюджете.

Подробности: `research/phase2/PERFORMANCE_LIMITS.md`.

## 10. Какие гипотезы отвергнуты

Отвергнуты как пути к исходной цели:

- exact BF16 entropy/Huffman compression как путь к 10× reduction;
- weight-space mean/low-rank expert compression;
- activation-aware low-rank expert compression как cheap path;
- expert streaming с realistic cache как путь к 100 tokens/s при 100 MB/s SSD;
- complete model ≤10 GB с сохранением всех capabilities на текущих measured methods;
- предположение, что PLE decode arithmetic является главным bottleneck.

Не “отвергнуты навсегда” mathematically, но не подтверждены и непригодны как следующий engineering step.

## 11. Какие гипотезы подтверждены

Подтверждены bounded:

- T4 может быть использована для research measurements;
- full GGUF inference для Qwen4-35B-A3B возможен через ISTA split + PLE;
- PLE rows допускают scalar low-bit compression с малым measured WikiText degradation;
- low-bit PLE decode arithmetic cheap;
- routing имеет temporal locality, полезную для cache modeling;
- routed experts dominate storage/memory traffic.

Важно: подтверждение bounded не означает доказательство universal capability preservation.

## 12. Какие данные ещё отсутствуют

Отсутствуют:

- code/math/multilingual quality measurements;
- long-context measurements;
- paired per-token/per-window statistical significance analysis;
- BF16 reference activations and outputs;
- large-corpus routing stability;
- quality-aware expert pruning/merging end-to-end evidence;
- RX570 Vulkan/CPU measurements under strict RAM/VRAM limits;
- accepted-token speculative decoding measurements;
- exact compressed-format storage overhead beyond bytes/row estimates;
- full memory-maps/page-fault measurements under target constraints.

## 13. GO/NO-GO по каждой технологии

| Технология | Решение |
|---|---|
| Low-bit PLE scalar quantization | **GO только как research direction / confirmed bounded** |
| Mixed/adaptive PLE bitwidth | **GO как дешёвый следующий research experiment** |
| Exact lossless weight compression | **NO-GO** |
| Weight-space low-rank experts | **NO-GO** |
| Activation-aware low-rank experts | **NO-GO** |
| Frequency-only expert pruning | **INCONCLUSIVE / not enough evidence** |
| Cooperative expert compression | **INCONCLUSIVE** |
| Expert streaming cache для исходного target | **NO-GO** |
| Speculative decoding | **INCONCLUSIVE; не решает storage bottleneck** |
| Production runtime сейчас | **NO-GO** |

## 14. GO/NO-GO по Phase 3

**NO-GO для Phase 3 при неизменной исходной цели**: complete-quality model ≤10 GB, RAM ≤2 GiB, VRAM ≤3 GiB, SSD ≤100 MB/s, 100+ accepted tokens/s на Ryzen5600/RX570-class hardware.

Нет concrete measured advantage и правдоподобного пути одновременно выполнить все ключевые ограничения. Это не доказывает философскую невозможность любого future algorithm, но достаточно для отказа от production development сейчас.

## 15. Самый выгодный следующий эксперимент

Если пользователь захочет продолжить research без изменения исходной цели, самый дешёвый полезный experiment — **adaptive mixed-bit PLE validation across broader tasks**: выделить больше бит frequent/head rows и меньше бит tail rows, затем измерить code/math/multilingual/needle-style degradation. Это улучшит понимание PLE, но не решит expert bottleneck.

Если целью является реальный практический artifact, более полезно явно рассмотреть альтернативный budget около 20 GB: scalar 1-bit/2-bit PLE + existing aggressive core уже близок к этому диапазону. Это отдельное изменение цели и не принято самостоятельно.

## 16. Commit identifiers

- Phase 1: `fa07a158712f37252c4b2ab08fc3bd1d996710bb`
- Phase 2 initial baseline/ngram experiments: `182356b`
- Phase 2 activation/routing/cache/reports/results: `c0311d7`
- Финальный report commit является следующим commit в ветке `devin/phase2-functional-compression` и виден в git history; self-referential commit hash не может быть корректно вписан внутрь файла до его создания.

## Machine-readable JSON

```json
{
  "schema_version": "phase2-final-v1",
  "repository": "Yahor777/qwen4-boom",
  "branch": "devin/phase2-functional-compression",
  "checkpoints": {
    "bf16_reference": {
      "repo": "Qwen/Qwen4-35B-A3B",
      "revision": "e45bb9529f2e6c3f4c2c91984926a3e1619f296d",
      "downloaded": false
    },
    "ista_gsq_rco": {
      "repo": "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
      "revision": "44ffdcf79f095f919c39039aec829d7591813fe9"
    },
    "unsloth": {
      "repo": "unsloth/Qwen4-35B-A3B-GGUF",
      "revision": "400b9113d44de8dfb8541a690aebbeaf8f597d3b"
    }
  },
  "runtime": {
    "llama_cpp_commit": "8b8662c3707ca0b23bfb8ff69096d34e089e8b3d",
    "cuda_build": true,
    "cuda_version": "12.8",
    "driver": "580.196.07"
  },
  "hardware_measurements": {
    "research_gpu": "NVIDIA T4",
    "llama_bench_pp32_tokens_per_s": 41.25,
    "llama_bench_tg32_tokens_per_s": 13.09,
    "target_rx570_measured": false
  },
  "resource_measurements": {
    "ppl_validation_rss_max_bytes": 17146773504,
    "ppl_heldout_rss_max_bytes": 23604736000,
    "gpu_memory_max_bytes": 3002073088,
    "target_ram_limit_bytes": 2147483648,
    "target_vram_limit_bytes": 3221225472
  },
  "ngram": {
    "rows": 160003584,
    "width": 128,
    "bf16_bytes_per_row": 256,
    "scalar_lloyd_2bit": {
      "bytes_per_row": 34,
      "total_gib": 5.0665082931518555,
      "validation_ppl": 4.5161,
      "heldout_ppl": 7.5805,
      "heldout_delta_pct": 1.2076,
      "status": "confirmed_bounded"
    },
    "scalar_lloyd_1bit": {
      "bytes_per_row": 18,
      "total_gib": 2.6822690963745117,
      "validation_ppl": 4.5926,
      "heldout_ppl": 7.7626,
      "heldout_delta_pct": 3.6383,
      "status": "promising"
    },
    "bf16_baseline": {
      "validation_ppl": 4.4655,
      "heldout_ppl": 7.4901
    },
    "decode_tokens_per_s_xeon_avx2": {
      "scalar2bit_lloyd": 853209.1,
      "pq_subdim4_k256": 1906082.4
    }
  },
  "core": {
    "iq3xxs_tensor_bytes_gib": 14.460559368133545,
    "routed_main_layers_bytes_gib": 11.27734375,
    "routed_active_bytes_per_token_mib_uniform": 360.875
  },
  "expert_cache": {
    "tokens": 512,
    "same_layer_adjacent_overlap": 0.4596196184,
    "lru_byte_hit": {
      "0.5gib": 0.478,
      "1gib": 0.6609,
      "2gib": 0.8048,
      "4gib": 0.9143
    },
    "oracle_loose_byte_hit_upper_bound": {
      "0.5gib": 0.6975,
      "1gib": 0.8128,
      "2gib": 0.8989,
      "4gib": 0.9466
    },
    "bandwidth_only_max_tokens_per_s_at_100mbps": {
      "1gib_lru": 0.817,
      "1gib_oracle": 1.48,
      "4gib_lru": 3.233,
      "4gib_oracle": 5.189
    }
  },
  "size_scenarios_gib": {
    "target_10_decimal_gb": 9.313225746154785,
    "iq3xxs_core_plus_2bit_ple": 19.5270676612854,
    "iq3xxs_core_plus_1bit_ple": 17.142828464508057,
    "remaining_core_budget_after_2bit_ple": 4.24671745300293
  },
  "technology_decisions": {
    "lowbit_ple": "GO research / CONFIRMED bounded",
    "lossless_weight_entropy": "NO-GO",
    "activation_aware_low_rank_experts": "NO-GO",
    "frequency_only_expert_pruning": "INCONCLUSIVE",
    "cooperative_expert_compression": "INCONCLUSIVE",
    "expert_streaming_cache_100toks": "NO-GO target envelope",
    "speculative_decoding": "INCONCLUSIVE",
    "complete_model_10gb_original_targets": "NO-GO",
    "phase3_original_targets": "NO-GO"
  },
  "best_measured_pareto": {
    "description": "ISTA IQ3_XXS core + scalar Lloyd 2-bit PLE surrogate",
    "logical_size_gib": 19.5270676612854,
    "heldout_ppl": 7.5805,
    "meets_original_targets": false
  },
  "commit_identifiers": {
    "phase1": "fa07a158712f37252c4b2ab08fc3bd1d996710bb",
    "phase2_initial": "182356b",
    "phase2_measurements": "c0311d7"
  },
  "primary_caveats": [
    "WikiText-only bounded evaluation",
    "no code/math/multilingual/long-context evaluation",
    "activations collected from compressed IQ3_XXS core, not BF16 reference",
    "T4 measurements are not RX570 measurements",
    "surrogate PPL is numerical quality only, not compressed runtime speed"
  ]
}

```
