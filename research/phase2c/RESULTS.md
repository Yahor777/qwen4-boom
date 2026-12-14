# Phase 2C Results: Sensitivity-Aware Compression & Final Feasibility Gate

## Краткий итог

Phase 2C завершена в пределах 60-minute experiment budget. Новых убедительных преимуществ sensitivity-aware compression не найдено. Итоговое решение: **NO-GO для production Phase 3 и прекращение текущей серии post-hoc compression experiments**.

Главные новые результаты:

1. sensitivity-weighted scalar scaling улучшает tensor surrogate error не более чем на **1.317%**;
2. cheap vector/group quantization улучшает surrogate error только на **1.56–4.68%**, далеко ниже 20% threshold;
3. deterministic mixed-bit allocation по projection energy не лучше random allocation;
4. aligned math probe показывает preference flips и negative correct-answer margin shift для 1-bit, но не даёт достаточного вывода о free-form solving accuracy;
5. cross-window cache + ideal batching не меняют bandwidth conclusion: realistic byte-exact LRU остаётся около **1.1–3.0 tok/s bandwidth-only** при 1–4 GiB cache вместо 100+ tok/s.

## Environment и контроль ограничений

- branch: `devin/phase2c-sensitivity-codec`;
- base: `devin/phase2b-functional-limits` / `39b8248`;
- `main` не изменялся, merge не выполнялся;
- модели не скачивались заново;
- training/retraining не запускалось;
- платные ресурсы не использовались;
- experiment wall time controlled from `results/phase2c/experiment_budget_start_epoch.txt`;
- hardware: Devin Cloud NVIDIA T4 только для research measurements; это не RX570 target.

Основные artifacts:

- core GGUF: `/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`, 15,537,914,144 bytes;
- BF16 PLE shard: `/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf`;
- baseline correct corpus logits: `/home/ubuntu/data/phase2c/math_bf16_logits.bin`;
- baseline first answer logits: `/home/ubuntu/data/phase2c/math_answer2_bf16_logits.bin`;
- baseline aligned answer logits: `/home/ubuntu/data/phase2c/math_answer_aligned_bf16_logits.bin`.

## 1. Audit outcomes

Phase 2B scope corrections подтверждены по исходникам и записаны в `AUDIT.md`:

- joint coordinate refit не был full joint low-bit quantization;
- joint experiment был statistically weak;
- math PPL probe was Wikipedia Linear algebra/Probability theory, not answer accuracy;
- cache LP cold-start sensitive;
- speculative traffic experiment did not use cross-window cache;
- quality reference was IQ3_XXS core + BF16 PLE, not original BF16 model.

TASA/arXiv:2607.00908 и MixQuant/arXiv:2607.23047 существуют как первичные источники. Их claims не переносились на Qwen4 без measurements. Оба релевантны conceptual warnings: perplexity sensitivity не обязана predict reasoning sensitivity, а sensitivity allocation зависит от upstream bitwidth/context.

## 2. Math degradation audit

### Correct-solution corpus

| method | mean ΔNLL | mean KLD | p99 KLD |
|---|---:|---:|---:|
| scalar1 | -0.001713 | 0.003002 | 0.04651 |
| scalar2 | -0.000302 | 0.001805 | 0.02713 |

Negative mean ΔNLL не означает improvement. Corpus repetitive, KL показывает real distribution change. Наибольший mean KL observed for sparse math terms; digits also high, но their NLL direction не uniform. Это подтверждает heterogeneity и invalidity frequency-as-importance.

### Aligned answer-selection probe

Aligned corpus исправляет lost positions в llama.cpp 512-token windows. 22 tasks имеют equal answer-token counts across four variants.

| method | base acc | quantized acc | mean correct-answer ΔLP | mean margin Δ |
|---|---:|---:|---:|---:|
| scalar1 | 19/22 | 20/22 | -0.1689 CI95 [-0.3659,+0.0081] | -0.2068 CI95 [-0.3965,-0.0071] |
| scalar2 | 19/22 | 19/22 | +0.0421 CI95 [-0.0705,+0.1428] | -0.0698 CI95 [-0.2541,+0.1031] |

Вывод: 1-bit statistically degrades correct-answer margins in this controlled probe, but aggregate constrained accuracy does not fall. Scalar2 effect не stable. Individual flips occur in both directions. Free-form solving accuracy remains **INCONCLUSIVE/BLOCKED**.

### Controlled head patching

Single-head 1-bit patch small answer probe:

| head | mean correct-answer ΔLP | CI95 |
|---:|---:|---|
| 0 | -0.0275 | [-0.0768,+0.0128] |
| 4 | -0.0280 | [-0.1081,+0.0553] |
| 8 | -0.0436 | [-0.1152,+0.0214] |
| 12 | -0.1102 | [-0.2632,-0.0066] |
| 15 | -0.0277 | [-0.0698,+0.0068] |

Head12 выглядит наиболее harmful, но sample only 11 tasks. Нет доказанного single dominant head. Nonlinear interactions/compensation значительны.

## 3. Sensitivity codec and tournament

Sensitivity-aware scalar scale after real BF16 serialization:

| bits | method | mean improvement vs RMS scalar |
|---:|---|---:|
| 1 | identity OLS | 0.055% |
| 1 | diagonal sensitivity | 0.082% |
| 1 | block-diagonal projection sensitivity | 0.675% |
| 2 | identity OLS | 0.854% |
| 2 | diagonal sensitivity | 0.941% |
| 2 | block-diagonal projection sensitivity | 1.317% |

Low-rank H approximations хуже full blockdiag; rank32 remains ~1.8–2.4% worse. Никакой variant не достигает 20%.

Extended tournament:

| candidate | bytes/row | result |
|---|---:|---|
| scalar1 RMS | 18 | baseline |
| VQ4D 4-bit | 16 | 1.56% weighted-error improvement vs scalar1 |
| scalar2 RMS | 34 | baseline for higher budget |
| VQ4D 8-bit | 32 | 4.68% weighted-error improvement vs scalar2 |
| mixed energy allocation | mean21.83 | no better than random mixed allocation |

PLE physical scaling:

- scalar1: ~2.880 GB full PLE;
- VQ4D4: ~2.560 GB full PLE;
- mixed: ~3.493 GB plus offset/index overhead;
- scalar2: ~5.440 GB;
- VQ4D8: ~5.121 GB.

No validated PLE candidate ≤3.5 GB.

## 4. Final bandwidth evidence

Byte-exact cross-window LRU, exact compressed expert object sizes, ideal within-batch coalescing:

| cache | batch32 first-pass miss | bandwidth-only ceiling |
|---:|---:|---:|
| 1 GiB | 89.56 MB/token | 1.12 tok/s |
| 4 GiB | 33.23 MB/token | 3.01 tok/s |

Repeated second pass, explicitly cached replay rather than new generation:

- 1 GiB batch32: 89.39 MB/token;
- 4 GiB batch32: 29.88 MB/token.

Cold first-use lower bound for bounded 512-token unique workload: 16.486 MB/token, 6.07 tok/s bandwidth-only even if every object is loaded only once. Exact long-horizon offline optimum is BLOCKED by scalable byte-weighted formulation complexity, but scalable measured/optimistic evidence is already 30–90× above required <1 MB/token.

## 5. Total feasibility accounting

Current compressed GGUF tensor accounting:

- routed expert tensors: **12.562 GB decimal**, about **3.12 effective bits/parameter**;
- non-expert/dense+embedding/output tensors: **2.965 GB decimal**;
- total core: **15.527 GB decimal**;
- BF16 PLE shard excluded and much larger original component.

If PLE hypothetically compressed to 2.56–2.88 GB, only 7.12–7.44 GB remains inside a 10 GB total budget. Even keeping current non-expert tensors unchanged leaves only **4.16–4.48 GB** for all routed experts. This requires roughly **1.03–1.11 effective bits/parameter**. No measured complete-quality method supports that.

Additionally:

- active routed compressed traffic is tens to hundreds MB/token before dense weights;
- 100 tok/s requires <1 MB/token total SSD traffic;
- dense non-expert tensors alone exceed RAM 2 GiB;
- compute estimate remains hundreds of GFLOPS per token at target rate, not plausible for Polaris + two CPU cores under stated power/runtime assumptions;
- 128K–1M context further worsens KV/state memory and attention cost.

## 6. Reproducibility

Key scripts:

- `experiments/phase2c_prepare_math_probes.py`
- `experiments/phase2c_prepare_answer_variants.py`
- `experiments/phase2c_prepare_answer_variants2.py`
- `experiments/phase2c_prepare_answer_aligned.py`
- `experiments/phase2c_patch_eval.py`
- `experiments/phase2c_analyze_math.py`
- `experiments/phase2c_analyze_answers.py`
- `experiments/phase2c_sensitivity_codec.py`
- `experiments/phase2c_lowrank_screen.py`
- `experiments/phase2c_codec_tournament.py`
- `experiments/phase2c_bandwidth_scalable.py`

Primary raw metrics:

- `results/phase2c/math_token_analysis_scalar1_kl.json`
- `results/phase2c/math_token_analysis_scalar2_kl.json`
- `results/phase2c/answer_selection_scalar1_aligned.json`
- `results/phase2c/answer_selection_scalar2_aligned.json`
- `results/phase2c/sensitivity_tensor_screen.json`
- `results/phase2c/lowrank_sensitivity_screen.json`
- `results/phase2c/codec_tournament.json`
- `results/phase2c/bandwidth_scalable.json`

Seed: `20261208` unless explicitly recorded otherwise.

Representative commands:

```bash
python3 experiments/phase2c_prepare_math_probes.py
python3 experiments/phase2c_prepare_answer_aligned.py
python3 experiments/phase2c_sensitivity_codec.py
PYTHONPATH=src python3 experiments/phase2c_codec_tournament.py
python3 experiments/phase2c_bandwidth_scalable.py
python3 experiments/phase2c_patch_eval.py --method scalar_lloyd_1bit --mode kl --tag scalar1_aligned --base-logits /home/ubuntu/data/phase2c/math_answer_aligned_bf16_logits.bin
```

`llama.cpp` local instrumentation in `tools/perplexity/perplexity.cpp` supports `KLD_TOKEN_DUMP_PATH` and `MC_DUMP_PATH`. Это local research patch, not upstream contribution.

## 7. Integrity

SHA256 BF16 PLE after all Phase 2C patch/restore cycles: `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49`, matching the Phase 2/2B artifact hash. This verifies exact restoration of patched rows.

## 8. Tests

15/15 tests passed with `PYTHONPATH=src python3 -m pytest tests -q`. Codec tests cover:

- 1-bit and 2-bit row bitpack roundtrip;
- serialized index+BF16 scale roundtrip;
- weighted scale identity least-squares formula;
- zero denominator handling;
- VQ4 nibble pack/unpack;
- BF16 rounding idempotence;
- aligned answer probe positions inside evaluated half-window.

## Final verdict

**NO-GO.** Нет нового убедительного compression advantage. Исходная цель не становится более правдоподобной после Phase 2C. Текущая серия экспериментов должна быть прекращена. Дальнейшее продвижение потребовало бы training-aware compression, distillation или architecture redesign с отдельным большим budget; такое обучение не выполнялось.
