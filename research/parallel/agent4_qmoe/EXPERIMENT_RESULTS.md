# Agent 4 QMoE ternary GPU experiment

## Среда и scope

- GPU: Tesla T4 15 GiB; результаты не являются RX570/Vulkan evidence.
- Старых GPU model processes на старте не было.
- Reference: dequantized mixed IQ2/IQ3 GGUF, не original BF16.
- Layers: 10 и 39.
- Experts per layer: high/medium/low frequency по calibration routing counts.
- Activations: существующие real teacher-forced English WikiText dumps, 2048 rows/layer.
- Split: rows 0–1023 calibration, rows 1024–2047 validation.
- Full-model compression, fine-tuning и новые model downloads не выполнялись.

## Методика

1. **IQ2/IQ3 baseline** — текущие dequantized GGUF weights. Ошибка 0 по построению, потому что является reference; полезен для physical bytes.
2. **Direct ternary RTN** — per-row symmetric ternary grid {-1,0,+1}; один multiplier scale на matrix выбран на первых 256 calibration rows из {0.25,0.5,0.75,1.0,1.25} maxabs.
3. **Activation-aware ternary GPTQ** — тот же scale/grid плюс single-pass GPTQ error compensation через upper Cholesky factor inverse activation Hessian. Gate/up используют calibration hidden inputs; down использует exact reference intermediate activations. Covariance unweighted, чтобы избежать rank collapse rare experts.

Physical accounting включает packed payload, fp16 row scales, offsets/header/padding, actual zlib whole-matrix size и actual zlib 4-row random-access blocks. Decode time измерен в research Python/NumPy/zlib implementation; это не optimized production kernel и не RX570 projection.

## Основная таблица high/medium experts

| layer | expert | freq | method | mean matrix err | mean linear val err | active output err | joint err | zlib block bits/weight | block bytes | zlib decode ms |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 10 | 235 | high | RTN | 0.516 | 0.462 | 0.682 | 0.0997 | 1.585 | 623125 | 6.45 |
| 10 | 235 | high | GPTQ | 0.713 | 0.458 | 0.697 | 0.0997 | 1.641 | 645295 | 5.98 |
| 10 | 169 | medium | RTN | 0.493 | 0.485 | 0.742 | 0.0041 | 1.645 | 646797 | 6.28 |
| 10 | 169 | medium | GPTQ | 0.641 | 0.464 | 0.765 | 0.0043 | 1.689 | 664111 | 5.73 |
| 39 | 94 | high | RTN | 0.563 | 0.401 | 0.842 | 0.0454 | 1.520 | 597796 | 6.52 |
| 39 | 94 | high | GPTQ | 0.790 | 0.344 | 0.717 | 0.0390 | 1.602 | 630027 | 6.17 |
| 39 | 86 | medium | RTN | 0.510 | 0.458 | 0.743 | 0.0011 | 1.658 | 651820 | 6.21 |
| 39 | 86 | medium | GPTQ | 0.706 | 0.354 | 0.607 | 0.0009 | 1.694 | 666111 | 5.92 |

Means over these evaluable high/medium cases:

| method | matrix err | linear validation err | active nonlinear output err | zlib block bits/weight |
|---|---:|---:|---:|---:|
| RTN | 0.521 | 0.451 | 0.752 | 1.602 |
| GPTQ | 0.712 | 0.405 | 0.696 | 1.657 |

## Interpretation

1. GPTQ иногда заметно улучшает activation-weighted linear validation error, особенно в layer39: mean 0.451→0.405 overall.
2. Но improvement нестабилен по layers/experts/matrices; в layer10 nonlinear output обычно немного ухудшается.
3. Даже в лучшем случае active nonlinear expert output error остаётся **60.7%**; high-frequency cases — **69.7–71.7%** после GPTQ.
4. GPTQ увеличивает matrix Frobenius error и обычно увеличивает compressed bits, потому что compensation делает weights менее sparse.
5. Fixed 2-bit representation: 2.047 bits/weight. Actual zlib 4-row blocks: 1.52–1.69 bits/weight. Это ниже current baseline 2.729 bits/weight в layer10 и 3.4375 в layer39, но далеко от sub-1-bit QMoE target-scale.
6. Low-frequency experts с calibration count 1 не имеют validation active rows в этом split. Их function-space result **BLOCKED/insufficient data**, а не pass.

## Stage A 5% threshold

Прямое сравнение не идентично Agent 3 Stage A: там ошибка означала routed output после compression groups, а здесь joint error измерен при замене только одного expert. Тем не менее:

- high-frequency expert 235 в layer10 уже даёт **9.97%** joint error при замене только этого expert;
- high-frequency expert 94 в layer39 даёт **3.90%** после GPTQ при замене только одного expert;
- если все 256 experts compressed одинаково, ошибки не обязаны складываться линейно, но нет основания ожидать total error ниже single-hot-expert impact;
- active expert nonlinear output error 60–72% недопустим для quality-preserving compression.

Следовательно, tested screen не проходит даже мягкий quality gate.

## Decode cost

Measured unoptimized research decode/decompress of all three matrices for one expert: примерно 5.7–6.5 ms CPU Python/zlib. Это не optimized lower bound и не RX570 evidence, но показывает, что compressed random-access representation добавляет нетривиальную работу до любых matmuls.

Raw data: `results/parallel/agent4_qmoe/qmoe_ternary_screen.json`; monitor: `qmoe_run.json`.
