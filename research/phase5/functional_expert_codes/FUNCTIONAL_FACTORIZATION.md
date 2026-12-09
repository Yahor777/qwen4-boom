# Phase 5 — Functional Expert Factorization and Shared Residual Codes

Дата: 2026-12-09. Ветка: `devin/phase5-functional-expert-codes`. Режим: CPU-only.

## Что проверялось

Проверялась гипотеза сохранения expert identities и top-8 routing через shared bases и compact residual codes. Использовались original BF16 expert weights layer 0 из pinned revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`, загруженные bounded HTTP range reads. Полный checkpoint не скачивался.

Cheap subset screen: top-32 experts по calibration-only frequency в layer 0, 2404 calibration routed slots и 2392 validation routed slots. Validation не использовалась для training, clustering, initialization, quantization или threshold tuning.

HF `gate_up_proj` разделялся как first-512 gate и second-512 up; эта orientation была spot-checked против GGUF gate tensor перед screen. Activation inputs — реальные routed hidden-state rows, captured через instrumented llama.cpp IQ3_XXS runtime с BF16 n-gram table. Capture использует slot-0 hook, что valid для Qwen MoE потому что expert slots получают одинаковый input hidden state. Для layer 0 эти входы не зависят от предыдущих MoE routing decisions. Top-8 assignments и probabilities пересчитаны exact BF16 router. Тем не менее входное распределение остаётся SURROGATE относительно BF16 teacher runtime.

## Сравненные методы

1. `exact_independent_bf16` — exact independent expert baseline.
2. `slbf_weight_*` — published-style SLBF parameterization с shared low-rank bases, per-expert adapters, mixing coefficients и weight-space loss. Использовалась sparse matrix-sign-style initialization и bounded CPU training (40 weight steps); это не 20k-step replication paper.
3. `slbf_lstsq_weight_*` — тот же SLBF class, но closed-form least-squares adapters для fixed bases; это optimization diagnostic, не paper reproduction.
4. `slbf_functional_*` — joint nonlinear SwiGLU output fine-tuning SLBF factors (20 output steps).
5. `rescode_functional_*` — ResCode-style cluster shared restoration bases, cluster shared low-rank residual factors, per-expert diagonal codes, output-guided joint gate/up/down training (20 output steps).

Naive SVD как самостоятельное решение, mean-expert averaging как самостоятельное решение и simple weight-space clustering не использовались. ResCode clustering использует output distances на calibration sample. Начальный ResCode lr был снижен только по calibration training-loss instability; validation не использовалась для выбора learning rate.

## Изученные источники и prior failures

- RESCODE: https://aclanthology.org/2026.emnlp-main.2691/ — shared restoration base, `A_G diag(z_i) B_G`, output-guided calibration.
- SLBF: https://aclanthology.org/2026.findings-emnlp.1853/ — `A_i Phi(sum_j w_ij U_j V_j)`, matrix-sign-style initialization, weight reconstruction training.
- Phase 2D permutation-aware redundancy: 0 valid permuted reciprocal-scaled copies в measured sample.
- Phase 3 shared-basis/ASIP-style results: projection-only mean routed validation error около 50–74%, shared rank128 joint output error около 92–101%.
- Phase 4 expert QAT: локальное Q2 improvement не отменяет minimum implemented E256 expert storage 8.307 GB.

Эти prior results мотивируют functional output evaluation, но не используются как substitute for new measurements.

## Главная таблица

Original BF16 subset baseline: 100663296 parameters, 201326592 bytes, 16 bits/parameter. `eff bits/param` ниже — physical serialized bytes candidate, делённые на тот же original parameter count. Важно: SLBF labels `budget2x`/`budget4x` являются target labels; implemented compression составляет 3.459x/4.452x из-за adapter/shared-base overhead, а ResCode points дают 2.063x/4.917x. Поэтому ResCode является главным exact 2x STOP test.

| method | variant | bytes | eff bits/param | act mean | act p90 | mix mean | full-top8 mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| slbf_weight_budget2x | bf16_factors | 58202944 | 4.626 | 1.000 | 1.000 | 1.000 | 1.000 |
| slbf_lstsq_weight_budget2x | bf16_factors | 58202944 | 4.626 | 0.930 | 0.969 | 0.917 | 0.895 |
| slbf_weight_budget4x | bf16_factors | 45226816 | 3.594 | 1.000 | 1.000 | 1.000 | 1.000 |
| slbf_lstsq_weight_budget4x | bf16_factors | 45226816 | 3.594 | 0.952 | 0.984 | 0.943 | 0.929 |
| slbf_functional_budget2x | bf16_factors | 58202944 | 4.626 | 1.003 | 1.055 | 0.999 | 0.965 |
| slbf_functional_budget2x_q4 | affine_q4_factors | 14951104 | 1.188 | 0.996 | 1.034 | 0.989 | 0.960 |
| slbf_functional_budget2x_q8 | affine_q8_factors | 29501632 | 2.345 | 1.003 | 1.055 | 0.999 | 0.965 |
| slbf_functional_budget4x | bf16_factors | 45226816 | 3.594 | 0.994 | 1.010 | 0.984 | 0.967 |
| slbf_functional_budget4x_q4 | affine_q4_factors | 11657920 | 0.926 | 0.992 | 1.004 | 0.982 | 0.970 |
| slbf_functional_budget4x_q8 | affine_q8_factors | 22964416 | 1.825 | 0.994 | 1.010 | 0.984 | 0.967 |
| rescode_functional_budget2x | bf16_factors | 97592448 | 7.756 | 0.706 | 1.013 | 0.710 | 0.702 |
| rescode_functional_budget2x_q4 | affine_q4_factors | 24534528 | 1.950 | 0.789 | 1.014 | 0.736 | 0.714 |
| rescode_functional_budget2x_q8 | affine_q8_factors | 48932352 | 3.889 | 0.710 | 1.013 | 0.711 | 0.702 |
| rescode_functional_budget4x | bf16_factors | 40944768 | 3.254 | 0.814 | 1.038 | 0.814 | 0.753 |
| rescode_functional_budget4x_q4 | affine_q4_factors | 10298880 | 0.818 | 0.871 | 1.040 | 0.829 | 0.763 |
| rescode_functional_budget4x_q8 | affine_q8_factors | 20534784 | 1.632 | 0.817 | 1.037 | 0.814 | 0.753 |

`mix mean` — partial routed mixture только по covered slots; для rows с missing experts это не полный model output. `full-top8 mean` использует только rows, где все 8 routed experts входят в measured subset. Полная machine-readable таблица: `results/phase5/functional_expert_codes/EXPERT_PARETO.csv`; physical accounting: `results/phase5/functional_expert_codes/PHYSICAL_ACCOUNTING.json`; raw measurements: `results/phase5/functional_expert_codes/subset_screen_raw.json`.

## Интерпретация

лучший measured 2x candidate `rescode_functional_budget2x` имеет mean active-slot relative L2 0.7055, median 0.9785, p90 1.0130 и full-top8 mixture mean 0.7020 на 44 fully-covered validation rows. Это далеко хуже заранее зафиксированного STOP threshold mean ≤0.20 и p90 ≤0.40 для moderate 2x compression. Поэтому expansion до representative full MoE layer и дорогие variants не запускались.

SLBF в bounded implementation показал две независимые проблемы:

- published-style weight optimization за bounded CPU budget не обучает представление: output error около 1.0;
- least-squares diagnostic для fixed trained/initialized shared bases показывает high weight reconstruction error даже при формально большом inner rank: эти bases span недостаточно близкое common row subspace для реальных экспертов; joint output training не показал спасения в bounded run.

ResCode calibration output loss всё ещё уменьшался в bounded run (0.6084->0.4652), поэтому long-training quality остаётся INCONCLUSIVE; тем не менее validation ошибка catastrophically высока. ResCode clustering оказался крайне imbalanced: cluster sizes для 2x [1, 1, 1, 1, 1, 1, 1, 25], для 4x [1, 1, 1, 29]. То есть большинство experts фактически объединяется в один shared base, а не сохраняется как богатая система разделяемых функциональных блоков. Наличие singleton clusters может занижать aggregate mean; median 0.9785 для лучшего 2x candidate показывает типичное разрушение routed slots. ResCode-style residual initialization тоже не восстановила веса: mean relative Frobenius residual initialization около 0.75 для 2x и 0.88 для 4x, а output fine-tuning не привёл к приемлемой функциональной ошибке. Это согласуется с прежними Phase 1–4 negative results: shared input/output bases, ASIP, permutation redundancy и dictionary-style cheap post-hoc representations уже давали catastrophic function-space errors.

## Покрытие обязательных пунктов эксперимента

| пункт | статус |
|---|---|
| representative subset original BF16 | выполнен для layer 0/top32; недостаточно для full-MoE PASS |
| exact independent baseline | выполнен, error 0.0 |
| published-style SLBF | bounded CPU screen выполнен; paper-scale training не replicated |
| ResCode-style residual restoration | выполнен с output-distance clustering и diagonal codes |
| joint nonlinear SwiGLU output loss | выполнен для functional variants |
| joint gate/up/down factors | выполнен: один output loss по всем трём projections |
| 2x/4x и quantization | выполнены; physical q8/q4 measured |
| compounded functional и simultaneous mixture error | выполнены на disjoint validation; full-top8 coverage limited |
| effective bits incl. всех components | выполнены в `PHYSICAL_ACCOUNTING.json` |
| execution без materialization/без extra FLOPs | не достигнут: SLBF требует materialization/generation, ResCode увеличивает active FLOPs |

## Physical storage и execution

Quantized 4-bit variants формально достигают ≤1.12 effective bits/original parameter в subset accounting, но quality catastrophic. Поэтому это не GO. Q8/Q4 affine quantization применялась независимо к fp32 trained factor values и не является cascaded re-quantization BF16 row.

SLBF physical bytes являются conservative exact accounting полных stored tensors; paper-style gauge reduction не реализован как packed format и мог бы удалить лишь `m*k*k` entries per projection, что не меняет вывод.

SLBF: SiLU `Phi` находится внутри generated weight matrix. Точное execution без materialization compressed dense matrices невозможно как простое линейное low-rank исполнение; paper-style use-case предполагает материализацию reconstructed weights. Это не увеличивает active FLOPs после materialization, но устраняет runtime memory benefit.

ResCode: линейная форма `S_G + A_G diag(z_i) B_G` может исполняться без materialization полного residual matrix. Isolated per-expert worst case: dense base стоит столько же active MACs, сколько original expert, residual добавляет `3*r*(512+2048)` MACs/token/expert; ratio 1.938x для r=384 и 1.625x для r=256. Если несколько routed experts входят в один cluster, dense base output можно reuse; cost зависит от distinct clusters. Однако даже идеальный one-cluster top-8 case для r=384 имеет ratio 1.062x >1, поэтому 2x ResCode нарушает no-extra-FLOPs даже при максимальном reuse. Для r=256 best case 0.750x, но quality catastrophic, поэтому это не спасает candidate.

## Evidence labels

- Physical bytes: MEASURED as exact byte accounting over the implemented tensor-record format; separate large binary archives не коммитятся.
- Routed errors на captured activations: MEASURED внутри surrogate activation distribution.
- Activation distribution относительно BF16 teacher: SURROGATE.
- FLOPs/materialization: ANALYTICAL.
- Любой full-checkpoint вывод: отсутствует; subset expansion не выполнялся из-за STOP gate.

## Limitations

- Только layer 0 и top-32 experts; это недостаточное coverage для полного PASS.
- Нет BF16 teacher end-to-end runtime.
- Нет separated domain probes; catastrophic domain regressions не могут быть исключены.
- SLBF paper использует более длинную оптимизацию; здесь bounded CPU screen, поэтому universal impossibility SLBF не доказана.
