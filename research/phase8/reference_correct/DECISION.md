# Phase 8 DECISION — reference-correct replacement и mixed-rate PLE

## Краткий вердикт

**Reference-correct harness построен и controls проходят. Однако compressed candidates остаются NO-GO: sub-1-bit QMoE не проходит quality gates, а mixed-rate PLE на независимом balanced corpus катастрофически не проходит заранее зафиксированные KLD gates.**

Это MEASURED controlled surrogate evidence (`IQ3_XXS core + exact/patched BF16 PLE`) и isolated teacher-forced intervention для expert replacement. Это не full-BF16 proof, не integrated codec validation и не autoregressive generation validation. Измерения выполнены на Tesla T4 и не являются RX570/Polaris evidence.

## Priority 1 — reference-correct expert replacement

### Что исправлено относительно Phase 7

Выяснено, что raw rows в llama parallel imatrix activation dump не находятся в corpus order. Для 5 chunks row order является parallel-microbatch order. Phase 8 проверил exact native metadata и переставил activations/router ids/старые residuals в corpus position order перед вычислением:

```text
delta = y_candidate - y_native_IQ3_captured
```

После исправления offline controlled IQ3 reconstruction отличается от captured native runtime output только на:

- mean relative L2: **0.0099244**;
- p90: **0.0107296**;
- max: **0.0134982**.

Это numerically small implementation/kernel discrepancy, а не reference mismatch порядка 100%.

### Controls

| control | mean token KLD | top1 | hidden probe |
|---|---:|---:|---:|
| zero_control | **8.69195e-07** | **1.0** | exactly 0 |
| native_iq3_replacement | **8.69195e-07** | **1.0** | exactly 0 |

Оба проходят заранее зафиксированные gates `mean token KLD <= 1e-4`, `top1 >= 0.999`, hidden probe zero.

### Isolated teacher-forced replacement, layer10

| candidate | mean token KLD | mean domain KLD | max domain KLD | p90 token KLD | p99 token KLD | top1 |
|---|---:|---:|---:|---:|---:|---:|
| BF16 expert replacement | **0.015716** | **0.019535** | **0.038847** | 0.038811 | 0.205292 | 0.95137 |
| actual QMoE replacement, 0.90743 bpw | **0.063303** | **0.081909** | **0.173105** | 0.174558 | 0.797586 | 0.91059 |
| direct INT4 replacement, 4.03125 bpw | **0.020138** | **0.024892** | **0.049652** | 0.048483 | 0.252562 | 0.95451 |

Интерпретация:

1. BF16 expert replacement не zero: замена только layer10 experts на BF16 внутри иначе IQ3 controlled runtime уже даёт measurable downstream shift. Поэтому его нельзя называть full-BF16 teacher.
2. QMoE намного хуже BF16 и INT4. Даже после исправления reference formula sub-1-bit QMoE остаётся **NO-GO** как quality-safe compression.
3. INT4 близок к BF16 replacement по mean domain KLD, но имеет большой p99 tail и слишком высокий rate для sub-1-bit цели.
4. Polish остаётся worst/one-of-worst domain: QMoE mean domain KLD **0.173105**, BF16 **0.035633**, INT4 **0.049652**.

Layer39 не запускался: бюджет был использован на корректную mixed-PLE validation и router diagnostic, а position-aligned BF16 weights/Hessians для layer39 по-прежнему отсутствуют. Это ограничение, а не evidence отсутствия эффекта.

## Priority 2 — mixed-rate PLE на независимом balanced corpus

### Dataset/selector correctness

- Новый independent corpus: ровно **3584** tokenizer tokens, ровно **512** tokens/domain.
- Scored positions: ровно **255** на каждый из 7 доменов; прежний Polish imbalance устранён.
- Exact 32-token shingle overlap с прежними domain sources: **0** для всех доменов.
- Frozen PR24 selector/thresholds использованы без изменения по validation/test frequency или downstream quality.
- В evaluation встречено **44788** unique rows; только **2149** имеют calibration frequency count, **42639** unseen in calibration.
- Python/runtime quantization equivalence на runtime-dumped rows: **512/512 exact rows**, **0** mismatched scalar positions; dumped input rows также **512/512 exact** совпадают с исходной PLE table по row id.

То есть неудача ниже не объясняется imbalanced Polish scoring или Python/C++ quantization mismatch.

### Основные downstream результаты

| candidate | projected physical bytes | mean domain KLD | max domain KLD | mean token KLD | p90 | p99 | top1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact BF16 PLE control | 40,960,917,696 | **7.07e-08** | **1.04e-06** | **7.07e-08** | 8.85e-06 | 3.62e-05 | 1.0000 |
| Scalar1 | 2,901,315,056 | **0.376843** | **1.202737** | 0.376843 | 0.997688 | 5.006380 | 0.84202 |
| Scalar2 | 5,461,372,400 | **0.145943** | **0.419446** | 0.145943 | 0.295264 | 2.399218 | 0.91148 |
| combined7 | 3,080,519,072 | **0.356343** | **1.165533** | 0.356343 | 0.991887 | 4.987536 | 0.85210 |
| combined10 | 3,157,320,784 | **0.343892** | **1.132273** | 0.343892 | 0.945685 | 4.736616 | 0.86106 |
| combined42 | 3,976,539,136 | **0.279640** | **0.966191** | 0.279640 | 0.670746 | 4.605157 | 0.87731 |
| random7 equal-byte | 3,080,519,072 | **0.368476** | **1.208167** | 0.368476 | 0.989683 | 5.174923 | 0.84202 |
| random10 equal-byte | 3,157,320,784 | **0.363105** | **1.207258** | 0.363105 | 0.938022 | 4.892410 | 0.85210 |
| random42 equal-byte | 3,976,539,136 | **0.296736** | **0.983114** | 0.296736 | 0.707702 | 4.669906 | 0.86779 |

Byte totals являются PR24 projected full-table totals для target Scalar2 fractions с exact format accounting, а не measurements of a physically serialized complete 160M-row compressed artifact. Random control сравнивается при том же nominal/projected budget. Encountered-row Scalar2 enrichment у combined выше nominal fraction потому что frequency/sensitivity rows чаще встречаются в corpus; это intended usage-aware effect, не изменение total model budget.

Gate `mean domain KLD <= 0.03`, `max domain KLD <= 0.05`:

- Scalar1: **FAIL**;
- Scalar2: **FAIL**;
- combined7/10/42: **FAIL**;
- random controls: **FAIL**.

### Selector vs random equal-byte control

Combined allocation немного лучше random при тех же nominal physical bytes:

| allocation | combined mean domain KLD | random mean domain KLD | relative improvement |
|---|---:|---:|---:|
| 7% | 0.356343 | 0.368476 | **3.29%** |
| 10% | 0.343892 | 0.363105 | **5.29%** |
| 42% | 0.279640 | 0.296736 | **5.77%** |

Это measurable, но маленький improvement. Он не compensates catastrophic absolute degradation: даже combined42 хуже mean gate примерно в **9.3x** и max gate примерно в **19.3x**. Scalar2 лучше всех mixed-rate variants по KLD, но сам хуже mean/max gates примерно в **4.9x/8.4x** и стоит 5.46 GB PLE-only.

Домены неоднородны: для combined10 max domain KLD **1.132273** в math; English **0.638**; Polish **0.195**. Это прямое evidence catastrophic per-domain regression, а не только aggregate average issue.

### Router changes для combined10

Layer11 router diagnostic против exact BF16 PLE baseline:

- positions: **3584**;
- top1 changed fraction: **16.3225%**;
- mean top8 overlap: **0.859480**;
- p10 top8 overlap: **0.75**;
- min top8 overlap: **0.125**;
- offline router reconstruction from captured activations exactly совпадает с runtime ids: top1/top8 agreement **1.0** для baseline и perturbed.

Routing не замораживался. Это поддерживает interpretation, что PLE corruption распространяется в downstream routing и может давать non-smooth logits changes. Это diagnostic, не long-context indexer evidence.

### ΔNLL/PPL caveat

Raw secondary metrics также ухудшаются: например combined10 mean ΔNLL **0.247281**, PPL ratio **1.28054**; Scalar2 mean ΔNLL **0.106932**, PPL ratio **1.11286**. Однако exact control имеет mean ΔNLL **0.033024** при почти нулевом KLD из-за очень маловероятных boundary target tokens и хвостовой численной чувствительности. Поэтому gate интерпретируется по KLD/top1, а raw ΔNLL/PPL сохранены как secondary diagnostics.

## Priority 3 — width-adaptive candidate

**BLOCKED.** В изученных PR #24/#26/#27 нет опубликованного validated reduced-width candidate от CPU Agent2, который можно было бы проверить bounded replacement на actual logits. PR #26 относится к gauge/trellis evidence и не является validated reduced-width runtime candidate. GPU не тратился на повторение CPU oracle.

## GPU budget

Conservative GPU wall accounting:

- native capture + zero control: **20.125 s**;
- streaming expert candidate evaluation: **23.959 s**;
- replacement replay после zero control: **77.597 s**;
- mixed reference generation: **25.821 s**;
- mixed validation runs: **218.858 s**;
- router capture processes: **90.022 s**;
- total: **456.382 s = 7.61 min** из cap **15 min**.

Peak observed controlled perplexity VRAM около **3.1 GiB**; offline expert export peak около **7.06 GiB** на Tesla T4. Это не RX570 evidence.

## Final decision

1. **Reference correctness: PASS.** Harness теперь действительно заменяет native IQ3 routed mixture output candidate tensor в isolated teacher-forced intervention; identity controls exact в пределах gates.
2. **QMoE sub-1-bit: NO-GO.** Reference correction не спасает quality: mean/max domain KLD 0.0819/0.1731.
3. **Mixed-rate PLE: NO-GO.** На независимом corpus combined7/10/42 не проходят gates на порядок величины; frozen selector даёт только 3–6% improvement over equal-byte random.
4. **Scalar2 PLE: NO-GO** despite being лучшим uniform compressed arm.
5. **Width-adaptive validation: BLOCKED** из-за отсутствия validated candidate.
6. Следующий полезный research direction — не увеличивать polish этих post-hoc formats, а либо строить joint training/adaptation с прямым downstream objective, либо признать, что independent rare PLE rows требуют существенно большего bit allocation/другого representation.

## Артефакты

- `REFERENCE_CORRECTNESS.json` — controls, alignment, runtime equivalence, consolidated metrics;
- `EXPERT_REPLACEMENT.csv` — domain/token/downstream replacement metrics;
- `MIXED_PLE_VALIDATION.csv` — domain/token metrics for mixed PLE arms;
- `TOKENWISE_LOGITS_QUALITY.csv` — token-level rows для replacement и PLE;
- `ROUTER_CHANGES.npz` — layer11 router top8/weights baseline vs combined10;
- `RESIDUAL_MANIFEST.json` — exact residual identity, hashes, alignment;
- `DATA_AUDIT.json` — corpus independence and leakage checks;
- `GPU_ENVIRONMENT.json` — GPU/budget/hardware boundary;
- `REPRODUCE.md` — deterministic reproduction commands;
- `MIXED_PLE_RUNTIME_EQUIVALENCE.json` — exact Python/runtime quantization check;
- `MIXED_PLE_ALLOCATION_AUDIT.json` — selector provenance/coverage.
