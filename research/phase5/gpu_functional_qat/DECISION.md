# Phase 5 GPU Sub-1-Bit Functional Quantization — DECISION

## Итоговый вердикт

**NO-GO для расширения и полной компрессии.**

Exact QMoE-style full-row ternary representation действительно помещается в sub-1-bit storage на representative layer 10, но функциональное качество catastrophic. Bounded functional QAT улучшает результат при тех же физических байтах, однако остаётся примерно на порядок хуже quality gate. Следовательно, механическая компактность representation не равна сохранению функции experts.

Это **isolated-layer research screen** для layer 10. Он не является полной репликацией end-to-end QMoE, не является end-to-end validation модели и не является evidence для RX570. GPU — Tesla T4.

## Ответ на главный вопрос

**Можно ли сохранить функции всех 256 experts при approximately 1 bit/original parameter через activation-aware quantization, entropy coding и bounded functional QAT?**

В проверенной постановке — **нет**:

1. **storage да:** correct QMoE dictionary coding даёт **0.9074 effective bits/original expert parameter** включая scales, row offsets, amortized dictionary и layer header.
2. **quality нет:** mean routed mixture relative L2 **1.0573** (105.73%) вместо ≤0.05; p90 **1.2882** (128.82%) вместо ≤0.10.
3. **coverage нет:** full-layer GO невозможен уже по support: только **157/256** experts имеют validation support ≥32; **49/256** имеют <8 validation slots и являются BLOCKED; ещё **50/256** low-confidence.
4. **bounded functional QAT недостаточен:** лучший exact-byte subset arm снижает subset joint error с **0.4829** до **0.3611** (−25.2%), но это всё ещё в 7.2 раза хуже mean gate 0.05; per-expert output error остаётся около **0.89–0.98**.

Subset success не считается full-layer success. Тем более здесь нет даже subset success по заранее записанному gate.

## Experiment 0 — ресурсы, данные, leakage

GPU environment зафиксирован в `results/phase5/gpu_functional_qat/GPU_ENVIRONMENT.json`:

- Tesla T4, 15,636,037,632 bytes VRAM total, около 15.28 GB free перед экспериментом;
- torch `2.14.1+cu130`, CUDA available;
- compute processes перед стартом отсутствовали;
- RAM около 31 GiB, disk free около 21.5 GB.

Оригинальные BF16 expert weights получены через HTTP range reads без скачивания полного checkpoint:

- `gate_up_proj`: shape `[256,1024,2048]`, 1,073,741,824 bytes, sha256 `510decc78a87babb...`;
- `down_proj`: shape `[256,2048,512]`, 536,870,912 bytes, sha256 `c2a1d0771c2a1469...`;
- router: 1,048,576 bytes;
- layer10 cache total: 1,611,661,312 bytes.

Проверка architecture convention против GGUF decomposition: first 512 rows соответствуют gate с cosine **0.9643**, second 512 rows соответствуют up с cosine **0.9646**; cross-cosine около 0.024. Поэтому split `gate_up = [gate; up]` подтверждён для этого screen.

Routed activations:

- 14,336 processed token positions layer 10;
- real runtime capture из controlled `IQ3_XXS core + BF16 PLE` llama.cpp pipeline;
- original BF16 router reconstruction имеет top1 overlap **1.0** и top8 mean overlap **1.0** относительно captured runtime ids;
- это настоящие routed runtime activations, но **SURROGATE** относительно full BF16 teacher, потому что full BF16 inference недоступен.

Leakage-controlled split:

- calibration **8,601** tokens;
- validation **2,877** tokens;
- reserved test **2,621** tokens;
- exact positional overlap count **0**;
- source slice overlap count **0**;
- validation/test не использовались для Hessians, training, parameter selection или tuning.

Файл аудита: `results/phase5/gpu_functional_qat/DATA_AUDIT.json`.

## Experiment 1 — correct QMoE baseline

Метод соответствовал заранее записанному протоколу:

- original BF16 weights layer 10;
- routed conditional Hessians только по calibration rows;
- deterministic QMoE cap `4 * mean_slots = 1075` rows/expert;
- full-row asymmetric ternary `{row_min,0,row_max}`;
- `percdamp=0.1`, blocksize128, no actorder;
- correct GPTQ compensation от dequantized ternary values;
- gate/up используют общий input Hessian;
- down Hessian построен по intermediate activations uncompressed reference expert;
- actual official QMoE fixed-to-variable UINT16 dictionary coding;
- dictionary roundtrip проверен и на synthetic selftest, и на quantized row;
- E256/top-8 сохранены, experts не удалялись.

### Storage result

Из `PHYSICAL_STORAGE.json` и `QUANTIZATION_RESULTS.csv`:

| metric | value |
|---|---:|
| mean total effective bits/original expert parameter | **0.907429** |
| min/max per-expert total bits/param | **0.738617 / 1.016897** |
| mean actual QMoE payload bits/param | **0.839650** |
| weighted zero fraction | **0.875223** |
| raw fixed 2-bit payload, для контекста | **2.0** |
| storage gate ≤1.12 | **PASS** |

Physical accounting включает UINT16 payload, row offsets, BF16 min/max scales, amortized official dictionary 524,288 bytes и 4096-byte layer header. Dictionary/header amortized по 256 experts layer scope.

### Quality result

Full routed joint mixture на validation после замены contributions quantized experts:

| metric | value | gate |
|---|---:|---:|
| mean relative L2 | **1.057283** | ≤0.05 |
| p90 relative L2 | **1.288152** | ≤0.10 |
| max relative L2 | **1.592875** | — |

Per-domain mean mixture error:

| domain | mean | p90 |
|---|---:|---:|
| english | 1.1202 | 1.3053 |
| russian | 1.1442 | 1.3071 |
| python_code | 1.0891 | 1.2957 |
| math | 1.1029 | 1.3114 |
| json_tool | 1.0677 | 1.3126 |
| javascript | 0.9739 | 1.2282 |
| polish | 0.9030 | 1.1906 |

Каждый домен catastrophic; нет скрытого «хорошего» домена. Conditional per-expert output error по 243 experts с nonzero validation support: median **1.2530**, mean **1.2391**, min **0.7031**, max **1.5725**. Даже лучший expert далеко не проходит.

### Сравнение с существующими Q2/Q3 результатами

Это не identical metric во всех деталях, но важный контекст:

- Phase 3 output-aware лучший `g2_weighted_2bit_g64`: mean mixture error **42.96%**, но размер **2.310–2.391 bits/param**. Он качественно лучше exact ternary sub-1-bit baseline, но всё равно catastrophic и тоже NO-GO.
- Phase 3/4 Q2/Q3 expert-QAT показал, что QAT может сильно снижать local error, но Q2 даже после QAT оставался RMS порядка **0.55–0.63** на synthetic surrogate, а implemented Q2 E256 minimum был **8.307 GB expert-only**, то есть не решал strict complete budget.
- Текущий exact QMoE ternary намного компактнее (**0.907 bit/param**), но full routed quality хуже: mean mixture **105.7%**.

Вывод: переход от Q2 к sub-1-bit ternary даёт storage win ценой дополнительного catastrophic quality collapse. Ни один из этих вариантов не проходит quality gate.

## Experiment 2 — bounded functional QAT

Запуск был justified: storage gate пройден, quality gate провален. Validation не использовалась для training.

### Arm A: fixed-code endpoint QAT

Чтобы сравнение было byte-exact, ternary codes были frozen. Обучались только per-row asymmetric endpoint magnitudes gate/up/down через nonlinear expert output и router-weighted subset mixture objective. Поскольку codes неизменны, UINT16 payload, row offsets, scales count, dictionary и metadata **byte-identical**.

Best convergence arm `1000 steps, batch512`:

| metric | untrained | trained |
|---|---:|---:|
| selected-subset joint mean | 0.482915 | **0.361148** |
| selected-subset joint p90 | 0.824282 | **0.627573** |
| mean trained conditional expert error | — | **0.944494** |

Это improvement **25.2% relative** для subset joint error, но absolute quality catastrophic. Расширение с 200 до 1000 steps почти не меняет результат (0.3620 → 0.3611), то есть это близко к практическому ceiling fixed-code endpoint representation, а не просто недообучение.

### Arm B: assignment-aware STE QAT under strict payload ceiling

Дополнительный exploratory arm разрешал latent weights менять hard ternary assignments через straight-through estimator. Physical ceiling enforced без validation: deterministic magnitude pruning только до удовлетворения payload budget, затем validation evaluation. Padded comparison conservative: trained artifact считается размером baseline даже если payload стал немного меньше.

| arm | subset joint mean | subset joint p90 | mean trained expert error |
|---|---:|---:|---:|
| STE lambda10 | 0.374336 | 0.659463 | 0.968357 |
| STE lambda100 | 0.387737 | 0.681123 | 0.996605 |

Assignment-aware STE не превосходит fixed-code endpoint QAT при strict byte ceiling. Ему требуется существенное pruning активных latent weights для возврата в payload budget. Это не является доказательством невозможности всех возможных QAT алгоритмов, но является negative evidence для bounded practical STE variant.

Важно: subset joint error нельзя напрямую сравнивать с full-layer baseline mixture error, потому что в subset arm заменяются только 4 selected experts, а остальные остаются reference. Valid comparison внутри arm — untrained vs trained при одинаковом replacement set и physical bytes.

## GPU budget

Conservative wall-clock sum GPU-related research scripts:

- activation capture: **153.12 s**;
- correct QMoE baseline including Hessians/quantization/eval: **44.29 s**;
- endpoint QAT short+convergence runs: **31.31 s**;
- two assignment-aware STE runs: **43.31 s**;
- total: **272.03 s = 4.53 min** из лимита 15 min.

Это conservative wall time, включающее CPU encoding/evaluation gaps внутри GPU scripts, поэтому чистое GPU compute меньше. Peak VRAM в отдельных стадиях: baseline около **3.80 GB**, STE около **2.79 GB**. Это Tesla T4 research measurements only.

## Какие гипотезы опровергнуты

1. **«Correct QMoE entropy coding сам по себе решает проблему»** — опровергнуто: storage действительно sub-1-bit, но routed mixture catastrophic.
2. **«Прошлые failures были только следствием неправильного symmetric grid/alpha/zlib»** — опровергнуто для данного isolated-layer screen: exact min/max grid, correct damping/compensation и actual dictionary всё равно catastrophic.
3. **«Functional objective при тех же bytes быстро восстанавливает ternary representation»** — опровергнуто в bounded fixed-code/endpoint и STE variants: improvement есть, но он далёк от 5%/10% gate.
4. **«Subset screen можно масштабировать в full-layer GO»** — нет: quality fail и support coverage fail.

## Что именно не доказано

- Не доказана невозможность всех forms of full-model training-aware quantization.
- Не доказана невозможность custom non-ternary entropy-coded codebooks, mixed precision, learned positions с exact entropy-constrained optimization или architecture co-design.
- Не измерялся end-to-end logits KL/perplexity после интеграции compressed experts в runtime.
- Не выполнялась sequential multi-layer compression. Это isolated layer10 screen.
- Activations являются real routed runtime activations controlled surrogate pipeline, но не full BF16 teacher activations.

## Воспроизведение

Основные команды на research VM layout:

```bash
PYTHONPATH=src python3 experiments/phase5/gpu_functional_qat/audit_environment.py
PYTHONPATH=src python3 experiments/phase5/gpu_functional_qat/build_corpus.py
python3 experiments/phase5/gpu_functional_qat/fetch_layer10_bf16.py
experiments/phase5/gpu_functional_qat/capture_activations.sh
PYTHONPATH=src python3 experiments/phase5/gpu_functional_qat/run_qmoe_baseline.py
PHASE5_QAT_STEPS=1000 PHASE5_QAT_BATCH=512 PHASE5_QAT_LR=0.02 \
  PYTHONPATH=src python3 experiments/phase5/gpu_functional_qat/run_functional_qat.py
PHASE5_STE_LAMBDA=100 PYTHONPATH=src python3 experiments/phase5/gpu_functional_qat/run_ste_qat.py
python3 experiments/phase5/gpu_functional_qat/consolidate_qat_results.py
```

`run_functional_qat.py` пишет arm-specific `ENDPOINT_QAT_RESULTS.csv` и `endpoint_qat_raw.json`; consolidated `FUNCTIONAL_QAT_RESULTS.csv` регенерируется только отдельной командой consolidation. Capture записывает `capture_meta.json` с sha256 corpus, а baseline/QAT проверяют соответствие capture, manifest, weights и Hessian cache перед использованием.

Официальный QMoE source reference: commit `9110baa9466f2a7d8590e3c5dc3a5e11f7446604`.

## Файлы результатов

- `results/phase5/gpu_functional_qat/GPU_ENVIRONMENT.json`
- `results/phase5/gpu_functional_qat/QUANTIZATION_RESULTS.csv`
- `results/phase5/gpu_functional_qat/FUNCTIONAL_QAT_RESULTS.csv`
- `results/phase5/gpu_functional_qat/STE_QAT_RESULTS.csv`
- `results/phase5/gpu_functional_qat/PHYSICAL_STORAGE.json`
- `results/phase5/gpu_functional_qat/DATA_AUDIT.json`
- raw logs/json в том же каталоге
- reproducible scripts в `experiments/phase5/gpu_functional_qat/`

## Final decision

**NO-GO.** Не запускать полную компрессию и не масштабировать текущий exact QMoE/functional-QAT route без принципиально нового метода. Sub-1-bit physical storage достижим, но сохранение nonlinear expert functions при этом storage в проверенных методах отсутствует.
