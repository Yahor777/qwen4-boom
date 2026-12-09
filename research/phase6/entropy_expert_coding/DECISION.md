# DECISION — Phase 6 sensitivity-aware entropy-constrained expert coding

## Verdict

**NO-GO для tested bounded CPU implementation. INCONCLUSIVE для exact official QuIP#/AQLM/VPTQ-style pipelines. BLOCKED для representative MoE/domain PASS из-за insufficient coverage.**

## Количественный итог

Strict low-bit region около ≤1.12 effective bits/original parameter не сохраняет routed expert functions:

- лучший measured strict candidate `vq_d4_k16_resid_joint2pct`: `1.111` bits, validation partial mixture mean `0.762`, p90 `0.848`, full-top8 mean `0.743` на только `12` rows; reserved test подтверждает catastrophic scale: partial mean `0.770`, full-top8 mean `0.763` на `21` rows;
- `vq_d8_k16` при `0.491` bits: partial mean `0.955`;
- `vq_d8_k16_resid_joint5pct` около 0.90 bits (`0.881`): partial mean `0.860`;
- `vq_d4_k16` при `0.952` bits: partial mean `0.827`;
- `vq_d4_k16_resid_joint2pct` около 1.12 bits (`1.111`): partial mean `0.762`;
- даже `vq_d4_k256` при `1.950` bits: partial mean `0.460`, p90 `0.549`, full-top8 mean `0.425` на `12` rows.

Quality gate был mean ≤0.05 и p90 ≤0.10. Даже почти 2-bit VQ остаётся примерно в 9 раз хуже mean gate и не является evidence качества. Поэтому negative result не зависит от нехватки нескольких процентов quality.

**PROJECTED full-E256 storage context** (используя Phase 4 theoretical metadata-free 1-bit E256 baseline 4,026,531,840 bytes): best strict candidate `vq_d4_k16_resid_joint2pct` соответствовал бы примерно `4,474,022,080` bytes против strict expert budget 4,508,783,104 bytes. То есть strict expert-only byte budget сам по себе почти достижим, но measured routed quality catastrophic. Для conservative complete-model Phase 4 floor 1,738,903,048 bytes это всё равно слишком много; это не end-to-end validation и не полный checkpoint size.

## Сравнение representation choices

- Shared sensitivity-scaled VQ намного лучше scalar affine при comparable/smaller bytes: `vq_d4_k64` дает partial mean `0.627` при `1.439` bits, тогда как scalar uniform2 дает `0.807` при `1.718` bits.
- Controlled VQ ablation при одинаковом scale-metadata overhead: sensitivity-scaled `vq_d4_k16` partial mean `0.827` при `0.952` bits против unscaled `vq_d4_k16_noscale` `0.820` при `0.998` bits. Scaling уменьшает entropy rate, но не улучшает quality сам по себе.
- RHT улучшает scalar2 с `0.807` до `0.710` при почти одинаковых bytes, но ошибка остаётся catastrophic.
- Mixed precision внутри matrices не образует competitive Pareto point в tested scalar form: low bit groups dominated by catastrophic binary endpoint error, а entropy/scale overhead делает resulting bits хуже nominal target.
- Selective q8 residual улучшает VQ base (`vq_d4_k16` partial `0.827` → joint5 `0.719`), но недостаточно и увеличивает size до `1.341` bits.

## Sensitivity oracle вывод

Functional sensitivity действительно неuniform: top 5% weights содержат `0.723` joint sensitivity mass. Empirical perturbation validation diagnostic подтверждает ranking: joint top5 error `0.007` против random `0.003` и joint bottom5 `0.000`; diagonal/fullcov значения — `0.007`/`0.005`. Однако storage-feasible group selection видит только top 5% groups с `0.455` mass. Joint residual selector лучше random (`0.719` vs `0.808`), но эффект мал. Это означает, что sensitivity-aware selection полезна как diagnostic/second-order refinement, но сама по себе не решает sub-1.2-bit expert coding.

## Domain/frequency coverage

Frequency coverage insufficient для representative claim: validation median slots/expert `17.0`, only `6/32` experts имеют ≥32 validation slots; full-top8 rows всего `12`. Domain coverage тоже limited: validation содержит только `1` python rows, `3` math rows и `2` javascript rows. Domain-specific active errors для best selective candidate catastrophic во всех sufficiently represented domains, но separated domain regression verdict — **BLOCKED**, не PASS.

## Leakage/evidence audit

- calibration/validation/test exact row overlap = 0;
- validation/test не использовались для training/allocation/tuning;
- BF16 expert weights являются reference;
- activation distribution — SURROGATE relative to full BF16 teacher;
- quantized metrics measured after recoding; Phase 6 CSV не наследует BF16 `fullcovered_mixture_p90` или другие quantized metrics.

## Что не доказано

Это не доказательство невозможности всех algorithms. Не реализованы exact official QuIP# E8 lattice/LDLQ, AQLM additive beam search/joint block optimization, learned entropy-constrained VQ и full inverse-Hessian VPTQ. Они могут улучшить rate-distortion, но должны быть проверены экспериментально с физическими bytes и routed functional error.

## GO/NO-GO ответ

**Можно ли сохранить высокочувствительную часть функции и агрессивно кодировать остальную для practical ≤1.12 bits/param?** В tested bounded implementation — **нет**. Наиболее перспективное направление — sensitivity/hessian-aware vector quantization plus selective residual и fused entropy decoding, но текущий rate-distortion frontier остаётся catastrophic даже около 2 bits/param.

## Воспроизведение

```bash
# Если data/phase5_activation_dump_test отсутствует, сначала подготовьте capture.
# Скрипт требует локальный llama.cpp checkout с activation hook patch и external
# model shards; веса не коммитятся. Пути переопределяются LLAMA_CPP_ROOT/MODEL_FIRST/NGRAM_BF16/OUT_DIR/CORPUS.
# OUT_DIR для нового capture должен отсутствовать или быть пустым; script не удаляет старые captures.
# Capture пишет capture_manifest.json и копии corpus/domain labels; runner читает их
# и проверяет sha256. Для non-default OUT_DIR передайте тот же путь через --activation-dump.
# Custom corpus требует sidecar <corpus>.domains с одной меткой на строку либо --domain-labels.
# Tokenizer-compatible JSON автоматически кешируется из pinned HF revision, если --tokenizer не задан.
experiments/phase6/entropy_expert_coding/capture_mixed_activations.sh
PYTHONPATH=src:. python3 experiments/phase6/entropy_expert_coding/run_phase6_screen.py --experts 32
python3 experiments/phase6/entropy_expert_coding/make_phase6_deliverables.py
PYTHONPATH=src:. python3 -m pytest -q tests/test_phase6_entropy_expert_coding.py
```

Packaged activation corpus sha256: `2787edf528c0db8647bb5967a74ae70fa31a36689508052125b76212c8cfa4eb`.

Raw artifacts: `results/phase6/entropy_expert_coding/phase6_raw.json`, `RATE_DISTORTION.csv`, `SENSITIVITY_ORACLE.json`, `PHYSICAL_STORAGE.json`.
