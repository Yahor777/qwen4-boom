# Phase 2: compression tournament

## Правила

1. Сравнения учитывают bytes/row или bytes/tensor.
2. Fitting на calibration/uniform rows; validation для выбора; heldout только final check.
3. Frobenius error не считается достаточным proof качества.
4. End-to-end surrogate PPL важнее weight error.
5. Не все методы полностью реализованы как production formats; cheap falsification разрешён.

## PLE tournament

| rank | method | bytes/row | size vs BF16 | weight rel error | validation PPL | heldout PPL | verdict |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | scalar Lloyd 2-bit RMS | 34 | 13.3% | 0.3396 | 4.5161 | 7.5805 | лучший подтверждённый aggressive candidate |
| 2 | scalar Lloyd 1-bit RMS | 18 | 7.0% | 0.6006 | 4.5926 | 7.7626 | extreme candidate, degradation больше, но не катастрофическая |
| 3 | GGUF Q2_0 | 36 | 14.1% | 0.7152 | 4.6166 | — | хуже custom scalar по weight error и validation |
| 4 | GGUF Q1_0 | 18 | 7.0% | 0.5997 | 4.6040 | — | comparable extreme baseline |
| 5 | PQ subdim4 k256 | 32 | 12.5% | 0.3249 | — | — | хороший weight error, но нет end-to-end evidence |
| 6 | existing IQ4_NL | 72 | 28.1% | 0.0759 | 4.4142 | — | качественный reference, но недостаточно compact |
| 7 | scalar Lloyd 3-bit RMS | 50 | 19.5% | 0.1833 | — | — | промежуточный candidate |
| 8 | scalar Lloyd 4-bit maxabs | 66 | 25.8% | 0.0913 | — | — | близко к IQ4 по size/quality |

BF16 validation baseline: 4.4655. BF16 full heldout baseline: 7.4901.

## Expert tournament

| method | evidence | verdict |
|---|---|---|
| exact entropy/zstd | Phase 1 ratios около 0.68–0.80 | недостаточно для 10 GB |
| independent weight-space low-rank | Phase 1 huge Frobenius error | отклонён как основной путь |
| activation-aware low-rank | rank128 при 31% size всё ещё 52–60% activation-weighted error | не подтверждён |
| mean/shared expert prediction | Phase 1 error около 0.936 | не подтверждён |
| frequency pruning | skew есть, но хвост substantial; quality не измерен | недоказан |
| GSQ/RCO nonuniform quantization | working IQ3_XXS core, но размер routed experts 11.277 GiB | качественный baseline, недостаточно compact |
| oracle/cache streaming | не compression; oracle всё равно оставляет большой miss traffic | не решает 100 tokens/s |

## Token embedding/output head

Token embedding и output head занимают в текущем core около 0.947 + 0.389 GiB. Это меньше routed experts, но становится существенным после агрессивного expert compression. Подробный tournament не выполнен из-за приоритета главных blockers. Token embedding можно читать row-wise, поэтому residency не обязательна; output head читается каждый token и требует отдельного compute/memory analysis.

## Итог tournament

Единственный clearly positive compression result Phase 2 — low-bit PLE. Для experts нет метода, который одновременно:

1. существенно уменьшает текущий 11.277 GiB routed working set;
2. сохраняет quality;
3. сохраняет random access/runtime feasibility;
4. помогает достичь ≤10 GB total.

Поэтому tournament не выявил complete-model путь к целевому бюджету.
