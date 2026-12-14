# Phase 2C: мини-турнир codec candidates

## Scope

Tensor-level screen на реальных BF16 PLE rows. Heads 0/1/2/8/15, 128 fit rows и 192 disjoint eval rows на head, seed 20261208. Sensitivity metric — projection-energy surrogate \(H=W^TW\) для реальных PLE key/value projections. Это не full Jacobian и не independent proof downstream quality.

Кандидаты:

1. existing scalar Lloyd 1-bit RMS;
2. existing scalar Lloyd 2-bit RMS;
3. sensitivity-weighted scalar scale;
4. vector quantization group dimension 4;
5. mixed 1/2-bit allocation under mean row budget.

Serialization учитывает fixed per-row payload. Shared codebooks настолько малы, что не меняют GB-scale accounting, но указаны отдельно. Для dense row-major format row indexes не нужны; sparse correction format потребовал бы дополнительные row ids/flags.

## Результат sensitivity-weighted scalar scaling

Best improvement vs existing RMS scalar при одинаковом byte layout:

- 1-bit block-diagonal sensitivity scale: **0.675%** mean weighted-error improvement;
- 2-bit block-diagonal sensitivity scale: **1.317%** mean weighted-error improvement.

Это far below required 20%. Ordinary least-squares scaling уже даёт большую часть эффекта; сама projection sensitivity добавляет лишь малую долю.

## Vector/group quantization

Group dimension 4, codebook trained only on fit rows. 4-bit/group = 16 bytes/row, 8-bit/group = 32 bytes/row. BF16 serialized centers. 4-bit nibble pack/unpack roundtrip tested exactly.

Mean paired ratio across five heads:

| comparison | bytes/row | weighted-error ratio | improvement |
|---|---:|---:|---:|
| VQ4D 4-bit vs scalar Lloyd 1-bit | 16 vs 18 | 0.9844 | **1.56%** |
| VQ4D 8-bit vs scalar Lloyd 2-bit | 32 vs 34 | 0.9532 | **4.68%** |

VQ consistently slightly better in this surrogate screen, но improvement далеко ниже 20% threshold. По правилу Phase 2C эти candidates не переводились в surrogate inference. Это не опровержение всех learned/optimized vector codecs; это отрицательный результат для cheap post-hoc group VQ.

## Mixed-bit allocation

Budget-compatible mixed layout:

- 1-bit rows: 18 bytes/row;
- 2-bit rows: 34 bytes/row;
- mean 21.83 bytes/row, что масштабируется примерно до 3.493 GB для 160.004M rows before file-level metadata.

На этом budget высокая projection-energy rows получали 2-bit, остальные 1-bit. Результат не лучше random allocation:

| comparison | mean ratio |
|---|---:|
| deterministic projection-energy allocation / random allocation | 1.0021 |

То есть cheap deterministic energy ranking не даёт даже tensor-level benefit. Это подтверждает отдельный blocker: sensitivity для невидимых rows нельзя надёжно предсказать таким простым признаком. Frequency of access тем более не является functional importance.

## Physical storage scaling

| format | logical bytes/row | full PLE bytes for 160,003,584 rows | within 3.5 GB? |
|---|---:|---:|---|
| scalar 1-bit + BF16 scale | 18 | 2.880 GB | yes |
| VQ4D 4-bit/group | 16 + shared codebooks | 2.560 GB | yes |
| mixed mean allocation | 21.83 | ~3.493 GB | marginally |
| scalar 2-bit + BF16 scale | 34 | 5.440 GB | no |
| VQ4D 8-bit/group | 32 + shared codebooks | 5.121 GB | no |

Не включены possible filesystem alignment/decoder tables beyond tiny codebooks. Для random access fixed-width rows удобны; переменная mixed precision требует row index/offset table или fixed stride, что добавляет overhead. Этот overhead делает marginal mixed 3.493 GB ещё менее attractive.

## Codec tournament verdict

Ни один tested cheap codec не достиг предварительного критерия ≥20% reduction downstream-sensitive error при одинаковом размере. Лучший результат — VQ4D 8-bit, около 4.7% against scalar2, но это недостаточно и всё равно превышает 3.5 GB full-PLE budget. VQ4D 4-bit fits budget и slightly beats scalar1, но improvement только 1.6% и не доказывает downstream quality.

Следовательно нового убедительного PLE candidate ≤3.5 GB **нет**. Более сильные методы потребовали бы learned codebooks/assignment или task-aware calibration, что уже выходит за подтверждённый cheap post-hoc codec и не гарантирует reasoning robustness.
