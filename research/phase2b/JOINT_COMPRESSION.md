# Phase 2B: cooperative functional compression

## Что реально проверено

Реализован layer-level эксперимент `experiments/phase2b_expert_functional.py`:

- использованы реальные captured activations;
- routing ids совпадают с top-8 router logits exactly для 2048/2048 checked tokens в layer 0;
- router weights восстановлены как softmax probabilities и normalized over selected top-8, matching `norm_w=true` в llama.cpp;
- reference outputs вычислены из dequantized IQ3_XXS expert weights;
- shared expert исключён, потому что он одинаков во всех compared variants;
- calibration/evaluation split по disjoint token positions;
- independent pruning + down-projection refit сравнён с joint coordinate correction.

Это не end-to-end logits/PPL. Это именно cheap layer-level screening.

## Предварительный маловыборочный эксперимент

Первый layer-0 test использовал только 256 tokens, из них 128 calibration. Unique active experts: 200. Это означает extremely few calibration occurrences per expert, поэтому refit был structurally underdetermined. Результат всё равно информативен как negative cheap screen, но не является окончательным falsification большего calibration режима.

Для width 256 output-contribution pruning:

- direct pruned joint routed-output error: 0.379;
- independent refit error: 0.733;
- joint coordinate correction error: 0.855;
- joint improvement vs independent: -16.6%.

То есть joint correction не только не дал требуемых ≥20% улучшения, но и ухудшил held-out error. Основная причина с высокой вероятностью — overfitting и невозможность reliably estimate hundreds of down-projection coefficients из нескольких occurrences на expert.

## Математическая интерпретация

Joint loss действительно содержит cross-error terms:

\[
L_{joint}=E[\sum_i p_i^2\|e_i\|^2+2\sum_{i<j}p_ip_j\langle e_i,e_j\rangle].
\]

Наличие cross terms само по себе не означает exploitable cancellation. Чтобы использовать их, нужно достаточно данных для устойчивого estimating error covariance и компенсации. При extreme expert sparsity sample complexity становится главным ограничением: 256 experts × wide down projections не могут быть надёжно fitted из нескольких routed occurrences per expert.

## Текущий статус

**INCONCLUSIVE с negative preliminary evidence.** Условие продолжения — минимум 20% held-out improvement — не выполнено. Более крупный 1024-token run используется для уточнения independent pruning/refit, но даже он даёт в среднем лишь около 19 train occurrences per active expert в layer 0, что недостаточно для width-256 coefficient estimation без strong prior/regularization.

## Что могло бы опровергнуть negative conclusion

1. Гораздо больший calibration corpus с stable routing.
2. Low-dimensional/shared correction module вместо пер-expert dense refit.
3. RAZOR/HOPE-style replacement-aware pruning с proven held-out benefit.
4. Output-aware quantization that explicitly minimizes joint error without dense coefficient blowup.

Ни один из этих вариантов пока не измерен end-to-end в данном репозитории.
