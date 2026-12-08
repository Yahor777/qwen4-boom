# BOOM Sensitivity Codec: tensor-level screen

## Математическая постановка

Обычный scalar quantizer в Phase 2/2B минимизировал приблизительно

\[
L = \|e-\hat e\|_2^2.
\]

Проверенная Phase 2C гипотеза:

\[
L_H = (e-\hat e)^T H (e-\hat e),
\]

где \(H\) — cheap surrogate downstream sensitivity. Полный Jacobian логитов не вычислялся. В tensor-level screen использовалась projection-aware approximation

\[
H_h \propto W_h^T W_h,\qquad W_h=[K_h;V_h],
\]

где \(K_h,V_h\) — столбцы real PLE key/value projections, соответствующие 128 components одного head. Это surrogate, потому что реальный путь включает RMS norm, dot-gate, sigmoid signed square root, causal convolution, SiLU, downstream hidden state и logits.

## Weighted scaling

Для фиксированного quantized pattern \(q\):

\[
s^* = \frac{q^T H e}{q^T H q}.
\]

Реализация обрабатывает нулевой denominator возвратом scale 0. Scale сериализуется как BF16. Index serialization — little-endian bitpacked rows; padding только в конце каждой row. Correctness проверена unit tests:

- exact 1-bit pack/unpack roundtrip;
- exact 2-bit pack/unpack roundtrip;
- exact serialized index+BF16 scale roundtrip;
- identity weighted scale equals least-squares scale after BF16 rounding;
- zero denominator returns zero.

Важно: weighted scale оптимизирует scale после выбора indices. Assignment в cheap screen остаётся scalar nearest-neighbor после деления на scale; full cross-coordinate assignment не решался exactly. Поэтому это не complete optimal joint quantization.

## Tensor-level setup

- heads tested: 0, 1, 2, 8, 15;
- fit rows per head: 128 random rows;
- eval rows per head: 192 disjoint random rows;
- fixed seed 20261208;
- byte layout identical across scalar methods: 16 or 32 index bytes + 2 bytes BF16 scale per row;
- codebooks inherited from Phase 2 scalar Lloyd fit and не подбирались по heldout data.

## Results

Mean weighted error ratio versus existing RMS scalar baseline:

| bits | method | mean ratio | mean improvement |
|---:|---|---:|---:|
| 1 | identity optimal scale | 0.99945 | 0.055% |
| 1 | diagonal sensitivity scale | 0.99918 | 0.082% |
| 1 | block-diagonal sensitivity scale | 0.99325 | 0.675% |
| 2 | identity optimal scale | 0.99146 | 0.854% |
| 2 | diagonal sensitivity scale | 0.99059 | 0.941% |
| 2 | block-diagonal sensitivity scale | 0.98683 | 1.317% |

Serialization roundtrip was exact for all iterative-scale methods in the screen.

## Interpretation

Cheap sensitivity-aware scaling improves the surrogate weighted reconstruction error, но improvement только около 0.7–1.3%, far below required 20% screening threshold. Большая часть improvement уже достигается ordinary least-squares scaling; additional benefit from projection sensitivity составляет лишь несколько десятых процента.

Следовательно конкретный cheap BOOM sensitivity codec в текущей форме **не проходит tensor-level screen**. По правилам Phase 2C он не переводился в surrogate inference. Это не доказывает невозможность более сильных методов — например learned codebooks, exact cross-coordinate assignment, task-aware calibration или full nonlinear Jacobian sensitivity — но cheap post-hoc advantage не подтверждён.

## Blockers for stronger versions

1. \(W^T W\) ignores nonlinear gating and downstream hidden state.
2. True sensitivity depends on token context/query and convolution history.
3. Row importance for unseen calibration rows may be impossible to predict from row id alone.
4. Exact weighted integer assignment is a coupled combinatorial problem when H has off-diagonal terms.
5. TASA warning applies: perplexity-aligned sensitivity may not predict reasoning sensitivity.

## Low-rank sensitivity approximation

Дополнительно проверены rank-4/8/16/32 truncations projection-energy \(H\). Они хуже full block-diagonal surrogate в том же weighted scaling setup:

| bits | rank | mean ratio vs full block-diagonal |
|---:|---:|---:|
| 1 | 4 | 1.208 |
| 1 | 8 | 1.098 |
| 1 | 16 | 1.048 |
| 1 | 32 | 1.018 |
| 2 | 4 | 1.203 |
| 2 | 8 | 1.095 |
| 2 | 16 | 1.055 |
| 2 | 32 | 1.024 |

Это ожидаемо для truncated PSD metric и дополнительно показывает, что cheap sensitivity structure не создаёт скрытого большого выигрыша. Full block-diagonal сам даёт только около 1%.
