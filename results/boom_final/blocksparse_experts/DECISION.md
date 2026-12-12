# H-speed block-structured sparse expert screen: решение

Статус: **FAIL для static block-structured deletion как пути к strict active-byte budget**. Это не отрицание всех sparse/learned/factorized классов: retraining, динамическое вычисление, low-rank/shared structure и качество полного downstream здесь не доказаны и не опровергнуты окончательно. Результат означает, что optimistic deletion pilot не даёт основания строить packed sparse block operator.

Ветка worker: `devin/boom-worker-speed-20261212-1407`; стартовый HEAD цикла `d6268987f8fdc29ae3e1102c80b72fc51da540d0`.

## Гипотеза

Если gate/up/down expert matrices допускают hardware-aligned удаление блоков \(B\times B\), то можно сохранить функцию expert при существенно меньшем числе активных bytes. Проверялась не width-only и не whole-expert removal, а двумерная блочная sparsity весов.

Для строки expert output \(y\) и sparse output \(\hat y\) использована относительная ошибка

\[
e=\frac{\lVert \hat y-y\rVert_2}{\lVert y\rVert_2},
\]

где reference — unmasked dequantized q3_K expert computation. Ошибка sparse относительно q3 reference не включает исходную q3-vs-BF16 quantization error, поэтому это optimistic для sparse.

## Данные и воспроизводимость

Модель:

- `/home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf`
- bytes `18795708096`
- sha256 `803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2`

Capture:

- `/home/ubuntu/boom-speed-artifacts/blocksparse/layer10_expert_compact_capture.npz`
- sha256 `e045662a2c9514e592f64292a296ba3292775700674934030683178033fe0943`
- 90 positions; train sequences 0-2 (`english/russian/python_code/math/other`), heldout sequences 3-4 (`json_tool/javascript/polish`).
- Выбрано 32 experts с train count >=3 и хотя бы одним heldout slot. Heldout slot coverage этого набора 46.875%, routed probability mass coverage 42.526%.

Код и artifacts:

- `screen_blocksparse.py` sha256 `454ed17352d0196434cc83a8317355d68bfb19a3a25b24835dd53e1719baf05e`
- `blocksparse_screen_l10.json` sha256 `aab6cb0b764c43542de7c723c25ccb95ed8048ffb2693f3b5747dc0bfa31695d`
- `refine_exact_tile_sensitivity.py` sha256 `9aed476df753af06e37e73144321f9c42540d5197d276c0601e35ff0ee56572c`
- `blocksparse_exact_tile_sensitivity_l10_b64.json` sha256 `83ac02c708105ffdd389fafda728127860fb4cb136871a4a4efe31e67ba848cc`

Точные команды:

```bash
OPENBLAS_NUM_THREADS=16 python3 results/boom_final/blocksparse_experts/screen_blocksparse.py \
  --max-experts 32 --random-seeds 1

OPENBLAS_NUM_THREADS=8 python3 results/boom_final/blocksparse_experts/refine_exact_tile_sensitivity.py
```

Fused gate/up orientation проверена перед screen: first half gate / second half up даёт cosine `0.970` к native mixture на первой строке, swapped interpretation только `0.875`. Это не bitwise validation, но достаточно для относительного pruning screen.

## Exact byte accounting

Dense q3d6 routed expert-pair bytes: `1,351,680 B/expert`.

Основная optimistic accounting model: существующий q3_K effective payload rate `3.4375 bit/value`, index как минимум из bitmap `1 bit/tile` или `uint16` indices, plus 64 B expert header. Это **lower-bound** model: arbitrary tiles могут потребовать дополнительные scale metadata, поэтому реальный hardware format будет не меньше. JSON также содержит exact byte counts для hypothetical concrete `3bit + fp32 scale/tile + align4/align32` record format; этот concrete format не был numerically validated и не является доказательством lossless representation.

`B1 routed MB/tok` использует measured whole-expert demand `432.5376 MB/token`. `perfect-B16 MB/out` использует impossible-perfect acceptance upper benefit `151.139413 MB/output`; оба исключают dense/head/PLE traffic.

| block | retention | optimistic bytes/expert | byte ratio | B1 routed MB/tok | perfect-B16 MB/out |
|---:|---:|---:|---:|---:|---:|
| 16 | 0.75000 | 1015360 | 0.7512 | 324.92 | 113.53 |
| 16 | 0.50000 | 677440 | 0.5012 | 216.78 | 75.75 |
| 16 | 0.25000 | 339520 | 0.2512 | 108.65 | 37.96 |
| 16 | 0.12500 | 170560 | 0.1262 | 54.58 | 19.07 |
| 16 | 0.03125 | 43072 | 0.0319 | 13.78 | 4.82 |
| 32 | 0.75000 | 1014208 | 0.7503 | 324.55 | 113.40 |
| 32 | 0.50000 | 676288 | 0.5003 | 216.41 | 75.62 |
| 32 | 0.25000 | 338368 | 0.2503 | 108.28 | 37.83 |
| 32 | 0.12500 | 169408 | 0.1253 | 54.21 | 18.94 |
| 32 | 0.03125 | 42496 | 0.0314 | 13.60 | 4.75 |
| 64 | 0.75000 | 1013920 | 0.7501 | 324.45 | 113.37 |
| 64 | 0.50000 | 676000 | 0.5001 | 216.32 | 75.59 |
| 64 | 0.25000 | 338080 | 0.2501 | 108.19 | 37.80 |
| 64 | 0.12500 | 169120 | 0.1251 | 54.12 | 18.91 |
| 64 | 0.03125 | 42352 | 0.0313 | 13.55 | 4.74 |

Strict routed-only budget `1 MB/output` требует retention:

- batch1: `0.00231194` = **0.231%**;
- impossible-perfect batch16: `0.00661641` = **0.662%**.

Даже при 3.125% retention — в 13.5x выше batch1 threshold и в 4.7x выше perfect-B16 threshold — active routed bytes остаются `13.55-13.78 MB/token` batch1 или `4.74-4.82 MB/output` perfect-B16, то есть всё ещё выше strict 1 MB/output. При этом quality уже collapsed (ниже).

## Functional sensitivity matrix

`oracle` — non-deployable optimistic test-oracle sensitivity mask, selected using the same heldout activations on which it is evaluated. `train` — causal train-only sensitivity. `random` — random tile control. `width` — static width-style control for comparison only, не H7 progressive dynamic width и не рекомендация возвращаться к width-only.

| block | retention | oracle heldout rel.err | train rel.err | random | static width unstruct. |
|---:|---:|---:|---:|---:|---:|
| 16 | 0.75000 | 0.5164 | 0.6767 | 0.7216 | 0.4707 |
| 16 | 0.50000 | 0.7683 | 0.8938 | 0.9182 | 0.6818 |
| 16 | 0.25000 | 0.9340 | 0.9824 | 0.9901 | 0.8449 |
| 16 | 0.12500 | 0.9824 | 0.9973 | 0.9987 | 0.9161 |
| 16 | 0.03125 | 0.9990 | 0.9999 | 1.0000 | 0.9681 |
| 32 | 0.75000 | 0.5735 | 0.6935 | 0.7209 | 0.4707 |
| 32 | 0.50000 | 0.8095 | 0.8968 | 0.9177 | 0.6818 |
| 32 | 0.25000 | 0.9560 | 0.9833 | 0.9900 | 0.8449 |
| 32 | 0.12500 | 0.9895 | 0.9976 | 0.9985 | 0.9161 |
| 32 | 0.03125 | 0.9998 | 0.9999 | 1.0000 | 0.9681 |
| 64 | 0.75000 | 0.6090 | 0.7017 | 0.7248 | 0.4707 |
| 64 | 0.50000 | 0.8488 | 0.9017 | 0.9177 | 0.6818 |
| 64 | 0.25000 | 0.9687 | 0.9840 | 0.9896 | 0.8449 |
| 64 | 0.12500 | 0.9925 | 0.9977 | 0.9986 | 0.9161 |
| 64 | 0.03125 | 0.9998 | 1.0000 | 0.9999 | 0.9681 |

Выводы:

1. Даже optimistic test-oracle masks при 75% retention имеют local expert relative error `0.516-0.609`. Это хуже published dense IQ2_S layer10 test error `0.328` при approximately equal byte ratio `0.745`, хотя published control имеет другой layer-wide measurement protocol, поэтому сравнение directional rather than exact downstream equivalence.
2. Random tile deletion почти не хуже sensitivity masks на low retention; first-order sensitivity не находит достаточно ценную структуру.
3. При 3.125% retention ошибка `~1.0`: output effectively destroyed. Для strict budget нужно ещё 4.7-13.5x меньше bytes.
4. Static width control numerically лучше tile deletion, но сам по себе уже был rejected и всё равно не даёт нужного порядка bytes; это не основание повторять width-only.

## Exact single-tile deletion refinement

Чтобы не полагаться только на first-order importance, для block64 измерен exact output delta от independent deletion каждого tile. Combined mask всё ещё optimistic, потому что interactions между одновременно удалёнными tiles не re-optimized.

| retention | train exact-delete rel.err | test-oracle exact-delete rel.err |
|---:|---:|---:|
| 0.75000 | 0.6817 | 0.5523 |
| 0.50000 | 0.8662 | 0.7656 |
| 0.25000 | 0.9667 | 0.9192 |
| 0.12500 | 0.9930 | 0.9693 |
| 0.03125 | 0.9999 | 0.9987 |

Exact single-delete oracle немного улучшает first-order block64 (`0.5523` против `0.6090` при 75%), но не меняет вывод даже качественно.

## Resources during useful jobs

Machine evidence sampled in JSON:

- 32 vCPU, RAM total `135065149440 B`; screen peak RSS `756940800 B`; exact refinement peak RSS `690561024 B`.
- Disk free `~470.81 GB`; reserve constraint preserved.
- GPU Tesla T4 15360 MiB was present but essentially unused by this CPU screen (`208 MiB`, 0-3% sampled); this is not T4 kernel evidence and not RX570 evidence.
- Screen elapsed `48.54 s`; exact refinement elapsed `26.37 s`; observed load average during screen `5.57-7.83` on 32 vCPU. No artificial saturation or additional downloads.

## Limitations

- Compact capture содержит только 90 positions и few heldout slots per expert.
- Hidden inputs в capture — f16 analysis copies, not bit-exact BF16 runtime tensors.
- Source manifest marks layer10 MoE capture as contaminated diagnostic control; поэтому это feasibility screen, not final quality proof.
- Нет retraining, bias correction или full-model downstream injection.
- Local expert output error не равен full-model KLD/PPL, но ошибки порядка 0.5-1.0 достаточно велики, что packed operator не оправдан.
- Concrete packed format в byte ledger не numerically validated; поэтому optimistic q3-equivalent lower bound использован для главного вывода.

## Decision

**FAIL / negative result.** Не implement packed sparse block operator на T4 и не готовить Polaris sparse backend на основании этого pilot: quality/active-byte benefit отсутствует уже на optimistic oracle masks, а strict budget требует ещё на порядок меньше bytes, где measured output полностью разрушен.

Следующий полезный pivot по owner instruction: intermediate integration — current PR65 CPU/CUDA/Vulkan-compatible runtime, same-backend parity/fault controls, CPU_REPACK/direct-I/O/lazy-read controls и compact QSA. В частности, worker уже имеет validated same-backend hostcache-vs-streamed parity и fail-closed injection artifacts; missing PR65 delta для streamed-read exception propagation/test-only fault injection должен быть передан как integration handoff, а не повторно исследовать cache/Belady/width-only.
