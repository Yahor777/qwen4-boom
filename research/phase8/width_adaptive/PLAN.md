# Phase 8 PLAN — Width-Adaptive MoE functional rank oracle

## Заранее зафиксированные критерии

GO для deployable кандидата: сохраняются все 256 expert identities и top-8 routing; physical expert payload соответствует width 96–144 и не превышает width128 reference около 4.121 GB для experts; validation mean active-slot relative L2 ≤0.05 и p90 ≤0.10 без catastrophic domain regressions. Это необходимое, но не достаточное условие для complete-model GO.

STOP для reconstruction route: если real-data functional rank oracle при r=144 уже даёт relative Frobenius/output error выше 0.05 на sufficiently represented experts, низкая ширина не может satisfy the same quality target по Eckart–Young, поэтому selection/refit/quantization optimization не запускается.

INCONCLUSIVE/BLOCKED, а не PASS: если per-expert routed evaluation slots не превышают tested rank, document-independent split невозможен, Python/JavaScript/math coverage слишком мал или activations не являются sufficiently independent. Нулевая sample-matrix tail error при `n <= r` считается sample-count artifact и не используется как positive evidence.

## Протокол

- CPU only; GPU запрещён.
- Original pinned BF16 checkpoint `Qwen/Qwen4-35B-A3B` revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`; полный checkpoint не скачивается.
- Layers 0, 10, 20, 39.
- Calibration-only routing frequency выбирает high/medium/low-frequency experts per layer. Routed activations обязательны; random inputs не используются для functional claims.
- Primary split — по independent source documents/lines, а не random positions внутри одного документа. Если existing capture содержит слишком мало документов, это записывается как BLOCKED/limitation, а position split используется только как secondary diagnostic.
- Validation/test не используются для expert selection, covariance estimation, channel selection, SVD directions, down refit, quantization или tuning.

## Experiment 0

Для каждого selected expert вычисляются intermediate activations `h=SiLU(Gx)⊙U x`, output `Y=hD^T`, channel Gram/covariance, channel contributions, output singular/eigen spectra, effective rank и Eckart–Young oracle errors для `r=64,96,112,128,144,192,256,384`.

Oracle является necessary lower bound и не называется deployable model.

## Experiment 1, только если oracle informative

Сравниваются calibration-only methods:

- activation magnitude selection;
- output-contribution norm selection;
- greedy covariance-residual / orthogonal matching pursuit style selection;
- GS-MoE Nyström leverage selection `1 - lambda diag((C+lambda I)^-1)`;
- least-squares down refit minimizing calibration output error.

Сначала BF16 retained factors, затем INT3/INT4 physical candidates с real scales/metadata/alignment accounting.

## Accounting

`N(r)=40*256*3*2048*r`. Reference formula: `bytes/expert=3*2048*r/2+4*(2*r+2048)` for INT4 with FP32 per-output-row scales. Additional width maps, alignment/padding, container metadata and residual/export overhead must be explicit. Oracle rows are diagnostics and not deployable storage.

## Deliverables

`OUTPUT_SPECTRA.npz`, `CHANNEL_GRAM.npz`, `RANK_ORACLE.csv`, `WIDTH_RATE_DISTORTION.csv`, `TOKENWISE_ERRORS.csv`, `SELECTED_CHANNELS.npz`, `PHYSICAL_LAYOUT.json`, `DATA_AUDIT.json`, `REPRODUCE.md`, `DECISION.md`, plus a bounded position-aligned residual export script for a GPU-agent only if a candidate remains promising.
