# Agent 3 GPU experiment specification

## Выбранный кандидат

**Activation-aware shared input projection plus quantized coefficients (ASIP-Q).**

Это единственный кандидат, который не закрыт текущими CPU measurements. Weight-space dictionary/delta/shared-SVD уже показывают отсутствие общей структуры, но функция expert может всё же быть compressible потому, что входные activations занимают общее низкоразмерное подпространство.

Гипотеза не утверждает, что сами веса redundant. Она утверждает, что для фактического routing/input distribution значимая часть весовых направлений почти не используется.

## Строгие ограничения

1. Не скачивать полный BF16 checkpoint.
2. Не запускать обучение/дообучение большой модели.
3. Использовать существующие GGUF artifacts и/или HTTP range reads отдельных tensor slices.
4. Если для final answer потребуется полный BF16 reference — остановиться и явно запросить решение пользователя; не считать IQ3_XXS reference оригинальной BF16 моделью.
5. Не делать вывод по WikiText-only. Обязательны domain probes.
6. Не называть tensor Frobenius improvement доказательством качества.

## Математическое представление

Для каждого MoE layer и каждого routed expert \(i\):

\[
G_i\approx A^g_iB_g,\qquad
U_i\approx A^u_iB_g,\qquad
D_i\approx A^d_iB_d.
\]

Здесь:

- \(G_i,U_i\in\mathbb{R}^{512\times2048}\) — logical gate/up matrices;
- \(D_i\in\mathbb{R}^{2048\times512}\) — logical down matrix;
- \(B_g\in\mathbb{R}^{r_g\times2048}\) — shared input basis для gate/up;
- \(B_d\in\mathbb{R}^{r_d\times512}\) — shared input basis для down;
- \(A^g_i,A^u_i\in\mathbb{R}^{512\times r_g}\);
- \(A^d_i\in\mathbb{R}^{2048\times r_d}\).

HF tensor `gate_up_proj` имеет logical per-expert shape `[1024,2048]` и объединяет gate/up rows. Перед patching обязательно verify row order по official Qwen implementation. В GGUF gate/up уже раздельны (`ffn_gate_exps`, `ffn_up_exps`), что безопаснее для experiment.

Decode для gate/up:

\[
z=xB_g^T,\qquad g_i=z(A^g_i)^T,\qquad u_i=z(A^u_i)^T.
\]

Для down:

\[
v=h_iB_d^T,\qquad y_i=v(A^d_i)^T.
\]

При BF16 coefficients combined structural ratio без metadata:

\[
\eta=\frac{1024r_g+2048r_d}{1024\cdot2048+2048\cdot512}.
\]

Required configurations:

| config | \(r_g\) | \(r_d\) | BF16 factor ratio | structural compression |
|---|---:|---:|---:|---:|
| P2 | 1016 | 255 | 0.499 | ~2.0× |
| P3 | 677 | 170 | 0.331 | ~3.0× |
| P4 | 384 | 192 | 0.250 | 4.0× |
| P6 | 256 | 128 | 0.167 | 6.0× |

Если coefficients потом хранятся 4-bit вместо BF16, nominal total factor умножается ещё примерно на 4. Для P3/P4 это 13.2–16× относительно BF16 experts, то есть target-scale storage. Это только size arithmetic, не quality expectation.

## Tensors and layers

Первый screen:

- layers: 0, 10, 39;
- logical tensors: routed expert gate, up, down;
- exclude shared expert из compression, но include его корректно в end-to-end/reference output;
- MTP experts excluded from first screen.

Expansion после прохождения gate:

- все 40 main LM MoE layers;
- отдельно решить, включать ли MTP expert tensor; не смешивать MTP результат с main-LM screen.

## Calibration и validation samples

### Stage 1 screen

Для каждого layer 0/10/39 собрать disjoint teacher-forced samples:

- WikiText calibration: 2048 tokens;
- WikiText validation: 2048 tokens;
- domain calibration: 512 tokens на каждый из 6 existing domains (`russian`, `polish`, `python`, `javascript`, `math`, `json_tool`);
- domain validation: 512 tokens на каждый domain, disjoint от calibration.

### Stage 2 expansion, только после pass

- WikiText calibration: 8192 tokens;
- WikiText validation: 4096 tokens;
- domain validation: 1024 tokens/domain;
- heldout никогда не использовать для basis/codebook/scale fitting.

### Activation captures

Для каждого token/position сохранить:

1. pre-MoE input \(x\) dimension2048;
2. router top-8 expert ids;
3. normalized router probabilities exactly as runtime (`norm_w=true` behavior);
4. per-active-expert intermediate input \(h_i\) dimension512;
5. reference expert output \(y_i\);
6. routed output \(\sum\rho_i y_i\);
7. token/domain/layer metadata.

Минимальное качество capture: router ids должны совпадать с runtime top-8; проверить на первых 100 positions. Записать SHA256 captures и exact runtime artifact names.

## Basis fitting

### Gate/up input basis \(B_g\)

Fit weighted covariance по calibration active slots:

\[
C_g=\sum_t\sum_{i\in top8(t)}w_i(t)x_tx_t^T,
\]

где \(w_i(t)\) — normalized router probability. Взять top eigenvectors.

Также построить два control variants:

- unweighted по slots;
- frequency-weighted counts без probabilities.

### Down input basis \(B_d\)

Для active expert slot \((t,i)\):

\[
C_d=\sum_{t,i}w_i(t)h_i(t)h_i(t)^T.
\]

Это aggregate shared covariance across experts. Дополнительно вычислить expert-specific covariance spectra как diagnostic; если они несовместимы, shared \(B_d\) должен fail.

### Coefficients

Первый projection-only experiment:

\[
A^g_i=G_iB_g^T,\quad A^u_i=U_iB_g^T,\quad A^d_i=D_iB_d^T.
\]

Не выполнять joint refit и не выполнять training на первом stage. Это изолирует representation error.

Опционально после первого pass разрешен один small least-squares correction coefficients на calibration activations. Это calibration, не full fine-tuning; явно маркировать результаты отдельно.

## Required baselines at equal physical bytes

1. **Original runtime reference**: dequantized IQ3_XXS core, если BF16 unavailable; явно маркировать reference.
2. **Independent input projection**: отдельный \(B_i\) для каждого expert, same rank/bytes comparison.
3. **Independent SVD low-rank**: per-expert \(U_iS_iV_i^T\), equal bytes.
4. **Direct scalar row quantization**: same average bits/weight.
5. **Shared random basis negative control**: random orthonormal \(B\), показывает random-subspace floor.
6. **Existing IQ3_XXS quantization** как practical quality baseline, даже если exact byte match невозможен.

Обязательно считать total bytes включая bases, scales, indices, alignment, per-expert metadata. Нельзя сравнивать только payload coefficients.

## Stage A: projection-only BF16 factors

Цель: отделить activation-subspace approximation от quantization error.

Для P2/P3/P4/P6 измерить на validation:

1. input captured variance ratio;
2. pre-nonlinearity gate/up relative error;
3. nonlinear hidden \(h_i\) relative error;
4. per-expert output \(f_i(x)\) relative error;
5. routed output error per token:
   \[
   \epsilon(t)=\frac{\|\sum_i\rho_i(f_i-\tilde f_i)\|}{\|\sum_i\rho_i f_i\|+10^{-20}};
   \]
6. mean, p50, p95, p99, max;
7. отдельно по domains и layers;
8. worst active expert contribution.

### Stage A stop criteria

- **NO-GO / stop**, если для P2 mean routed error >5% в любом из layers 0/10/39 или p99 >10%.
- **NO-GO as cross-expert advantage**, если shared \(B\) не даёт минимум 20% lower routed error, чем independent equal-byte baseline.
- **GO to Stage B**, если P3 или P4 имеет mean routed error <=1% и p99 <=3% на WikiText validation и каждом domain validation.
- Если error 1–5%, результат **INCONCLUSIVE**: разрешён один small calibration refit, но без claims о конечном качестве.

## Stage B: coefficient quantization

Только если Stage A не остановлен.

Candidates:

1. 8-bit row-wise symmetric control;
2. 4-bit row-wise Lloyd/imatrix-calibrated quantization;
3. optional 3-bit only если 4-bit проходит;
4. mixed precision: top sensitive rows/experts 8-bit, остальное 4-bit, только если total bytes явно посчитаны.

Physical storage:

\[
S=\sum_i\left\lceil\frac{N_i b_i}{8}\right\rceil+S_{\rm scales}+S_{\rm bases}+S_{\rm indices}+S_{\rm metadata}.
\]

Для 4-bit packing два values/byte. Никакого credit за entropy без implemented entropy coder.

### Stage B stop criteria

- stop, если quantization увеличивает routed validation error более чем в 2× от projection-only при том же rank;
- stop, если 4-bit compound candidate не укладывается в extrapolated full-model expert budget <=4.48 decimal GB including metadata;
- stop, если random-access layout требует распаковки всего tensor или dense materialization.

## Stage C: downstream quality

Только для лучшего кандидата, прошедшего A/B.

Metrics:

1. token-level KL mean/p95/p99 против reference;
2. ΔNLL и PPL на WikiText validation/heldout;
3. domain PPL/degradation для russian, polish, python, javascript, math, json_tool;
4. math answer-selection margin из Phase 2C protocol;
5. free-form short math/code execution probes, если budget позволяет;
6. regression: aggregate WikiText не может скрывать catastrophic domain degradation — сообщать worst domain отдельно.

Acceptance для продолжения research:

- broad heldout degradation <=1% или explicit user-approved threshold;
- no domain catastrophic failure;
- correct-answer margin shift statistically non-inferior или explained;
- total serialized size <=10 decimal GB для complete model plan, не только experts;
- memory traffic model показывает <1 MB/accepted token либо отдельно доказанный механизм достижения этого.

## Memory traffic and decode accounting

Для каждого candidate записать:

1. coefficient bytes read per active expert;
2. shared basis bytes per layer and whether resident;
3. scales/codebook bytes;
4. expected cold-miss bytes/token under exact top-8 trace;
5. FLOPs direct/factored;
6. additional quantization decode instructions;
7. RAM/VRAM high-water mark.

Factored decode benefit исчезает, если implementation materializes dense \(G_i,U_i,D_i\). Такой implementation считать failed for bandwidth regardless of quality.

## Random access layout requirements

Минимально допустимый layout:

- per-expert coefficient slabs contiguous;
- fixed stride or offset table `uint32/uint64`;
- shared basis one object per layer;
- quantized rows packed fixed-rate;
- optional exception list for high-precision rows/experts;
- no whole-model entropy stream before block access.

Нужно показать byte offsets для example `(layer=0, expert=17, projection=gate)` и `(layer=10, expert=203, projection=down)`.

## Failure reporting requirements

Если experiment fails, отчёт обязан разделять:

1. activation covariance действительно не low-rank;
2. covariance low-rank, но nonlinear output sensitive;
3. gate/up projection passed, но down shared basis failed;
4. projection passed, но coefficient quantization failed;
5. layer-level passed, но downstream KL/domain failed;
6. quality passed, но memory traffic/layout failed.

Это необходимо, чтобы не повторять неправильную гипотезу.

## Exact GPU-agent deliverables

1. `asip_capture_manifest.json` — samples, hashes, runtime artifact, token/domain splits.
2. `asip_stageA_projection.json` — per-layer/per-domain projection errors.
3. `asip_stageB_quantization.json` — exact bytes, quantization errors, baselines.
4. `asip_downstream.json` — KL/NLL/PPL/domain metrics, если reached.
5. `ASIP_REPORT.md` — measured vs publication vs hypothesis, explicit GO/NO-GO/INCONCLUSIVE/BLOCKED.
6. Reproducible scripts с seed `20261208` и exact git commit.

## Expected decision rule

- **GO** только если качество, размер и layout проходят все acceptance criteria.
- **NO-GO**, если shared projection не лучше independent equal-byte baseline минимум на 20% или routed error catastrophic.
- **INCONCLUSIVE**, если projection работает, но quantization/downstream evidence недостаточно.
- **BLOCKED**, если нельзя получить faithful activation capture или reference model output.
