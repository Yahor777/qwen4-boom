# Agent 3: новые математические представления весов MoE

## Область и доказательственный статус

Проверяется только вопрос о **общей структуре между routed experts**. Это не оценка полного качества Qwen4 и не production design.

Использован актуальный на момент запуска Hugging Face HEAD:

- репозиторий: `Qwen/Qwen4-35B-A3B`;
- SHA во время эксперимента: `c93e56b88723044caa5fb44d752795e41f7a0cc8`;
- `model.safetensors.index.json`: `total_size = 113,646,523,896` bytes;
- полный checkpoint не скачивался; использовались HTTP range reads отдельных first-dimension expert slices;
- sample: 16 frequency-stratified experts `[111,164,143,170,178,2,57,63,203,191,183,134,107,239,59,22]`;
- tensors: `down_proj` в layers 0/10/39 и `gate_up_proj` в layer 0;
- raw artifact: `research/parallel/agent3/agent3_measurements.json`;
- воспроизводимый скрипт: `research/parallel/agent3/run_agent3_experiments.py`; точный replay зафиксированного checkpoint: `python3 research/parallel/agent3/run_agent3_experiments.py --revision c93e56b88723044caa5fb44d752795e41f7a0cc8`.

Точные формы routed expert tensors:

| tensor | полная форма | форма одного expert | BF16 bytes одного expert | BF16 bytes одного layer |
|---|---:|---:|---:|---:|
| `layers.N.mlp.experts.gate_up_proj` | `[256,1024,2048]` | `[1024,2048]` | 4 MiB | 1 GiB |
| `layers.N.mlp.experts.down_proj` | `[256,2048,512]` | `[2048,512]` | 2 MiB | 0.5 GiB |

На 40 layers routed experts занимают 60 GiB = 64.425 decimal GB. Поэтому:

| сокращение только expert weights | размер routed experts |
|---:|---:|
| 2× | 32.212 GB |
| 3× | 21.475 GB |
| 5× | 12.885 GB |
| 14.38× | 4.48 GB |
| 15.49× | 4.16 GB |

Даже идеальное 5× сжатие experts само по себе не решает цель 10 GB. В бюджете Phase 2C после dense/non-expert tensors и PLE остаётся примерно 4.16–4.48 GB на все routed experts, то есть нужно около **14.4–15.5×** относительно BF16 experts, около **1.03–1.11 effective bits/parameter**.

## Краткий сравнительный вывод

| кандидат | локальный численный verdict | главная причина |
|---|---|---|
| A. shared input/output basis по весам | **NO-GO для weight-space** | на heldout experts captured energy почти равна random-subspace level `r/n`; ошибки при 2×/3×/5× огромны |
| B. shared matrix dictionary + sparse residual | **NO-GO** | dictionary atoms не generalize на heldout experts; sparse COO имеет высокий index overhead |
| C. shared product/residual quantization | **INCONCLUSIVE как quality candidate; NO-GO как cross-expert storage advantage** | shared/per-expert codebooks почти одинаковы, но sharing почти не уменьшает физические bytes: доминируют fixed-size indices |
| D. expert delta clustering | **NO-GO для cheap clustering** | residual после centering сохраняет 0.85–0.97 исходной нормы; centroid-only error имеет тот же масштаб |
| E. function-space activation-aware shared projection | **INCONCLUSIVE/BLOCKED локально; единственный разумный GPU-кандидат** | веса выглядят почти независимыми, но входные activations могут занимать общее низкоразмерное подпространство; raw activation samples в этой VM отсутствуют |

---

## Гипотеза A — shared cross-expert basis

### Формулировка

Для одного tensor в одном MoE layer:

\[
W_i \approx A_i B,\qquad W_i\in\mathbb{R}^{m\times n},\quad B\in\mathbb{R}^{r\times n},\quad A_i\in\mathbb{R}^{m\times r}.
\]

Routing/activation-aware objective в общем виде:

\[
\min_{B,A_i}\sum_i \rho_i\left\|(W_i-A_iB)C_x^{1/2}\right\|_F^2,
\qquad B^TB=I,
\]

где \(C_x\) — covariance входных activations. В проведённом weight-space screen \(C_x=I\); это не функциональная проверка.

Для orthonormal \(B\) оптимальные coefficients:

\[
A_i=W_iB^T.
\]

Оптимальный \(B\) — top-\(r\) eigenspace матрицы \(\sum_i\rho_iW_i^TW_i\).

### Storage и break-even

BF16 factors без quantization:

\[
S_{\text{shared}}=2(rn+Emr)+S_{\text{meta}},
\qquad
S_{\text{orig}}=2Emn.
\]

Без metadata:

\[
\frac{S_{\text{shared}}}{S_{\text{orig}}}
=\frac{r}{n}+\frac{r}{Em}.
\]

Break-even:

\[
r<\frac{Emn}{n+Em}.
\]

Для `E=256`:

| tensor | 2× rank ceiling | 3× rank ceiling | 5× rank ceiling |
|---|---:|---:|---:|
| down `[2048,512]` | 255 | 170 | 102 |
| gate_up `[1024,2048]` | 1016 | 677 | 406 |

Independent rank-\(r\) factorization хранит отдельные input/output factors:

\[
S_{\text{ind}}=2Er(m+n).
\]

Её rank ceilings ниже: down — 204/136/81 для 2×/3×/5×; gate_up — 341/227/136. Поэтому naive rank-to-rank comparison невалиден; нужен equal-byte comparison.

### Измеренное на реальных весах

Train-on-all-sample exact curves иногда показывают преимущество shared basis для `gate_up`, но это методологически недостаточно: basis fitting на тех же experts, для которых потом стоимость basis amortized на 256 experts. Поэтому основной screen — **train half / heldout half** внутри sample.

Heldout captured energy:

| tensor/layer | rank | size ratio если generalize на 256 | heldout captured energy | heldout relative Frobenius error |
|---|---:|---:|---:|---:|
| down L0 | 102 | 0.199 | 0.199 | 0.895 |
| down L0 | 170 | 0.332 | 0.332 | 0.817 |
| down L0 | 256 | 0.500 | 0.500 | 0.707 |
| down L10 | 256 | 0.500 | 0.501 | 0.707 |
| down L39 | 256 | 0.500 | 0.500 | 0.707 |
| gate_up L0 | 406 | 0.200 | 0.260 | 0.860 |
| gate_up L0 | 677 | 0.333 | 0.401 | 0.774 |
| gate_up L0 | 1016 | 0.500 | 0.564 | 0.660 |

Для `down_proj` captured energy почти точно совпадает с random-subspace expectation \(r/n\). Для `gate_up` есть небольшое превышение random level, но ошибка остаётся 0.66–0.86 уже на tensor level. Routing-weighted fitting изменяет эти числа меньше чем на ~0.01 в большинстве точек и не создаёт новой общей структуры.

Equal-byte independent comparison на train sample показывает аналогичный масштаб ошибок. Например, down layer 0:

| целевое сокращение | shared heldout error | independent error | вывод |
|---:|---:|---:|---|
| 2× | 0.707 при r256/size0.500 | 0.603 при r204/size0.498 | shared не лучше |
| 3× | 0.817 при r170/size0.332 | 0.721 при r136/size0.332 | shared хуже |
| 5× | 0.895 при r102/size0.199 | 0.823 при r81/size0.198 | shared хуже |

Для `gate_up` shared иногда немного лучше independent на train-sample exact curve, но после heldout correction ошибка всё равно недопустимо велика. Нет доказательства usable cross-expert advantage.

### Complexity, memory traffic и random access

- Fit covariance: примерно \(O(Emn^2+n^3)\) worst case; randomized SVD дешевле, но всё равно дорого для полного layer.
- Inference direct: \(O(mn)\) multiply-add на expert.
- Factored decode: \(xB^T\) стоит \(O(rn)\) один раз на tensor/token и \(O(mr)\) на active expert.
- При cold random access читаются \(2mr\) BF16 coefficient bytes на expert вместо \(2mn\) matrix bytes; shared basis читается/кэшируется отдельно.
- Random access возможен: coefficient slabs делаются contiguous per expert. Но если factors материализуются обратно в dense \(W_i\), traffic advantage исчезает.
- Если coefficients дополнительно quantize, нужно отдельно учитывать index/scales/decode cost.

### Требуется ли optimization/calibration/fine-tuning

- Для closed-form weight-space PCA fine-tuning не нужен.
- Для activation-weighted objective достаточно covariance/eigen decomposition в линейном приближении.
- Для nonlinear SwiGLU routed-output objective closed-form решения нет; нужен calibration optimization по activation samples.
- Если требуется исправлять downstream degradation после агрессивной projection/quantization, это уже distillation/fine-tuning, а не cheap post-hoc compression.

### Failure modes

1. Expert row spaces почти независимы; общий \(B\) не generalize.
2. Weight-energy top subspace не совпадает с functionally important activation directions.
3. Rare experts/super experts разрушаются frequency-weighted calibration.
4. Small-sample PCA overfits train experts.
5. Residual остаётся dense и отменяет storage/compute win.
6. Nonlinear SwiGLU amplification делает Frobenius error недостаточной quality metric.
7. Basis streaming/decode добавляет memory traffic и synchronization.

---

## Гипотеза B — shared dictionary + sparse residual

### Формулировка

\[
W_i=M+\sum_{k=1}^{q}c_{ik}D_k+R_i,
\]

где \(M\) — mean/centroid, \(D_k\in\mathbb{R}^{m\times n}\) — shared atoms, \(c_{ik}\) — coefficients, \(R_i\) — residual.

### Полный storage

Для dense BF16 atoms/coefficients:

\[
S_{\text{dict}}=2(q+1)mn+2Eq+S_{\text{meta}}.
\]

Если coefficients sparse, нужно добавить indices. Для residual при COO-like encoding:

\[
S_R=N_{\rm nnz}(2+4)+S_{\rm pointers}+S_{\rm scales}+S_{\rm meta},
\]

где 2 bytes — BF16 value, 4 bytes — uint32 index. До pointers/scales sparse COO выигрывает у dense BF16 residual только при density заметно ниже \(1/3\). Bitmap index стоит 1 bit/element, но требует отдельного decode/scan design.

При full-matrix atoms и negligible residual:

\[
\frac{S_{\text{dict}}}{S_{\text{orig}}}\approx\frac{q+1}{E}.
\]

Для `E=256` formal atom-count ceilings: 2× — `q<=127`, 3× — `q<=84`, 5× — `q<=50`. Это только storage ceilings, не quality evidence.

### Измеренное

Matrix-space PCA/dictionary на train experts выглядел бы обманчиво оптимистично: например, q4 in-sample error около 0.81–0.90 в новой 16-expert sample. Но heldout experiment критичен.

На disjoint heldout experts:

| tensor/layer | q=0 mean-only error | q=1 | q=2 | q=3 |
|---|---:|---:|---:|---:|
| down L0 | 1.061 | 1.061 | 1.061 | 1.061 |
| down L10 | 1.062 | 1.062 | 1.062 | 1.062 |
| down L39 | 1.062 | 1.062 | 1.062 | 1.062 |
| gate_up L0 | 1.062 | 1.062 | 1.062 | 1.062 |

То есть найденные на train half atoms фактически **не переносятся** на heldout experts. Mean trained on other experts даже немного хуже zero baseline в normalized Frobenius error. Routing-weighted version не меняет вывод; в layer10 weighted mean error доходит до ~1.37 из-за distribution weighting.

### Random access и decode

- Dense dictionary random access возможен: для блока можно читать только соответствующие slices \(D_k\) и coefficients.
- Но если coefficients dense, decode каждого блока требует до \(q\) multiply-add contributions; traffic может быть хуже, если shared atoms не удерживаются в cache.
- Sparse residual требует CSR/block-index или bitmap. Naive COO scan неприемлем для random expert access.
- Для low-bit residual indices/fixed-width blocks random access проще; для entropy-coded sparse streams — сложнее и дороже.

### Failure modes

1. Atoms overfit train experts.
2. Flat expert-space spectrum: нужно \(q\) порядка \(E\), что убивает compression.
3. Sparse residual index overhead превышает экономию values.
4. Residual quantization ошибки складываются с approximation error.
5. Dense atom decode создаёт compute/memory traffic amplification.
6. Calibration по частоте может удалить rare-but-critical experts.

---

## Гипотеза C — cross-expert product/residual quantization

### Формулировка

Разобьём каждый matrix на blocks length \(d\). Число blocks:

\[
P=\frac{Emn}{d}.
\]

Codebook \(C\in\mathbb{R}^{K\times d}\), index bits \(b=\lceil\log_2K\rceil\):

\[
S_{\text{idx}}=\left\lceil\frac{Pb}{8}\right\rceil,
\qquad
S_{\text{cb}}=2KdN_{\text{codebooks}}.
\]

Rate в bits/weight без overhead:

\[
\text{bits/weight}=\frac{b}{d}.
\]

Для residual quantization с \(R\) stages:

\[
\text{bits/weight}=\frac{Rb}{d}.
\]

Physical bytes indices не зависят от empirical entropy. Снижение entropy само по себе не уменьшает storage, если не реализован entropy coder; entropy coding ухудшает random access и требует дополнительных block offsets.

### Измеренный CPU screen

`down_proj`, layer 0, block dim 4, K=64, small-subsample MiniBatchKMeans. Во всех трёх строках one-stage сравнения ошибка посчитана на одной и той же четвёрке sampled experts, чтобы не смешивать качество codebook с различиями экспертов:

| codebook | bits/weight | mean tensor relative error | size ratio incl. codebooks |
|---|---:|---:|---:|
| shared cross-expert same layer | 1.5 | 0.454 | 0.0938 |
| shared cross-layer | 1.5 | 0.454 | 0.0938 |
| per-expert | 1.5 | 0.454 | 0.0940 |
| two-stage shared residual quantization | 3.0 | 0.218 | 0.1876 |

Интерпретация тонкая:

- shared codebook почти не хуже per-expert, потому что weight distributions похожи;
- но sharing codebook почти не уменьшает storage: codebook ~512 bytes против megabytes indices;
- основная экономия уже определяется fixed-rate indices и не является cross-expert advantage;
- tensor error 0.22 при 3 bits/weight всё ещё очень велик и не проверен функционально.

Simple row-wise scalar control на тех же real slices:

| tensor | 8 bits error / ratio | 4 bits error / ratio | 2 bits error / ratio |
|---|---:|---:|---:|
| down L0 | 0.008 / 0.504 | 0.151 / 0.254 | 0.857 / 0.129 |
| gate_up L0 | 0.011 / 0.501 | 0.201 / 0.251 | 0.926 / 0.126 |
| down L10 | 0.008 / 0.504 | 0.141 / 0.254 | 0.847 / 0.129 |
| down L39 | 0.009 / 0.504 | 0.154 / 0.254 | 0.859 / 0.129 |

Это не optimized Lloyd/GPTQ baseline, но показывает масштаб: cross-expert PQ не даёт бесплатного качества.

### Complexity и random access

- Fixed-size blocks дают constant-stride random access.
- Decode — table lookup per block; vectorized GPU implementation возможен.
- RQ увеличивает lookups и index traffic.
- Sparse correction требует CSR/bitmap и дополнительный random-access index.
- Training codebook — \(O(N_{\rm train}Kdi)\); для полных experts нужен GPU/optimized subsampling.

### Failure modes

1. Low-bit indices дают большой tensor error.
2. KMeans по weights не оптимизирует routed nonlinear output.
3. Outliers и rare experts требуют mixed precision.
4. Shared codebooks не уменьшают physical index bytes.
5. Entropy coding конфликтует с random access.
6. Residual quantization увеличивает decode work и memory traffic.

---

## Гипотеза D — expert delta clustering

### Формулировка

\[
W_i=C_{z_i}+\Delta_i,
\]

где \(C_c\) — centroid cluster \(c\), \(z_i\) — assignment, \(\Delta_i\) — compact residual.

Storage:

\[
S=2Cmn+E\left\lceil\frac{\log_2C}{8}\right\rceil+S(\Delta_i)+S_{\rm scales}+S_{\rm meta}.
\]

Если \(\Delta_i\) хранить dense BF16, compression нет. Выигрыш возможен только если residual допускает более агрессивное quantization/sparsification при той же output error.

### Измеренное

Ниже — \(\|\Delta_i\|/\|W_i\|\) после centering. Это одновременно доля энергии/нормы, которую нужно закодировать, и error centroid-only approximation, если residual просто отбросить. При идеально точном кодировании residual reconstruction был бы exact, но тогда не было бы compression.

| tensor/layer | C=1 | C=2 | C=4 |
|---|---:|---:|---:|
| down L0 | 0.968 | 0.935 | 0.863 |
| gate_up L0 | 0.968 | 0.931 | 0.859 |
| down L10 | 0.968 | 0.934 | 0.862 |
| down L39 | 0.968 | 0.928 | 0.850 |

Residual сохраняет почти всю исходную норму, поэтому centroid не является хорошим предиктором expert. Причина видна и из pairwise cosine: mean absolute off-diagonal cosine только ~0.00065–0.00088; experts почти orthogonal в weight space.

Mean-delta scalar quantization иногда немного снижает error относительно direct row-wise control, но не на порядок и не компенсирует centroid/residual overhead. Например 4-bit down L0: direct 0.151 против mean-delta 0.138; это small effect, не путь к 2×/3×/5× с лучшей ошибкой.

### Complexity и memory traffic

- KMeans в flattened dimension \(mn\) дорог и statistically unstable.
- Decode может быть \(W_ix=C_zx+\Delta_ix\). Если несколько active experts попадают в один cluster, centroid output можно reuse, но при top-8 routing и малом \(C\) такое совпадение не гарантировано.
- Если centroid и residual читаются раздельно, memory traffic может вырасти.

### Failure modes

1. Нет weight-space clusters.
2. Residual остаётся почти full-size и full-energy.
3. Cluster assignments не совпадают с routing co-activation.
4. Rare experts требуют отдельных centers.
5. Sparse/quantized residual добавляет собственную ошибку и index overhead при почти full-energy residual.

---

## Гипотеза E — function-space compression

### Формулировка

Нужно сравнивать не \(W_i\), а функцию expert:

\[
f_i(x)=D_i\left(\operatorname{silu}(G_ix)\odot U_ix\right),
\]

и routed output:

\[
y(x)=\sum_i\rho_i(x)f_i(x)+\text{shared expert}.
\]

Весовая cosine similarity не является допустимым доказательством interchangeability. Synthetic control показывает пару весов с cosine 0.331, но relative output difference \(5.5\times10^{-7}\) на low-dimensional input subspace.

### Локальный blocker

В этой VM **raw activation samples отсутствуют**. Поэтому новая функциональная проверка произвольных representations заблокирована. Нельзя заявлять качество Qwen4 по weight-space Frobenius error.

При этом в репозитории есть ранее измеренные covariance summaries из Phase 2, полученные на IQ3_XXS core + BF16 PLE runtime, не на BF16 reference:

| layer | tensor input | rank 90% covariance energy | rank 95% covariance energy |
|---:|---|---:|---:|
| 0 | gate/up input dim2048 | 223 | 286 |
| 10 | gate/up input dim2048 | 266 | 345 |
| 39 | gate/up input dim2048 | 233 | 313 |
| 0 | down input dim512 | 152 | 201 |
| 10 | down input dim512 | 196 | 254 |
| 39 | down input dim512 | 187 | 242 |

Caveat: не более 512 samples, поэтому sample covariance spectrum upper-bounded by sample count и может underestimate true rank. Это не доказательство compressibility, но это единственный сигнал, который может объяснить функциональное сжатие даже при независимых весах.

### Наиболее перспективный кандидат: activation-aware shared input projection

Общий basis \(B_g\in\mathbb{R}^{r_g\times2048}\) для gate/up input и \(B_d\in\mathbb{R}^{r_d\times512}\) для down input:

\[
G_i\approx A^g_iB_g,\quad U_i\approx A^u_iB_g,\quad D_i\approx A^d_iB_d.
\]

Для gate/up input все experts видят один и тот же pre-MoE \(x\), поэтому shared input projection особенно естественна. Для down input \(h_i\) различается по experts, и общность subspace должна быть доказана.

Если \(x\) лежит в span \(B_g\), то

\[
xB_g^T(A_i^g)^T=xB_g^TB_gG_i^T\approx xG_i^T.
\]

Ошибка возникает только через компоненту входа вне общего subspace и через несовпадение весовой проекции. Поэтому высокая Frobenius error весов не исключает малую функциональную ошибку — и обратное тоже невозможно утверждать без measurements.

При BF16 coefficients combined expert storage ratio примерно:

\[
\eta=\frac{1024r_g+2048r_d}{1024\cdot2048+2048\cdot512}.
\]

Примеры:

| \(r_g\) | \(r_d\) | combined BF16 factor ratio | structural compression |
|---:|---:|---:|---:|
| 512 | 256 | 0.333 | 3.0× |
| 384 | 192 | 0.250 | 4.0× |
| 256 | 128 | 0.167 | 6.0× |
| 345 | 254 | 0.278 | 3.6× |
| 223 | 152 | 0.172 | 5.8× |

Если structural compression 3.6–4.0× совместить с 4-bit coefficients вместо BF16, theoretical total factor около **14.4–16×** относительно BF16 experts — ровно диапазон, необходимый для target-scale expert budget. Но это пока только арифметика размера, не качество.

### Минимальный эксперимент

Нужен GPU/activation experiment, описанный в `GPU_EXPERIMENT_SPEC.md`: captured real inputs, router weights, per-expert validation, routed-output error, затем downstream KL/PPL/domain probes.

### Failure modes

1. Covariance rank underestimated из-за малого числа activation samples.
2. 5–10% input covariance energy может нести критические reasoning/math directions.
3. Down-input distributions разных experts не образуют общее subspace.
4. Nonlinear SwiGLU amplification делает small input projection error большим output error.
5. Routing-weighted calibration ломает rare experts.
6. Coefficient quantization добавляет вторую ошибку.
7. Functional gain не является доказательством cross-expert redundancy в весах; это compression через input distribution.

---

## Измеренные результаты, публикации и гипотезы — раздельно

### Измерено в этом Agent 3 experiment

1. Pairwise expert weight cosine близок к нулю: mean absolute off-diagonal 0.00065–0.00088 на sampled real weights.
2. Shared weight-space basis не generalize: down heldout captured energy почти равен \(r/n\); gate_up немного выше random level, но errors 0.66–0.94.
3. Matrix dictionary atoms не generalize на heldout experts; errors около 1.06.
4. Delta clustering оставляет residual norm/centroid-only error 0.85–0.97.
5. Shared/per-expert PQ codebooks почти одинаковы по error, но sharing не снижает physical index bytes.
6. Routing-weighted calibration не создаёт существенного heldout улучшения.

### Измерено ранее в этом репозитории и использовано только как context

1. Activation covariance summaries Phase 2: ranks, приведённые выше.
2. Cheap structured neuron pruning Phase 2B: 2× width reduction даёт routed-output error около 0.39–0.57 в layers 0/10/39.
3. Phase 2C: текущий compressed core уже требует ~12.562 GB routed expert tensor bytes; target-scale требует ~1.03–1.11 effective bits/parameter.

### Результаты публикаций, не воспроизведённые здесь

1. AGC/TENP/Fisher-MoE поддерживают neuron/channel-level structured compression, но не доказывают результат для Qwen4-35B-A3B.
2. RAZOR/HOPE/REAP используют functional replaceability/cooperative criteria; это релевантные baselines, не local evidence.
3. Low-bit quantization literature и ISTA GSQ/RCO artifacts показывают value of strong quantization, но не доказывают cross-expert shared structure.
4. BitNet/BitDistill требуют training-aware adaptation и не являются cheap post-hoc evidence.

### Остающиеся гипотезы

1. Activation-aware shared input projection может уменьшать функциональную ошибку сильнее, чем weight-space Frobenius error.
2. Коэффициенты projection могут быть более quantization-friendly, чем исходные веса.
3. Rare/super experts могут потребовать mixed-rank или mixed-precision exceptions.
4. Cross-layer sharing codebooks возможен без large quality loss, но его storage benefit мал.

## Итоговый ответ на ключевой вопрос

**Weight-space cross-expert structure не даёт подтверждённого 2×/3×/5× сокращения с меньшей ошибкой, чем independent compression.** На реальных sampled experts shared basis, dictionary и clustering либо не generalize, либо оставляют tensor/centroid-only error 0.45–0.97. Product/residual quantization может достигать таких size ratios, но не за счёт cross-expert sharing и всё ещё без функционального quality evidence.

**Единственный незакрытый путь — function-space activation-aware shared projection плюс coefficient quantization.** Локально он BLOCKED из-за отсутствия raw activation samples; для него подготовлено GPU ТЗ.
