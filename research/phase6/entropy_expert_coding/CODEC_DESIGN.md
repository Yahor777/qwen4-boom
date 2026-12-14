# CODEC_DESIGN — Phase 6 sensitivity-aware entropy-constrained expert coding

## Scope и evidence labels

Исследован CPU-only subset layer 0/top32 calibration-frequency convenience experts из original BF16 checkpoint. Original expert identities и top-8 routing сохранены; pruning не использовался. Routed activations реальные из controlled llama.cpp capture, но input distribution — **SURROGATE** относительно full BF16 teacher. Все quality numbers являются isolated-layer functional measurements, не end-to-end validation.

Validation/test не использовались для sensitivity estimation, codebook training, bit allocation, residual selection или tuning. Exact row overlap: calibration/validation `0`, calibration/test `0`, validation/test `0`.

## Связь с предыдущими Phase/PR

- PR #13 (`devin/phase4-expert-qat`): QAT локально улучшал Q2/Q3 surrogate, но minimum implemented E256 nonuniform-Q2 storage был 8.307 GB только для experts; strict average precision около 1.12 bits/param осталась недостигнутой.
- PR #17 (`devin/phase5-gpu-functional-qat`): exact QMoE layer10 dictionary/QAT candidate достиг 0.907429 effective bpw, но full routed mixture mean error был 1.057283; endpoint QAT улучшил bounded subset error, но не приблизил quality gate.
- PR #18 (`devin/phase5-functional-expert-codes`): shared basis/functional residual factorization дал STOP/NO-GO уже при true-2x compression; 4x sub-bit variants были catastrophic.
- Ранние Phase 2–3 post-hoc quantization/permutation/shared-weight failures не повторяются напрямую. Здесь проверяется другой вопрос: может ли nonuniform sensitivity-aware representation с exact entropy accounting улучшить rate-distortion frontier.

## Изученные методы

Проверены оригинальные papers/implementations:

- **QuIP** ([arXiv:2307.13304](https://arxiv.org/abs/2307.13304)): incoherence processing через random orthogonal transforms и adaptive rounding под quadratic proxy.
- **QuIP#** ([arXiv:2402.04396](https://arxiv.org/abs/2402.04396), [implementation](https://github.com/Cornell-RelaxML/quip-sharp)): randomized Hadamard transform, vector quantization с E8 lattice codebooks и fine-tuning.
- **AQLM** ([arXiv:2401.06118](https://arxiv.org/abs/2401.06118), [implementation](https://github.com/vahe1994/AQLM)): additive multi-codebook quantization, input-adaptive codebook learning и joint optimization.
- **VPTQ** ([arXiv:2409.17066](https://arxiv.org/abs/2409.17066), [implementation](https://github.com/microsoft/VPTQ)): Hessian/second-order-guided vector post-training quantization и residual vector codebooks.
- Outlier-aware quantization и learned entropy-constrained VQ рассмотрены как motivation для selective residual и exact entropy accounting.

Эти методы **не объявляются совместимыми с Qwen4**. Здесь протестированы только bounded CPU reimplementations/inspired combinations, а не полные official pipelines.

## Реализованные physical formats

### 1. Scalar affine + exact entropy coding

- group size 256 weights;
- BF16 min/scale per group;
- uniform 1/2/3-bit или sensitivity-mixed widths;
- mixed widthmap: fixed 2 bits/group;
- quantized symbols remapped into disjoint width contexts before entropy coding;
- compact canonical Huffman over uint16 symbols;
- exact bit offsets per matrix block для random access;
- header/table/offsets/padding включены в bytes.

### 2. Shared sign-flipped Hadamard incoherence transform

Используется deterministic normalized Hadamard transform с random sign flips из fixed seed. Это bounded approximation QuIP/QuIP# incoherence processing, но без official LDLQ/E8 lattice pipeline. В storage transform не занимает dense matrix bytes. Fused inference алгебраически возможен через `xQ @ Z^T`; numerical check max abs error записан в `PHYSICAL_STORAGE.json`.

### 3. Sensitivity-scaled shared vector quantization

- shared codebook per projection family (`gate`, `up`, `down`), а не per-expert dense tables;
- vector dimensions 4/8;
- K=16/32/64/256;
- per-input-column joint-SwiGLU sensitivity scaling как bounded approximation Hessian-aware transform coding; scales clipped to [1e-2,1e2], хранятся BF16 и включены в bytes;
- BF16 scaled-space codebook entries; decode делит centroid на corresponding input-column scale;
- exact Huffman-coded vector indices;
- не реализованы official E8 lattice, additive multi-codebook beam search и inverse-Hessian VPTQ optimization.

### 4. Selective q8 residual correction

После compact base выбираются top groups по `sensitivity * residual^2` на calibration weights/activations. Для selected groups хранятся bitmap, BF16 min/scale и entropy-coded q8 residual. Это deployable-style sparse correction, а не oracle cheating: positions/scales/payload полностью включены в byte accounting.

## Rate-distortion curve

`mean/p90` — per-row relative L2 error. `partial` rows содержат только слоты, попавшие в выбранный expert subset, и являются diagnostic; `full-top8` rows содержат все 8 selected slots и являются exact joint routed mixture внутри этого layer. Absolute errors приведены в `RATE_DISTORTION.csv` как `*_abs_mean`/`*_abs_p90`; per-domain active/fullmixture metrics также включены в CSV.

| method | eff bits/param | validation partial mean | partial p90 | full-top8 mean | full rows | test partial mean |
|---|---:|---:|---:|---:|---:|---:|
| scalar_uniform1 | 1.125 | 17.293 | 25.202 | 14.979 | 12 | 16.843 |
| scalar_uniform2 | 1.718 | 0.807 | 1.151 | 0.667 | 12 | 0.800 |
| scalar_uniform3 | 2.573 | 0.304 | 0.413 | 0.254 | 12 | 0.298 |
| scalar_mixed112 | 1.884 | 8.424 | 13.965 | 5.838 | 12 | 8.590 |
| scalar_mixed118 | 2.010 | 7.012 | 12.912 | 4.906 | 12 | 7.119 |
| scalar_mixed150 | 2.430 | 3.437 | 8.590 | 1.681 | 12 | 3.024 |
| scalar_mixed200 | 2.860 | 3.076 | 8.502 | 1.416 | 12 | 2.617 |
| rht_scalar1 | 1.125 | 15.532 | 19.435 | 13.473 | 12 | 15.308 |
| rht_scalar2 | 1.734 | 0.710 | 1.004 | 0.552 | 12 | 0.674 |
| vq_d8_k16 | 0.491 | 0.955 | 0.975 | 0.942 | 12 | 0.954 |
| vq_d4_k16 | 0.952 | 0.827 | 0.878 | 0.817 | 12 | 0.828 |
| vq_d4_k32 | 1.194 | 0.730 | 0.789 | 0.708 | 12 | 0.736 |
| vq_d4_k64 | 1.439 | 0.627 | 0.718 | 0.593 | 12 | 0.631 |
| vq_d4_k256 | 1.950 | 0.460 | 0.549 | 0.425 | 12 | 0.461 |
| vq_d4_k16_noscale | 0.998 | 0.820 | 0.852 | 0.811 | 12 | 0.818 |
| scalar_uniform1_resid_joint5pct | 1.508 | 13.170 | 19.656 | 10.669 | 12 | 13.236 |
| scalar_uniform1_resid_diag5pct | 1.505 | 14.229 | 20.174 | 12.309 | 12 | 13.896 |
| scalar_uniform1_resid_fullcov5pct | 1.505 | 14.205 | 20.045 | 12.243 | 12 | 13.853 |
| scalar_uniform1_resid_random5pct | 1.513 | 16.073 | 23.378 | 13.838 | 12 | 15.622 |
| vq_d8_k16_resid_joint5pct | 0.881 | 0.860 | 0.948 | 0.826 | 12 | 0.876 |
| vq_d4_k16_resid_joint1pct | 1.034 | 0.782 | 0.862 | 0.770 | 12 | 0.789 |
| vq_d4_k16_resid_joint2pct | 1.111 | 0.762 | 0.848 | 0.743 | 12 | 0.770 |
| vq_d4_k16_resid_joint5pct | 1.341 | 0.719 | 0.831 | 0.681 | 12 | 0.732 |
| vq_d4_k16_resid_diag5pct | 1.342 | 0.763 | 0.835 | 0.741 | 12 | 0.760 |
| vq_d4_k16_resid_random5pct | 1.338 | 0.808 | 0.860 | 0.794 | 12 | 0.810 |

## Что показал sensitivity oracle

Joint nonlinear SwiGLU sensitivity сильно concentrated по individual weights: top 1% weights несут `0.509` доли sensitivity mass, top 5% — `0.723`, top 10% — `0.818`. Но group-level concentration слабее: top 5% groups — `0.455`, top 20% groups — `0.772`. Поэтому selective group residual не может использовать большую часть weight-level concentration без дорогого position overhead.

Input covariance directions concentrated: top 1% directions несут `0.587` covariance mass, top 5% — `0.780`. Log Pearson correlation joint-vs-diagonal sensitivity составляет `0.548`, то есть nonlinear SwiGLU ranking заметно отличается от diagonal Hessian ranking. Joint-vs-independent-full/local-covariance-proxy correlation составляет только `0.379`; top-5 weight mass для diagonal/fullcov/joint равен `0.539`/`0.486`/`0.723`. Следовательно, nonlinear down-projection gain — необходимая часть sensitivity model; input covariance сохраняет часть top-weight signal, но воспроизводит joint ranking только частично.

Empirical oracle perturbation diagnostic на validation slots использует одинаковый additive 1% global-RMS noise и меняет только выбранные positions. Active relative-L2: joint top5 `0.007`, diagonal top5 `0.007`, fullcov top5 `0.005`, random5 `0.003`, joint bottom5 `0.000`. Это direct functional-error evidence, что joint nonlinear ranking лучше identifies damaging weights, но не deployable codec.

Measured selective-residual comparison при одинаковом base и почти одинаковых bytes:

- joint selector: partial mean `0.719` при `1.341` bits;
- diagonal selector: `0.763` при `1.342` bits;
- random selector: `0.808` при `1.338` bits.

Joint sensitivity действительно лучше random/diagonal diagnostic, но improvement мал и не приближает candidate к quality gate.

## Fused decode feasibility

- **Scalar affine:** dequantization можно fuse в inner product как multiply-add в registers; dense BF16 reconstruction не требуется. Однако Huffman decode sequential и является unmeasured CPU overhead.
- **RHT:** inverse dense transform не нужен, если применить transform к input. Gate/up transform переиспользуется между experts; down transform выполняется per active expert. Дополнительные `O(n log n)` FLOPs малы относительно dense MACs, но не нулевые.
- **VQ:** centroid lookup можно fuse в matmul. Поскольку scaling диагонален по input columns, `W_hat[:,j]=C[:,r(j)]/s_j` эквивалентно умножению input vector on `1/s_j` один раз per token/expert перед lookup-matmul; per-weight inverse multiply и dense BF16 reconstruction не требуются. Codebook и column scales малы/shared. Sequential entropy index decode — главный runtime риск.
- **Residual:** bitmap/q8 correction можно fuse с base decode; extra memory traffic небольшой при 1–5% selected groups.

Ни один runtime kernel не реализован; это feasibility analysis, не throughput evidence.
