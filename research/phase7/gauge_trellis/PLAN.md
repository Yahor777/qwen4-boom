# Phase 7 PLAN — SwiGLU gauge balancing and trellis rate-distortion

## Зафиксированные gates до измерений

GO для deployable кандидата: effective bpw не выше 0.960 (multimodal Scalar1+adapter) или 1.184 (text-only), validation mean active-slot relative L2 не выше 0.05 и p90 не выше 0.10, без признаков catastrophic domain degradation. Diagnostic controls около 1.5 и 2.0 bpw используются только для rate-distortion curve и не являются GO candidates.

STOP для gauge route: если каналы почти однородны и exact reparameterization не даёт measurable pre-quantization BF16 drift/benefit, gauge не масштабируется. STOP для trellis route: если 1-bit trellis имеет catastrophic validation error даже на лучшем gauge variant, более широкий запуск не выполняется.

## Протокол

- CPU only, GPU не используется.
- Pinned BF16 checkpoint `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`; полный checkpoint не скачивается.
- Layers 0, 10, 20, 39; по каждому слою выбираются top-4 experts только по calibration routing frequency для scalar/QMoE controls.
- Splits deterministic by row/domain: первые 60% calibration, следующие 20% validation, последние 20% test внутри каждого exact domain label. Validation/test не используются для выбора экспертов, scale vectors, bit allocation, covariance, permutation или thresholds.
- Real routed activations из `data/phase5_activation_dump_test` и exact `.domains` sidecar.
- Functional reference — original BF16 expert weights. Это SURROGATE относительно полного BF16 teacher, но MEASURED для bounded expert-subset experiment.

## Variants

Diagonal scales применяются к intermediate channels exactly as specified: `U'=S U`, `D'=D S^-1`, `G'=G`. SiLU branch не масштабируется; в точной арифметике функция invariant. Permutation, в отличие от scaling, применяется одинаково к gate/up rows и down columns.

Fixed variants, no validation tuning:
A identity; B down-column RMS equalization; C joint up/down RMS balancing `s=sqrt(Dcol/UpRow)` normalized to geometric mean 1; D calibration-only sensitivity-aware heuristic `C * sens^0.25` normalized and clamped. Permutation sorts intermediate channels by descending calibration sensitivity and is applied identically to gate/up rows and down columns.

## Trellis reproduction

Используется upstream LookAtMyQuant `opgraph.codes.RowTrellisCode` with included EMA table `trellis_L12_k1_T256_s0_ema.pt`, LDLQ and incoherence transforms, CPU via `OPGRAPH_DEVICE=cpu`. Это existing implementation, не homemade QTIP approximation. Bounded subset: top-1 calibration-frequency expert per layer, unbalanced identity and joint-balanced variants; более широкий запуск не выполнялся из-за CPU cost и STOP-quality result. Ограниченное покрытие не называется representative PASS.

Scalar controls: row-group affine q1/q2 and calibration-only mixed q1/q2 near 1.5/2.0 bpw, used only as same-byte controls at real bitpacked physical accounting. Это не повторение Phase 6 entropy sweep.
