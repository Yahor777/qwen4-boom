# Phase 8 — Deployable Variable-Rate PLE Runtime Specification

Это specification для bounded GPU/CPU runtime evaluation mixed Scalar1/Scalar2 PLE. Это не end-to-end quality claim и не инструкция применять frozen rank16.

## 1. Compact artifacts

| artifact | bytes | SHA256 |
|---|---:|---|
| `FROZEN_SELECTOR_CONFIG.json` | 4574 | `870150eef592c3b6d41bc6e01c2f66975eb644e36e86f41e14da5b007f96f5dd` |
| `CALIBRATION_COUNTS.npz` | 84760 | `147efacb000848963fc98538cff7bf05fc6d6aca013021366bbbeb9133ef6b23` |
| `RUNTIME_GRAM_BLOCKS.npz` | 851155 | `079f81dad3d9886a9f5d8ff67a9c19fd7ba4c330e3abff0b1d82f34b74dffdb2` |
| `CALIBRATION_COUNTS.bin` | 180928 | `c0a2abb2525a9abe27463e575fdfdc48d84ea3ca9e2ab639b720c59c920904f2` |
| `RUNTIME_GRAM_BLOCKS.f32` | 1048576 | `108f94b7df8edcbe370bbe2d94b133e80af0582aaac56c7dd9451ca4568c414d` |
| `BOUNDARY_ROWS.npz` | 1084 | `fecac061d23b32a519996a197f0e9b4cb0844fd8227655d8e63a568b7458da9c` |
| `HANDOFF_SOURCE_ROWS.npz` | 99530 | `ce6befa5bb9a7e05961a4c0e8ab75a22c8a2c968d3dd542bd4dd8a9dc4f2bb01` |
| `MIXED_RATE_TEST_VECTORS.npz` | 325899 | `aa9e721e57a7a5bc0c227e007ff2affb9c5a6133a50a7e0ad085459e4bbb0b9d` |
| `PHYSICAL_LAYOUT.json` | 2873 | `87d0b6f9e60683e16f9c2a0123bf4bc14ecdcf4126156c145a3759718dbcef3f` |

Дополнительно используются committed CPU reference `experiments/phase8/ple_deployment/runtime_reference.py` и exact vector validator `validate_phase8_results.py`. `HANDOFF_SOURCE_ROWS.npz` — compact committed extraction (~100 KiB), поэтому regeneration runtime vectors не требует 393 MiB teacher cache. Полная materialization 160,003,584-row table не требуется: runtime вычисляет score только для rows, реально встреченных в evaluation batch.

## 2. PLE layout и row-id lookup

- physical rows: **160,003,584**, width **128 BF16 values**; concatenated token embedding = 16 heads × 128 = width2048.
- valid addressed head ranges end at row **160,003,086**; trailing **498** physical rows are unreachable padding under current GGUF head metadata and must remain Scalar1 in offline allocation.
- row order в `ple_inp->rows`: token-major, затем head `0..15`; heads 0..7 bigram, 8..15 trigram.
- hash semantics точно как `experiments/ngram_trace_analysis.py::ple_rows_for_tokens`: uint64 multiplication wrap, XOR mixing, EOS cut, `row = mixed % vocab[head] + offset[head]`.

| head | n-gram | offset | vocab size |
|---:|---|---:|---:|
| 0 | bigram | 0 | 10000019 |
| 1 | bigram | 10000019 | 10000079 |
| 2 | bigram | 20000098 | 10000103 |
| 3 | bigram | 30000201 | 10000121 |
| 4 | bigram | 40000322 | 10000139 |
| 5 | bigram | 50000461 | 10000141 |
| 6 | bigram | 60000602 | 10000169 |
| 7 | bigram | 70000771 | 10000189 |
| 8 | trigram | 80000960 | 10000223 |
| 9 | trigram | 90001183 | 10000229 |
| 10 | trigram | 100001412 | 10000247 |
| 11 | trigram | 110001659 | 10000253 |
| 12 | trigram | 120001912 | 10000261 |
| 13 | trigram | 130002173 | 10000271 |
| 14 | trigram | 140002444 | 10000303 |
| 15 | trigram | 150002747 | 10000339 |

- в llama.cpp upstream `build_inp_ple` уже создаёт tensor `rows`. Для mixed-rate hook нельзя использовать текущий PR27 `ggml_map_custom1` без row ids; нужно использовать `ggml_map_custom2(ctx0, emb, rows, ...)` или эквивалентный side-channel. Row slice для token `t`, head `h`: `rows[t*16+h]`, value slice `emb[t*2048 + h*128 : +128]`. Обязательный порядок hook: сначала вычислить score/bits по original unquantized row values для всех rows в batch, затем записывать quantized values in-place; нельзя вычислять sensitivity после overwrite.

## 3. Frozen scalar quantization semantics

Canonical scalar quantization:

```text
ss = 0.0 float64; for j in 0..127 left-to-right: ss += float64(x_j) * float64(x_j)
scale = BF16_ROUND(float32(sqrt(ss / 128.0)) + float32(1e-20))
y = x / scale
index = searchsorted(midpoints(centers), y, side="right")
quantized = BF16_ROUND(centers[index] * scale)
```

BF16 rounding — round-to-nearest-even high 16 bits of IEEE754 float32. Centers frozen:

- Scalar1 `[-0.8020263314247131, 0.7969827055931091]`
- Scalar2 `[-1.5098345279693604, -0.4535883367061615, 0.4509848952293396, 1.4992868900299072]`

PR27 C++ hook использует double accumulation, те же centers, BF16 round-to-nearest-even и `>=` boundaries. Exact scalar harness compiled from the PR27 snippet is bitwise identical to the canonical CPU reference on all exported vector rows (`PR27_SEMANTICS_AUDIT.json`). Legacy NumPy float32-mean screen отличается только порядком accumulation; на 16,384 stratified rows BF16 scales bit-identical, но exact full-table equivalence не доказано; canonical deployment specification intentionally фиксирует float64 accumulation и совпадает с PR27.

## 4. Combined selector и random control

Sparse calibration counts хранятся в `CALIBRATION_COUNTS.npz` как sorted `row_id_u32,count_u32`; absent row => count 0. Для C++ hook дополнительно supplied exact flat binary `CALIBRATION_COUNTS.bin`: magic `PLECNT1\0`, uint64 little-endian entry count, затем sorted interleaved little-endian `row_id_u32,count_u32`. `RUNTIME_GRAM_BLOCKS.f32` — row-major little-endian `float32[16][128][128]`. Validation usage не используется.

```text
e1 = scalar1(x) - x
pairwise128(v): repeat 7 times v[k] = v[2k] + v[2k+1]
a_i = pairwise128_j(float64(e1_j) * float64(G_head[j,i]))
numerator = pairwise128_i(a_i * float64(e1_i))
norm = pairwise128_j(float64(x_j) * float64(x_j))
sensitivity = float32(numerator / (norm + 1e-30))
combined_score = frequency_weight[count] * float64(sensitivity)
combined bits = 2 iff combined_score >= threshold
random bits = 2 iff splitmix64_uniform(row_id) < fraction
```

`frequency_weight` — frozen exact lookup for integer counts 0..12: `[1.0, 1.6931471805599454, 2.0986122886681096, 2.3862943611198908, 2.6094379124341005, 2.791759469228055, 2.9459101490553135, 3.0794415416798357, 3.1972245773362196, 3.3025850929940459, 3.3978952727983707, 3.4849066497880004, 3.5649493574615367]`. Это exact float64 equivalents of `1+log1p(count)` на текущей calibration table; exact C99 hexfloat forms also recorded in `FROZEN_SELECTOR_CONFIG.json`, runtime не должен зависеть от platform libm. Strict IEEE754 semantics required: no fast-math, no reassociation and no fused multiply-add contraction (`-ffp-contract=off` or equivalent). `splitmix64_uniform` — exact function в `runtime_reference.py`; raw uint64 vectors включены в `MIXED_RATE_TEST_VECTORS.npz`.

| target extra-bit fraction | combined threshold | random threshold | nominal Scalar2 rows |
|---:|---:|---:|---:|
| 0.07 | `1.79820168018341` | `0.07` | 11200251 |
| 0.1 | `1.7186084985733` | `0.1` | 16000358 |
| 0.2 | `1.57386445999146` | `0.2` | 32000717 |
| 0.42 | `1.41416108608246` | `0.42` | 67201505 |

Offline exact quota encoder вместо fixed threshold обязан sort all valid row scores descending, выбрать exactly nominal rows и deterministic tie-break by smaller row_id. Для bounded runtime diagnostic допустим frozen threshold, но тогда фактические bytes являются random/sample-dependent и должны сравниваться с `ALLOCATION_UNCERTAINTY.json`.

## 5. Required runtime verification before KLD

Перед любым KLD/PPL запуском GPU-agent должен загрузить `MIXED_RATE_TEST_VECTORS.npz` и проверить без model inference:

1. recompute row ids from `lookup_tokens` == `lookup_expected_rows` for all 64 positions, plus `lookup_edge_tokens` == `lookup_edge_expected_rows` for 16 EOS-boundary positions;
2. Scalar1/Scalar2 quantized BF16 bits exact for all vector rows;
3. sensitivity, combined score, splitmix64 raw hashes exact under the frozen strict-IEEE pairwise/lookup semantics;
4. assignment bits exact for 7%,10%,20%,42% combined/random;
5. concatenated token outputs exact for two token positions;
6. first mismatch must print row id, head, selector, fraction и bitwise expected/actual values.

Только после этого допустимы runtime arms:

- `mixed_combined_f007`, `mixed_combined_f010`, `mixed_combined_f020`, `mixed_combined_f042`;
- `mixed_random_f007`, `mixed_random_f010`, `mixed_random_f020`, `mixed_random_f042`;
- existing PR27 `scalar1`/`scalar2` controls.

Frozen rank16 не включать в default candidate. PR27 уже измерил downstream degradation rank16; новый training не нужен.

## 6. PR27 compatibility audit

| component | status |
|---|---|
| centers | exact match |
| boundary rule | exact match (`>=` / searchsorted side=right) |
| BF16 rounding | exact round-to-nearest-even match |
| 16×128 head concatenation | exact match |
| scale accumulation | PR27 double accumulation matches Phase8 canonical; legacy CPU float32 mean equivalent on tested rows |
| row-id visibility | **missing in PR27 hook**; required for combined selector |
| mixed per-row rates | **missing in PR27 hook**; required new mode |
| sparse counts / Gram | **not loaded in PR27**; supplied here compactly |

## 7. Limits

- Это bounded runtime specification, не proof of end-to-end quality.
- sensitivity Gram comes from Phase6/7 bounded calibration projections; cross-head interactions не используются.
- threshold fitting uses split-independent random rows and calibration counts only.
- exact quota full-table encoder still requires one offline pass over original table or a trusted precomputed allocation bitmap; runtime test его не materializes.
