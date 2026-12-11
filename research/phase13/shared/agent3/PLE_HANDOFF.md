# Phase13 Agent3 — PLE CP/Trellis handoff

Статус: **bounded working component готов; downstream GO не заявляется**. KLD/PPL/generation CP/CPS3 candidates — `NOT_MEASURED` до controlled Agent4 evaluation. Agent4 PR50 уже измерил PVQ17 control как catastrophic, но это не measurement нового CP/CPS3 candidate. Полная semantic 160,003,086-row таблица не была encoded в этой session из-за compute cost, но canonical BF16 GGUF input теперь downloaded и bit-verified; ниже есть deterministic streaming builder, exact input hash/layout и revised measured throughput blocker.

## 1. Что передать Agent1/Agent4

Один compact candidate — hybrid `cp1p0_s3_mlp_exact_exceptions_allcal`: complete CPS3 fallback plus sparse exact-BF16 exception memory. Fallback остаётся обязательным для every valid row; exceptions не удаляют и не rehashируют ничего.

Base fallback component:

- `cp1p0_s3_mlp_denoiser`
- production payload: grouped CPS3, effective **16.375236 bytes/row** — 16 bytes trellis transitions + 3-bit scale index, packed eight rows per131-byte group
- direct production layout с shared centers, 8-entry scale table и CPMLP13 denoiser metadata: **2,620,235,776 bytes**
- bounded transport stream: `research/phase13/ple_cp/cp1p0_s3_bounded.cpenc13`
  - size 903,528 bytes
  - SHA256 `795b2a25c1be54ab9da004f7919a08a2d45b2fbe66e1233b823d2af914bf187b`
  - transport row is17 bytes: 16-byte trellis code + uint8 scale index; stream magic is distinct `CPS3E13`; production direct builder packs these indices into3 bits/row
- scale table: `research/phase13/ple_cp/cp1p0_s3_scale_table.bin`, SHA256 `fa53a01a8dba6cb91c53210944f42b2edd9708c2558268c545b46d34482eb33b`, values `[29,32,33,34,35,36,39,44]`
- decoder weights: `research/phase13/ple_cp/cp1p0_s3_mlp_denoiser.cpmlp13`
  - size 136,720 bytes
  - SHA256 `911489352fef77965a2697f527b13bb585b42b7f3054ac35b6b7be9ce7837405`
- coordinate-only ablation decoder: `research/phase13/ple_cp/cp1p0_s3_coordinate_mlp_denoiser.cpmlp13`, SHA256 `3d3cc6f62ce4c51aa30dedd624d7b424014eb8c613f158be6a6dfc7240d2a61d`; it is an alternative for ablation, not an additional release component

Exact exception-memory component:

- artifact: `research/phase13/ple_cp/cp1p0_s3_exact_exceptions.pleexc13`
  - rows22,614 — every canonical row observed in calibration split; no validation/test frequency or threshold fitting
  - size5,883,736 bytes = 4096-byte header + 22,614×256 exact BF16 row bytes + 22,614×4 sorted uint32 row-id bytes
  - SHA256 `9ce711c35db1002c380f013691ebea1b7212ac7a1cdea68b4293591166e9545f`
  - every stored row bit-verified against pinned canonical GGUF (`canonical_gguf_value_mismatches=0`)
- vectors: `research/phase13/ple_cp/EXCEPTION_TEST_VECTORS.npz`, SHA256 `c3280ffb827d1df42f8cf60de7bba86a6d447d497b99ecab8c9118026f345ee5` (256 hit rows plus128 deterministic miss queries with expected hit flags/output)
- lookup: sorted canonical row ids + binary search; hit uses exact BF16 row and bypasses CPMLP for that row, miss uses complete CPS3+denoiser fallback
- native mixed hit/miss lookup measured p50 около100–135ns for2048 accesses in the small artifact; this does not include fallback decode on miss
- combined physical bytes: **2,626,119,512**; effective **16.412009 bytes/row**; complete projection **9,889,378,744 bytes**, margin **110,621,256 bytes**
- fallback higher-byte CP1-log8 sparse artifact remains available for ablation, но не является primary compact candidate

Один high-rate reference:

- `cp2p0_log8_mlp_denoiser`
- 33 bytes/row payload
- direct production layout с decoder metadata: **5,280,284,672 bytes**
- bounded sparse artifact SHA256 `d2a941c42894b53822ae2772792a5c20de7cf3f4bc84850c0e06021685d45651`
- decoder weights SHA256 `fb268ede87db38b3b5b5160564275998821df72dad40c48eb2eaa6f0138501ee`

Exact test vectors:

- compact CPS3 vectors: `research/phase13/ple_cp/CPS3_TEST_VECTORS.npz`
  - SHA256 `77b994b9b83504e785ab0fed820948b4f1632d63f278a3576f3a62e42762a3fd`
  - содержит row ids, head ids, transport payload, scale table, float32 decode, torch MLP decode и BF16-RNE variants для первых64 canonical rows + deterministic192 non-contiguous rows
- legacy CP1/CP2 vectors: `research/phase13/ple_cp/CP_TRELLIS_TEST_VECTORS.npz`
  - SHA256 `14c3f3f98f9c754312bf922b4a631dae2f3ffa98196d5e0affbbb6ded42e8a94`

Полный manifest: `research/phase13/ple_cp/PLE_CANDIDATE.json` (`schema=phase13.ple_candidate.v2`; compact hybrid сохраняет fallback decoder/stream/vector fields для backward-compatible consumption, а additive exception sidecar описан отдельным `exception_component`).

## 2. Exact row lookup semantics

Использовать только original Qwen4 PLE hash. Никакого rehashing.

- 16 heads: heads0–7 bigram, heads8–15 trigram.
- uint64 wrap multipliers: `[23703573157769,20109073645365,8052911324071]`.
- EOS padding token `248044`.
- per-head vocab sizes: `[10000019,10000079,10000103,10000121,10000139,10000141,10000169,10000189,10000223,10000229,10000247,10000253,10000261,10000271,10000303,10000339]`.
- offsets — префиксные суммы; valid row end `160,003,086`; trailing unaddressed rows `498` не кодируются.
- `row = mixed % vocab[head] + offset[head]`.
- collisions сохраняются exactly: разные ngrams, попавшие в один bucket, обязаны получить один и тот же vector. Числовой bucket id не является semantic embedding.

Реализация проверки: `experiments/ngram_trace_analysis.py::ple_rows_for_tokens`; bounded audit `research/phase13/ple_cp/ROW_COVERAGE.csv` восстановил teacher rows bit-exactly (`teacher_lookup_mismatches=0`).

## 3. Direct physical layout

### Primary compact fallback format: `PLE_CPS3_DIRECT`

Little-endian:

1. fixed header4096 bytes;
2. metadata section aligned to4096:
   - first4096 bytes — shared Gaussian HYB centers `float32[512,2]`;
   - next8 bytes — scale table `uint8[8]` of integer log8-q values `[29,32,33,34,35,36,39,44]`;
   - then raw `CPMLP13` decoder weights;
3. per-head payload sections aligned to4096;
4. payload grouped by eight local rows in each head.

Each full group is exactly131 bytes:

```text
8 x 16 bytes CP1 trellis codes = 128 bytes
8 x 3-bit scale indices = 24 bits = 3 bytes, MSB-first
total = 131 bytes
```

For local row `r` within a head:

```text
group = r // 8
within = r % 8
group_base = payload_base + payload_offsets[head] + group * 131
code = group_base + within * 16 .. +16
scale_index = bits [within*3, within*3+3) of group_base+128..+131, MSB-first
q_scale = scale_table[scale_index]
```

Tail groups are zero-padded to the same131-byte stride. Exact offsets/totals are in `PLE_CANDIDATE.json` and `cps3_format.cps3_direct_layout`. Production direct total including aligned centers+scale table+MLP weights is **2,620,235,776 bytes**. The bounded `.cpenc13` artifact stores17 transport bytes/row only because full semantic table is absent; it is not the final random-access layout. `cps3_format.build_cps3_direct_container` converts the stream into grouped direct layout and was verified on first64 bounded rows with0 mismatches.

### Exact exception sidecar: `PLEEXC13`, little-endian

Layout for `N=22,614`:

```text
0..4095: fixed header with JSON manifest at byte128
4096..4096+256N-1: exact BF16 rows in strictly increasing canonical row-id order
4096+256N..end: uint32 sorted canonical row ids
total = 4096 + 260N = 5,883,736 bytes
```

Lookup is binary search over sorted row ids. On hit, copy/decode the exact BF16 row and bypass the CPMLP denoiser for that row. On miss, use the complete CPS3 fallback path above. Row membership is canonical row identity, so original hash collisions remain exact: two colliding ngrams query the same row id and receive the same vector. There is no rehashing and no deletion of fallback rows.

### Legacy/reference format: `PLE_CP13_DIRECT`, little-endian:

1. fixed header 4096 bytes;
2. metadata section aligned to 4096:
   - первые 4096 bytes — shared Gaussian HYB centers `float32[512,2]`;
   - затем raw `CPMLP13` weights, если candidate использует denoiser;
3. per-head payload sections aligned to 4096;
4. payload row stride fixed: 17/25/33 bytes для 1/1.5/2 bits/value + log8 scale.

Адрес row в direct file:

```text
payload_base + payload_offsets[head] + (row_id - head_offsets[head]) * payload_bytes_per_row
```

`payload_offsets` и exact totals находятся в `PLE_CANDIDATE.json` и вычисляются `cp_format.cp_direct_layout`.

Sparse bounded `.plecp13` использует sorted row-id directory только потому, что на VM нет semantic full table. Production integration должна использовать direct indexing, не sparse directory.

## 4. CP/Trellis decode semantics

Reference implementation:

- Python: `experiments/phase13/ple_cp/cp_trellis.py`
- native C++17/OpenMP/AVX-capable: `experiments/phase13/ple_cp/cp_trellis_native.cpp`

Параметры:

- width128, two values per step, 64 steps;
- state width `L=16`, states65536;
- deterministic HYB expansion of shared `float32[512,2]` centers;
- no rotation;
- tail-biting через two-pass Viterbi approximation: first pass over sequence rolled by half the 2-value groups, overlap extracted at the middle state, second constrained pass;
- bitstream MSB-first: initial 16-bit state, затем transition bits; недостающие tail bits восстанавливаются wraparound чтением начала packed stream;
- scale — norm-restoring per-row scalar.

`log8` scale: one byte `q`; `q=0` means zero scale, otherwise

```text
scale = 2 ** ((q - 64) / 16)
```

Encoding conversion фиксирует deterministic nearest integer of `log2(alpha)*16+64`, clamped to `[1,255]`. BF16 output rounding rule, если runtime injection требует BF16 PLE tensor: round-to-nearest-even after float32 decode/denoise. Test vectors содержат и pre-round float32, и BF16-RNE values.

## 5. CPMLP13 denoiser format

Raw sidecar `CPMLP13`:

```text
header struct "<8sII": magic CPMLP13\0, version=1, parameter_floats=34176
float32 head_embedding[16,8]
float32 linear1_weight[128,136]
float32 linear1_bias[128]
float32 linear2_weight[128,128]
float32 linear2_bias[128]
```

Inference for decoded row `x` and original head id `h`:

```text
z = concat(x, head_embedding[h])
hidden = exact_gelu(z @ linear1_weight.T + linear1_bias)
out = x + hidden @ linear2_weight.T + linear2_bias
```

Native и torch implementations согласованы на test rows с max abs diff `1.1920928955078125e-07`. Production denoiser is coordinate-trained on calibration-observed rows, then warm-start fine-tuned with exact-operator functional error on calibration sequences only as the predeclared minimal functional-distortion variant; validation/test не использовались для training/tuning/parameter selection. Coordinate-only decoder сохранён отдельным ablation artifact.

## 6. Local measured evidence

Bounded exact-operator validation (7 validation documents x256 positions; low power, не downstream):

| candidate | output mean | majority-unseen | worst-domain | note |
|---|---:|---:|---:|---|
| PVQ17 control | 0.373953 | 0.398287 | 0.408345 | equal 17B control |
| CP1 base | 0.378778 | 0.386607 | 0.400364 | unseen/worst лучше, mean нет |
| CP1+MLP | 0.350286 | 0.358014 | 0.368828 | higher-byte fallback |
| CPS3+functional-warm MLP | 0.343735 | 0.356147 | 0.367851 | complete fallback, 16.375236 effective B/row |
| **CPS3+fallback+exact exceptions** | **0.291586** | **0.355965** | **0.362768** | **primary hybrid candidate, 16.412009 effective B/row** |
| CP1.5+MLP | 0.244522 | 0.249888 | 0.257862 | intermediate, не влезает в старый substitute ledger |
| PVQ33 control | 0.203177 | 0.218247 | 0.225592 | equal 33B control |
| CP2 base | 0.175310 | 0.178928 | 0.184407 | reference |
| **CP2+MLP** | **0.172855** | **0.176453** | **0.182149** | high-rate reference |

Paired document-level differences against equal-byte controls (`CP_PAIRED_SIGNIFICANCE.csv`):

- CPS3+functional-warm MLP minus PVQ17, all positions: `-0.030218`, t95 CI `[-0.047841,-0.012594]`;
- CPS3+functional-warm MLP minus PVQ17, majority-unseen: `-0.041192`, CI `[-0.046424,-0.035960]`;
- exact exceptions minus no-exception CPS3 fallback, all positions: `-0.052149`, CI `[-0.140411,+0.036112]`; every one of7 docs is negative, но CI wide because one JSON/tool document dominates;
- exact exceptions minus fallback, majority-unseen: `-0.000407`, CI `[-0.001081,+0.000268]` — unseen generalization почти не изменяется, как expected;
- CP1-log8+MLP fallback minus PVQ17, majority-unseen: `-0.038397`, CI `[-0.045212,-0.031582]`;
- CP2+MLP minus PVQ33, all: `-0.030323`, CI `[-0.047290,-0.013355]`;
- CP2+MLP minus PVQ33, majority-unseen: `-0.039676`, CI `[-0.046402,-0.032950]`.

Это local functional evidence, не quality release evidence.


## 6a. Agent4 PR50 coordination update

Agent4 [PR #50](https://github.com/Yahor777/qwen4-boom/pull/50) measured the PVQ17/M17 equal-byte control in a controlled teacher-forced external replacement surrogate: mean-domain KLD **0.376086**, worst-domain KLD **1.191137**, pooled PPL ratio **1.263734**, top1 **0.834174**. This is a catastrophic quality fail, but it is **not** a CP/CPS3 measurement, not integrated packed codec evidence, and not full-BF16 parity. Therefore it must be reused as the control baseline where exactness matches, while the primary remaining task is direct measurement of hybrid `cp1p0_s3_mlp_exact_exceptions_allcal` itself.

## 7. Lookup/encoding measurements

Bounded mmap random row decode, 2048 accesses (`LOOKUP_BENCHMARK.csv`):

- CP1 base cold p50/p95: 304/390 ns; warm p50/p95: 233/255 ns;
- CP1+MLP cold p50/p95: 3058/3333 ns; warm p50/p95: 3038/3138 ns;
- CPS3+functional-warm MLP grouped layout cold p50/p95 около2.9/3.2 µs; warm p50/p95 около2.6–2.9/3.0–3.2 µs across repeated runs;
- CP2 base cold p50/p95: 390/473 ns;
- CP2+MLP cold p50/p95: 3143/3615 ns.

Production-sized storage footprint diagnostic (`LARGE_STORAGE_LOOKUP_BENCHMARK.csv` и `LARGE_STORAGE_CPS3_LOOKUP_BENCHMARK.csv`; payload content repeated bounded rows solely for paging footprint):

- CP1 cold mean/p50/p95 около `206/203/368 µs`, warm mean около `0.48 µs`;
- CP2 cold mean/p50/p95 около `214/207/291 µs`, warm mean около `0.66 µs`;
- CPS3 base cold mean/p50/p95 около `204/204/363 µs`, warm mean около `0.45 µs`;
- CPS3+MLP cold mean/p50/p95 около `205/207/306 µs`, warm mean около `3.18 µs`.

Это Linux VM measurement, не Windows/RX570/100MB/s target measurement. На 100MB/s cold random-page amplification может стать bottleneck без cache/prefetch; quality-independent speed GO нельзя заявлять.

Encoding throughput после exact-output native optimization:

- CP1 streaming encoder on first4096 canonical GGUF rows: **2135 rows/s** на8 VM cores;
- direct native encode median on4096 rows: **1858 rows/s**;
- linear CP1 full valid-table projection — порядка **21–24 часов 8-core CPU time** вместо ранее измеренных около12 суток для unoptimized pilot;
- CP1 optimized encoder output exact against existing reference payload (`0/256` row mismatches).

Canonical input is now available/reproducible: `ngram/Qwen4-35B-A3B-ngram-BF16.gguf`, size **40,960,917,696 bytes**, SHA256 `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49`, tensor data offset192, row stride256 bytes. First256 teacher rows match bitwise. Это устраняет input-availability blocker, но не compute blocker: exact batched PyTorch Viterbi backend (`--backend torch --device cuda`) реализован и CPU-tested bit-exact на small streaming control, но CUDA throughput NOT_MEASURED; перед full-table encoding нужен controlled pilot. Fallback — distributed CPU. Decode/inference не имеет этого blocker.

## 8. Agent4 GPU tasks

`research/phase13/ple_cp/GPU_TASKS.json` содержит очередь:

1. priority1: measure hybrid `cp1p0_s3_mlp_exact_exceptions_allcal` downstream mean/worst domain KLD, PPL ratio, generation; reuse Agent4 PR50 PVQ17 catastrophic control where exactness matches rather than rerunning it; verify exact-exception hit/miss vectors before quality evaluation;
2. priority2: `cp2p0_log8_mlp_denoiser` vs equal-byte `pvq33_h33` — high-rate reference;
3. optional ablation hybrid vs no-exception CPS3 fallback vs coordinate-only/functional-warm MLP только если primary positive/ambiguous;
4. preparation task для full-table encoding.

Перед любыми quality measurements необходимо проверить row ids, scale-index unpacking и decoded vectors по `CPS3_TEST_VECTORS.npz`; legacy CP1/CP2 vectors нужны только для ablation/reference.

## 9. Negative results / closed families

- Metric-whitened full-row CP transform не улучшает baseline CP: CP1 output около0.3815–0.3835 против0.3788 baseline; CP2 около0.1766–0.1771 против0.1753 baseline. Семейство закрыто в текущей форме (`CP_METRIC_TRELLIS_PARETO.csv`).
- Compositional learned n-gram memory — **NO-GO**: даже token embedding upper bound хуже mean fallback на unseen rows; hashcomp32 functional output mean `0.780072`. Numeric bucket ids не использовались как semantics. Подробности `COMPOSITIONAL_MEMORY_PARETO.csv`.
- Sparse exact memory в bounded corpus сохраняет collisions через canonical row/bucket keys, но validation hit fraction только `0.1770`; это не universal representation.
- Full linear recovery overfits corrected layer10 handoff; nonlinear rank/MLP не дает качественного переноса. Единственный positive signal — tiny diagonal affine correction, но absolute error остается высокой.

## 10. Explicit limitations

1. Semantic full table не encoded в этой session; artifact является bounded slice с correct production projection. Canonical BF16 input table verified, but full CP encoding remains a compute/preparation task.
2. Teacher corpus маленький: 7 calibration и7 validation documents x256 positions. Statistical power limited.
3. Downstream KLD/PPL/generation CP/CPS3 candidates — NOT_MEASURED; PVQ17 control external surrogate measurement is recorded from Agent4 PR50 but does not measure the new candidates.
4. Corrected layer10 recovery — только layer10 output reconstruction, не final logits.
5. Complete projection использует coordinated Phase13 non-PLE ledger Agent1/PR49 `7,263,259,232` bytes (core excl MTP + packed experts + vision + DFlash2 + metadata), но это всё ещё projection, не integrated artifact. Hybrid complete projection: **9,889,378,744 bytes**, margin **110,621,256 bytes**. Это byte feasibility projection, не quality approval.
6. Exact exceptions покрывают только rows, наблюдавшиеся в маленьком calibration corpus. Validation hit/access coverage diagnostic `0.177037`; real deployment coverage NOT_MEASURED. Они не улучшают truly unseen rows representation, но complete fallback сохраняется для всех rows.
