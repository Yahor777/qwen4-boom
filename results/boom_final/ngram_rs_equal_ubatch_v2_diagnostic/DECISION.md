# NGRAM equal-ubatch rs-replay diagnostic v2

## Статус

**INCONCLUSIVE / diagnostic-only. Не интегрировать в canonical launch и не считать correct speedup.** Текущий результат показывает, что rollback replay сам по себе работает в bounded no-trim контроле, но equality relaxation `n_ubatch == n_rs_seq + 1` численно несовместим с production-default Vulkan multi-column matvec composition в случаях, где equality создаёт короткий one-token prefill ubatch. Bounded witness становится exact только при `GGML_VK_BATCH_INVARIANT_MM=1`; fixed flash-attention split не устраняет расхождение.

Это **не RX570 результат**. Все прогоны выполнены на cloud NVIDIA T4 с Polaris-like Vulkan feature disables. Это также не exact rollup-v7 integration proof: локальное дерево имело stale integration differences вне двух файлов patch surface. Поэтому patch ниже — только default-off diagnostic surface для coordinator review.

## Что делает patch

`ngram-rs-equal-ubatch-diagnostic-v2.patch`

- sha256: `47482614c3280844383852f10f6f6df36ae66ac5ce7e07fa9b9dbc3441e219cf`
- bytes: `2,803`
- additive-only, layered after ngram rs-replay v1.
- files: `common/common.cpp`, `src/llama-batch.cpp`.
- `src/llama-context.cpp` intentionally absent: optional warning hunk removed, чтобы не использовать stale/mismatched rollup-v7 context preimage.
- default OFF: без `LLAMA_BOOM_RS_ALLOW_EQUAL_UBATCH=1` сохраняется strict fail-closed `n_ubatch > n_rs_seq + 1`.
- с env `1`: validation допускает `n_ubatch == n_rs_seq + 1`, а `llama-batch.cpp` не падает на equality. Debug build/log может печатать witness `rs tail constraint trimmed ...` через существующий batch debug path.
- нет silent clamp, нет canonical enable, нет изменений checkpoint/weights.

Exact pre/post hashes:

| file | preimage sha256 | postimage sha256 |
|---|---|---|
| `common/common.cpp` | `eee7307072aa01e4f1f9c2e3e4de4b9c947193608f7f723b36c2ac5cc3f73c28` | `753219ac76b65ff1e559b978ed626b67ac3f9ad2633379a91677ee3709a771e0` |
| `src/llama-batch.cpp` | `199f823dcfc4f8270ccb4c185025c2447e0878f2e8b86039386284a7c3d42745` | `30ec44a5144515a48c7c7df3277257d781a798610d6d1e93772728a9816959d4` |

Validation:

- `git apply --check` PASS, `git apply` PASS, postimage byte-identical both files.
- `git apply --reverse --check` PASS, reverse PASS.
- Vulkan compile PASS after removing the optional stale-context warning hunk: `cmake --build /home/ubuntu/llama-pr65-check/build-vulkan --target llama-server -j16`, rc0.

## Исходная гипотеза

Runtime microanalysis `rs_equal_ubatch_microanalysis.json` (`sha256 f16bccb4a377d551bd70c0b6b6937f80ede827c5f7907e8fc46ec1eda8b10b14`) показал, что strict `>` консервативен и equality может быть correct for the rollback invariant: len==K optimal, а len `K+1...2K-1` degenerates into small multi-ubatch paths. Для owner-shaped `ub2/depth1` equality важна, потому что `K = n_rs_seq + 1 = 2`.

Однако correctness invariant rollback memory не эквивалентен numerical equality всего production graph. Если equality trimming меняет batch composition (например prompt19 -> prefill ubatch1 + verification/decode ubatch2), quantized multi-column Vulkan matvec kernel может дать другие low bits/logits, чем batch1/continuous composition.

## Harness

Harness copies находятся в `harness/`:

- `ngram_rs_matrix2.py` — общий server runner.
- `test_equal_ubatch_even_control.py` — even/no-trim real-acceptance control.
- `test_equal_ubatch_even_forced.py` — even/no-trim forced-reject control.
- `test_equal_ubatch_odd_forced.py` — odd/trim forced-reject default-kernel control.
- `test_equal_ubatch_odd_batchinv.py` — odd/trim forced-reject с MM+fixed-FA controls.
- `test_equal_ubatch_odd_selective.py` — odd/trim forced-reject selective MM-only vs FA-only.
- `test_equal_ubatch_v2_probe.py`, `test_equal_ubatch_v2_multi.py`, `test_equal_ubatch_v2_real.py`, `test_equal_ubatch_instrumented_smoke.py` — предварительные forced/multi/real/instrumentation controls.

Common server shape: production fallback GGUF `Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf`, ctx512, b8, ub2, `-ngl all`, direct-I/O expert streaming, pipeline enabled, seed123, temp0/top_k1. Draft type `ngram-map-k`, depth1 (`size_n=2,size_m=1`). Forced rejection uses `--spec-synth-rates 0`. Rejected draft tokens are never counted as output throughput.

## Decisive numerical isolation

### 1. Even/no-trim forced-reject control: PASS

Prompt20 does not create equality prefill trim. Token hash is identical across no-spec, checkpoint and rs_equal:

```text
08b381b219ee3965df46f4f31aab4be2af27465a19bbed75d52591f1368c01a5
```

rs_equal had 10 non-checkpoint rollback events and zero checkpoint fallbacks. Therefore rollback replay itself is validated by this bounded no-trim exact control.

### 2. Odd/trim forced-reject with production-default kernels: FAIL

Prompt19 creates exact witness:

```text
split_equal: rs tail constraint trimmed 1 tokens (n_ubatch = 2, n_keep_tail = 2)
```

Token hashes:

| mode | token sha256 |
|---|---|
| checkpoint | `7ba1ef2b49ef31cfc662098d0b87fb58072e73aa06808412265706ae28ae4c7f` |
| rs_equal | `c6814d8b4be4ed9c8524662cd9cd06b250af7647eec73c30d08c6bd691380202` |

The divergence begins before/independently of rollback-dependent acceptance: first differing generated token occurs after initial shared prefix and forced rejection means rollback is exercised but cannot explain the initial batch-composition difference. RS had 8 rollback events and zero checkpoint fallbacks.

### 3. Selective batch-invariance controls

The existing Vulkan batch-invariance patch reference is `runtime/boom_final/patches/llama-pr67-worker-vulkan-batchinvariance-v11.patch`, sha256 `91feebb572011cc6624db1d2b00fd443facabcce473f4174e4ec75991a88ac36`. It was applied only locally as a diagnostic experiment; it is **not** included in the v2 equality patch and not claimed as integration-ready.

Odd/trim forced-reject results:

| Vulkan controls | rs_equal token sha256 | verdict |
|---|---|---|
| `GGML_VK_BATCH_INVARIANT_MM=1` + `GGML_VK_FA_FIXED_SPLIT_K=4` | `7ba1ef2b49ef31cfc662098d0b87fb58072e73aa06808412265706ae28ae4c7f` | exact vs same-control no-spec |
| `GGML_VK_BATCH_INVARIANT_MM=1` only | `7ba1ef2b49ef31cfc662098d0b87fb58072e73aa06808412265706ae28ae4c7f` | exact; sufficient in this bounded witness |
| `GGML_VK_FA_FIXED_SPLIT_K=4` only | `c6814d8b4be4ed9c8524662cd9cd06b250af7647eec73c30d08c6bd691380202` | same divergence as default; insufficient |

Interpretation: the necessary exactness control in this witness is batch-invariant multi-column matvec. Fixed FA split is not the cause/control for this short-context case.

## Minimal low-level logits-bitwise gate under MM-only

Harness `harness/test_equb_mm_invariance.cpp`, sha256 `c8570f4a28ad30c9e14c414cfc52614295f673b5c2f40851ac207f770a949206`, compares the full vocab (`248,320` float logits), not token IDs only. Shape: ctx64, n_batch2, n_ubatch2, n_seq_max1, n_rs_seq1, KV f32/f32, direct-I/O streamed experts, Vulkan all layers, Polaris-like disables. Summary JSON: `results/mm_invariance_lowlevel_summary.json`, sha256 `12d26cd901c8f4668b980be2d79b5eac98883e5b269a31f6fddda4c25a63cbb4`.

| gate | default Vulkan MM | `GGML_VK_BATCH_INVARIANT_MM=1` |
|---|---|---|
| composition len19, trimmed `1+2...+2` vs reference `2+...+1` | FAIL `89/248320` bitwise | PASS `248320/248320` bitwise |
| rollback r=1 after len19 trimmed composition, redecode final token | FAIL `211/248320` bitwise | PASS `248320/248320` bitwise |
| exactly-K len2 ubatch, rollback r=1, redecode same token | FAIL `114/248320` bitwise | PASS `248320/248320` bitwise |
| rollback r=2 outside depth1 coverage | fail-closed PASS | fail-closed PASS |

This is the minimal decisive T1/T4/composition scope: it directly tests the production-shaped ub2/depth1 boundary and the trimmed-prefill witness. T2/T3/T5-T7 were not expanded because the numerical gate was decisive at this minimal scope; the analytic degeneration/zero-progress matrix remains in `results/rs_equal_ubatch_microanalysis.json`, and no claim is made beyond these bounded cases.

## MM-only cost control

Harness `harness/test_equb_mm_cost.py`; summary `results/mm_only_cost_control.json`, sha256 `bee611c941f076fc0106cd96d241c269ac44cd4ef3788ea2e09c6a3471cf7d23`. Same production server shape, no speculation, code prompt19, n32, two repeats per mode.

| mode | decode tok/s mean | prompt tok/s mean | output hash |
|---|---:|---:|---|
| default | `3.20184` | `3.44750` | `7ba1ef2b49ef31cfc662098d0b87fb58072e73aa06808412265706ae28ae4c7f` |
| MM-only | `3.20763` | `3.42307` | same |

Ratios: decode `1.00181x`, prompt `0.99292x`. Therefore MM-only is neutral within this small T4 control and is not materially worse. This is not an RX570 performance inference.

## Owner-shaped ub2/depth1 economics under MM-only

Harness `harness/test_equb_mm_economics.py`; summary `results/mm_owner_shaped_economics.json`, sha256 `900cebcc118efe2af5be4c15269d607738900b263bf58159f58d158083a3fe21`. Config: b8/ub2, ngram-map-k depth1, ctx512, production fallback, direct-I/O streamed experts, `GGML_VK_BATCH_INVARIANT_MM=1`, greedy seed-pinned, T4 diagnostic.

Greedy token arrays are exact across no-spec/checkpoint/rs_equal for both prompts.

| prompt | acceptance | no-spec tok/s | checkpoint tok/s | rs_equal tok/s | rs/no-spec |
|---|---:|---:|---:|---:|---:|
| repetitive digits | `23/23` | `5.824` | `6.059` | `6.335` | `1.0878x` |
| natural code | `0/2` | `2.776` | `2.522` | `2.784` | `1.0030x` |

rs_equal removes all checkpoint fallbacks (`0` checkpoint events, 2 non-checkpoint rollbacks total), but the upside remains workload-dependent and small. It is not a general speedup and not by itself a path to 100 accepted tok/s.

## Real-acceptance/economics evidence before MM control

These rows predate the selective MM control and therefore must not be treated as final economics. They explain why the failure was detected:

| prompt | no-spec tok/s | checkpoint tok/s | rs_equal tok/s | exactness |
|---|---:|---:|---:|---|
| repetitive digits | `5.925` | `6.268` | `6.591` | exact all modes |
| natural code | `2.883` | `2.571` | `2.969` | rs diverged under default kernels |

Even where output was exact, T4 diagnostic speedup is small and workload-dependent. These are not owner-shaped hardware results.

## Limitations

- Full-vocab logits-bitwise evidence exists only for the minimal bounded low-level cases above. Broader multi-seq/long-context/sampling target-distribution evidence remains absent.
- Local integration tree is stale relative to exact rollup-v7/v8 in QSA/context areas. This artifact intentionally avoids `src/llama-context.cpp` in patch surface.
- Vulkan batch-invariance v11 did not apply cleanly to the local tree at first hunk ordering; it was manually reconstructed only for local diagnostic testing. Runtime worker/coordinator own any integration-quality port.
- qsa-packed exact production differences are outside this test; no claim is made for exact rollup-v7 production graph.
- Tests are short ctx512/n32 bounded witnesses, not 128K long-context evidence.
- No owner-PC execution; all performance numbers are T4 diagnostic only.

## Decision

**FAIL for production-default kernels; conditional bounded PASS for the MM-controlled witness.**

`GGML_VK_BATCH_INVARIANT_MM=1` passes the minimal full-vocab logits-bitwise composition/rollback gate and its cost is neutral in the small T4 server control. Owner-shaped ub2/depth1 rs_equal is exact in two bounded greedy workloads and gives only a small workload-dependent speedup (`1.088x` repetitive digits, neutral natural code). Nevertheless this remains diagnostic-only because the evidence is bounded, the local tree is not exact rollup-v7, the Vulkan control patch is not integration-reviewed here, and broader multi-seq/long-context/sampling evidence is absent. No canonical integration and no owner-shaped performance claim.
