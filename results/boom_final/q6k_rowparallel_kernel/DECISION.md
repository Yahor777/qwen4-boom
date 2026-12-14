# q6_K row-parallel mmvec diagnostic

Status: **PASS for a narrow exact-kernel hypothesis; diagnostic-only; not a system PASS**.

## Hypothesis

Production q6_K `MUL_MAT_VEC m=8192 n=1 k=256` (hc_up) uses one q6_K superblock per row. In the baseline Vulkan kernel each row is computed by 16 lanes, but the subgroup-sized workgroup contains additional 16-lane groups intended to parallelize multiple superblocks. With `k=256` there is only one superblock, so those lane groups are idle while rows are processed sequentially.

The tested change uses those otherwise idle lane groups to compute independent rows in parallel. It also replaces scale exchange through shared memory/barriers with exact subgroup shuffles.

## Exactness argument

The optimization is intended to be bitwise-preserving, not merely numerically close:

1. Each row is still computed by the same 16 relative lanes with the same q6_K dequantization, same four scalar accumulators, same scale multiplication order, and same final FMA order.
2. Subgroup shuffle copies exact scale/value bits; it does not round or reorder arithmetic.
3. Before reduction, row contributions are moved back into lane positions 0..15 and lane positions 16+ are zeroed. Therefore the existing reduction sees the same lane-index/value distribution as the baseline kernel.
4. Shapes that do not satisfy `num_blocks_per_row == 1`, matching row/group geometry, and `workgroup_size == subgroup_size` keep the old path.
5. Devices without subgroup shuffle must use the existing shared-memory fallback; the C++ patch selects the non-shuffle shader in that case.

This is a constructive bitwise argument, but the validation below is still bounded and not a full production exactness matrix.

## Measured production-shaped kernel effect

Hardware boundary: Linux cloud NVIDIA T4, Vulkan, conservative Polaris-like feature disables (`GGML_VK_DISABLE_BFLOAT16/COOPMAT/COOPMAT2/F16/INTEGER_DOT_PRODUCT=1`). This is **not RX570 evidence**.

Shape: `MUL_MAT_VEC q6_K m=8192 n=1 k=256`, approximately 80 invocations per decode token in the production hostcache trace.

| variant | hc_up median us/invocation, 3 repeats | median of medians | effective q6 weight scan |
|---|---:|---:|---:|
| baseline | 22.912, 22.880, 22.992 | 22.912 us | 75.08 GB/s |
| row-parallel | 16.096, 16.032, 16.096 | 16.096 us | 106.88 GB/s |

Delta: **6.816 us/invocation**, **1.423x kernel speedup**, **29.75% kernel-time reduction**. Estimated dense-kernel critical-path saving is `6.816 us * 80 = 0.545 ms/token`. Against the previously measured 23.85 ms/token GPU kernel total this is only about 2.3%, so it is not sufficient for the 100 tok/s goal.

Final compile smoke after the device-capability fallback edit reproduced hc_up median `16.096 us` (241 samples) and exact stdout hash `8a26bef92cbe09b82705b4dcc0e389103a7f5c053b13134371031073e030dbcd` for the n=4 math control.

## Exact-output matrix

Greedy `--temp 0 --seed 42`, same production GGUF, n=16, batch/ubatch 8, hostcache CPU-share 1.0 diagnostic configuration. stdout bytes matched exactly for every tested case:

| case | stdout sha256 | result |
|---|---|---|
| math | `18d93408a2b8ac8061d94bc84a1a4dca0f11b6472af4b418b52d08291e66ad42` | exact match |
| code | `325e4e194193cfe4956247f43c2e99d884c1309744f346dd1c63e4aa7bf84d1b` | exact match |
| Russian | `23db5838fbac35c0a499b10965f8f85afed35d139e1eb1365b40a59918497df4` | exact match |
| English | `0263abe1138f0b93f10360afa6640909df290426677cbd202c84372ec46dc8fc` | exact match |

This is exact-output evidence, not a full logits bitwise proof. The implementation has a bitwise-preserving construction argument above, but full production validation still needs broader logits/bitwise controls, long context, multi-slot, forced rollback/speculative interaction if enabled, and sampling-distribution controls.

## End-to-end economics in current harness

End-to-end wall was neutral/noisy. In three short hostcache math controls, baseline eval was about 83.38-84.58 ms/token and row-parallel about 83.70-91.12 ms/token; the third row-parallel repeat had an outlier. The measured kernel saving is only 0.545 ms/token and the hostcache CPU-share configuration is dominated by expert CPU/I-O and process load. Therefore this artifact **does not claim end-to-end speedup or accepted-token improvement**. It establishes a real exact dense-kernel improvement that becomes relevant only if dense GPU kernels are on the critical path after expert I/O overlap.

## RX570 applicability

The mechanism is potentially more important on Polaris/gfx803 because AMD GCN uses subgroup size 64 and `rm_kq=4`: a one-superblock q6_K row can leave three 16-lane groups idle. The row-parallel geometry is designed to cover that case. However:

- no owner PC was used;
- no RX570 measurement exists;
- subgroup shuffle support/performance on the exact Windows Vulkan driver is unverified;
- if shuffle is unsupported, the patch must fall back and provides no benefit.

## Dense packed-compute production-exactness requirements

The earlier synthetic q4.5 packed batch1 GEMV artifact remains diagnostic-only. To become production-relevant it would need all of the following, none of which is closed here:

1. A deterministic production layout conversion with exact tensor provenance, not synthetic matrices.
2. Coverage for the actual production quant types/shapes and batch compositions, or exact fallback for every uncovered case.
3. Exact-output or bounded-logits validation on production prompts, including rollback/speculative interactions.
4. Memory attribution for any duplicated packed representation; package bytes and resident RAM/VRAM must include both copies if fallback weights remain.
5. Vulkan gfx803-compatible kernels and host AVX2 fallback, measured on target hardware rather than inferred from T4.
6. End-to-end accepted-token accounting including dequantization, output head, state, command submission/sync, and expert I/O overlap.
7. No quality or checkpoint mutation unless separately approved by quality evidence.

Current q4.5 results show that large synthetic GEMVs can approach memory-roofline, but they do not prove that production q4_K/q5_K/q6_K layouts or quality-equivalent repacking can do so within the byte/memory gates.

## Artifacts and reproduction

- Patch: `q6k_rowparallel_scale_shuffle_diagnostic.patch`
  sha256 `abed96b08072481bb75370271737d6d13de2f7a31d094ef795f22ccfbe027052`, bytes 18382.
  Reverse-apply check passed in the local integration tree.
- Machine-readable summary: `q6k_rowparallel_summary.json`.
- Full raw validation matrix and stdout/stderr files: this directory.
- Validation runner: `run_validation_matrix.py`.

Representative command shape:

```sh
llama-completion -m PRODUCTION_FALLBACK -c 512 -b 8 -ub 8 -ngl all -t 4 \
  --lazy-mode on --load-mode dio -cmoe --moe-cache-mib 1024 \
  --moe-cache-cpu-share 1.0 --fit off -p '2+2=' -n 16 \
  --no-warmup -no-cnv --simple-io --temp 0 --seed 42
```

Environment included Polaris-like disables listed above. The validation harness reloads the large model in each process; one sampled process physically read about 15.9 GB during load. GPU sampling was recorded in `validation_matrix.json`; transient utilization reached 100%, while averages are not meaningful because they include direct-I/O model load.

## Decision

**PASS narrow kernel hypothesis, but keep diagnostic-only.** The patch is a credible production-relevant exact dense-kernel candidate because it is bitwise-preserving by construction and measurably reduces q6_K hc_up kernel time on T4. It is not yet an end-to-end speedup, not an RX570 claim, and not canonical integration. Next required validation before integration: exact logits/bitwise comparison on a broader production matrix, AMD/RX570 subgroup behavior, tail-shape coverage, multi-slot/long-context controls, and cost measurement in a configuration where dense GPU kernels are actually critical-path.
