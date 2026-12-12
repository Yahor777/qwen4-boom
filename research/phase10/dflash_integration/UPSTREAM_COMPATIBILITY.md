# Phase 10 — upstream DFlash2 compatibility audit

## Вердикт

Upstream llama.cpp PR33695 — полезная реализация- reference, но **не drop-in integration** для этой ветки. PR открыт, имеет merge conflict и maintainer-requested structural changes. Минимальный runtime patch мал because large generic DFlash/DSpark machinery already exists, но это также означает, что final PR не содержит complete conversion/tokenizer integration evidence.

Инспектированы: upstream commits `c57ff498`→`a659fb2e6`, `src/models/dflash.cpp`, `src/models/dflash2.cpp`, `common/speculative.cpp`, `common/sampling.cpp`, server verification/rollback, Vulkan kernels и remote GGUF metadata. Полные веса не скачивались.

## Verified architecture and tokenizer facts

RadixArk DFlash2: hidden2048, 5 sliding-attention layers, window2048, heads16/KV2/head dim128, intermediate6144, block8, conv kernel2/group16, selector rank256/top-k16, target taps GGUF `[20,24,28,32,36]` after converter indexing. Draft has no token embedding or LM head tensors; upstream borrows both from target.

Tokenizer byte-level compatibility is now verified for the inspected artifacts: Q8_0 and Q4_K_M draft GGUFs have identical token/token-type/merge SHA256 digests, and Q8_0 matches the first shard of the Unsloth Qwen4-35B-A3B target GGUF. This proves metadata compatibility for those artifacts, not correctness of conversion for a future custom target. Existing conversion used a fragile `super(type(self), self).set_vocab()` patch for `tokenizer-compat`; upstream commenters report conversion failure/issue #33728. Final upstream diff deliberately removed conversion changes after review, so there is no reviewed conversion path in PR33695.

## Feature source and hidden taps

`llama_model_dflash2_default_layer_input` hardcodes `ATTN_MIX` only for target arch `QWEN4EXP` and type `35B_A3B`; otherwise default mean/head input is used. Runtime searches metadata key `dflash.target.feature_source` with values `attn_mix|mean`. However inspected remote Q4_K_M metadata instead contains legacy key `dflash.target_feature=hc_mixed`, while Q8_0 metadata has neither key. Therefore exact feature capture currently depends on hardcoded target type fallback, not draft-declared metadata. For a custom compressed GGUF whose type metadata changes, capture can silently become wrong. Smallest fix: write/read one explicit key and validate it against the training recipe before conversion/runtime.

## Exactness

Greedy match verification can preserve the deterministic target path even if the draft is quantized or wrong; errors reduce acceptance, not correctness, provided rollback is correct.

Probabilistic mode is **algebraically exact only under a narrower condition**: the verifier's `q` must be the same normalized conditional distribution actually used to sample each draft token. A top-k-only support is not by itself a violation: after softmax normalization across the retained top-k candidates, missing target mass is correctly emitted through the residual distribution. The upstream loop does softmax-normalize the retained lattice scores and appears to use that same vector for sampling and `q`. This is a positive source-level sign, not an end-to-end proof: float rounding, candidate ordering/ties, target temperature transforms, conditional-path bookkeeping and rollback still require integration tests. Reporting raw scores or an unnormalized subset would break exactness, as shown by the CPU tests.

## Rollback/state semantics

Qwen4 uses recurrent replay mode (`rs_replay`) rather than seven full GDN state snapshot planes. `n_rs_seq=draft.n_max` allocates bounded pending-token inputs. Rollback replays kept tokens in the next recurrent op. This avoids huge state copies, but rejected suffixes still create extra recurrent work. KV rollback removes rejected rows; draft KV/state cache must roll back in lockstep. This behavior is source-compatible but not end-to-end validated here.

## Backend support

No CUDA-specific DFlash2 operation was identified. Required ops exist in Vulkan source: `TOP_K`, quantized/nonquantized `GET_ROWS`, `CONCAT`, `PAD`, `MUL_MAT`, flash attention, and `GATED_DELTA_NET` replay. Vulkan GDN requires F32 and supports S_v=128. This is source compatibility only. RX570/Polaris device feature support, subgroup behavior, synchronization and performance remain **BLOCKED** without local measurement.

## Missing pieces / smallest implementation needed

1. Rebase/fix upstream PR conflicts and complete maintainer-requested separation without re-copying DSpark code.
2. Restore or separately implement a reviewed Qwen4 DFlash2 converter path, including tokenizer-compat handling.
3. Emit and consume explicit `dflash.target.feature_source`; reject unsupported/mismatched target capture instead of relying on target type.
4. Convert official draft to GGUF or use existing Q8_0/Q4_K_M artifacts; validate tensor inventory and tokenizer metadata.
5. Greedy equivalence integration test: same target, random/quantized drafts, output must equal target greedy baseline after rollback.
6. Probabilistic integration proof: verify bit-for-bit that sampler and verifier use the same normalized conditional top-k `q`, including temperature/tie handling and rollback. Until then exact claims are strongest for deterministic greedy.
7. RX570 Vulkan execution tests with device memory/fence/subgroup logging before any performance claim.
