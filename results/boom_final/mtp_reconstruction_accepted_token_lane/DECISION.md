# MTP reconstruction / accepted-token economics provenance

Status: **PROVENANCE ASSESSMENT COMPLETE; experiment not run; diagnostic-only; no canonical integration**.

## Короткий вывод

Bit-exact reconstruction integrated GGUF `d3cc7a681c7bb05d9ea1d1b9c334fd0ec8a9e5d0908e6f919e56bb52200d1acc` из текущих локальных inputs **не практичен и не доказан deterministic**. Это не означает, что MTP lane закрыт: более полезный минимальный путь — external sparse sidecar MTP, который требует только `3,751,486,976` байт исходных tensor payload из shards 31/32/33 и уже имеет measured exactness evidence в PR65.

## Что подтверждено для integrated artifact

Из `integrated_quant_manifest.json` в историческом commit `b42385d`:

- artifact: `Qwen4-Boom-fused-q3kexperts-denseq6-attnqkvq3-pleq1-bfimatrix-integrated.gguf`;
- size `19,089,154,560` bytes;
- sha256 `d3cc7a681c7bb05d9ea1d1b9c334fd0ec8a9e5d0908e6f919e56bb52200d1acc`;
- recipe: `runtime/boom_final/quant_recipes/qwen4boom_fused_q3kexperts_denseq6_attnqkvq3_pleq1.txt`, sha256 `71f7a8a3c08f6b53da098bdeeea9022cac70ad1b97c89b663b5aa5d090f7805a`;
- package с mmproj: `19,703,349,088` bytes, headroom до `20e9`: `296,650,912` bytes;
- measured quality: heldout PPL `5.9754`, paired teacher KLD `0.221005`;
- MTP NextN resident tensors в active-byte ledger: `393,714,688` bytes.

Важно: recipe `..._mtpq2.txt` **не является provenance** для sha `d3cc`; из-за unanchored regex blk40 routed experts в фактическом integrated artifact вероятно наследуют generic q3_K.

## Почему exact reconstruction заблокирован

Для bit-exact воспроизведения не хватает критических inputs:

1. Сам integrated GGUF отсутствует локально.
2. Исходный fused BF16 GGUF/checkpoint conversion artifact отсутствует локально.
3. BF16 teacher imatrix отсутствует локально; записаны только sha256 `11b4fb9c67b2a447f46c08f0b68a07fff084781d8b0d061f8da9646ec60a6723` и size `221,626,848` bytes.
4. Полная точная команда conversion/quantize, binary hash, threading/environment и порядок операций не записаны достаточно полно для deterministic replay.
5. Полный HF download был бы duplicate giant download, запрещённый mission constraints. Sparse extraction покрывает только MTP tensors, не trunk.

Поэтому bit-exact reconstruction sha `d3cc` фиксируется как **blocked/impractical**, а не как PASS/FAIL качества самой идеи.

## External sparse sidecar path

Coordinator подтвердил важный reconstruction fact:

- нужны только 33 tensors: 31 `mtp.*`, `model.language_model.embed_tokens.weight`, `lm_head.weight`;
- exact source byte payload `3,751,486,976` bytes:
  - shard31 `1,632,632,832`;
  - shard32 `2,091,520,000`;
  - shard33 `27,334,144`;
- converter поддерживает `--mtp`; для fused production-shaped layout требуется также `--fuse-gate-up-exps` (или эквивалентный explicit fused artifact);
- quantize поддерживает `--tensor-type-file` с `qwen4boom_mtpdraft_q2k_outiq1_embq2k.txt`.

Coordinator уже validating/building deterministic extraction locally, поэтому этот worker сознательно не дублировал download/conversion.

### Package ledgers

Все значения включают mmproj `614,194,528` bytes и сравниваются с decimal cap `20,000,000,000` bytes.

| candidate | total bytes | headroom |
|---|---:|---:|
| q3d6 finalcandidate + rv32k sidecar | 19,913,018,368 | 86,981,632 |
| q3d6 finalcandidate + rv64/europlus sidecar | 19,926,387,680 | 73,612,320 |
| q3d6 finalcandidate + rv128ml sidecar | 19,953,126,368 | 46,873,632 |
| q3d6 finalcandidate + full-vocab outIQ1 draft | 19,998,976,960 | 1,023,040 |
| q3d6 finalcandidate + integrated-style MTP resident estimate | 19,803,617,312 | 196,382,688 |
| hybrid fallback + rv64/europlus sidecar | 20,278,395,672 | -278,395,672 |
| hybrid fallback + integrated-style MTP resident estimate | 20,155,625,304 | -155,625,304 |

Интерпретация:

- current hybrid fallback нельзя просто расширить MTP в пределах 20GB без дополнительной byte reduction;
- q3d6 finalcandidate является правильной target base для первого diagnostic потому что оставляет package headroom и уже есть локально;
- integrated-style injection потенциально экономит memory/package duplication, но inverse GGUF surgery tool ещё не существует;
- external sidecar проще восстановить и измерить первым, хотя он хуже по memory attribution.

## Существующая exactness/economics evidence

PR65 commit `26f5e853db79388d8cafc7ad225857c9cc5e92cb` содержит bounded small-CPU exactfull evidence:

- integrated full-vocab MTP: exact token/content `3/3` для nmax1 и nmax2;
- external rv32/rv64/rv64europlus MTP: тоже exact token/content `3/3` в bounded exactfull CPU controls;
- exactness требовала selective CPU kernel controls (`GGML_CPU_REPACK_BATCH_INVARIANT` plus tiled/split/llamafile disables);
- measured cloud CPU speed был approximately break-even/noisy; Russian prompt consistently slower despite scan amortization;
- это не Vulkan streaming evidence и не RX570 evidence.

Prior scan amortization measured on integrated artifact:

- nmax1: `1.828571` output tokens/target scan;
- nmax2: `2.370370`;
- nmax3: `2.56`;
- nmax5: `2.844444`.

Joint split-head analytical model:

- nmax2 estimate `1,353,547,450` logical active bytes/output, `-38.75%` vs no-MTP normal;
- nmax3 estimate `1,361,563,626`, `-38.39%`;
- это analytical model only. Даже naive cache sensitivity остаётся примерно `19-41 MB/token` для cache4/5 scenarios, выше provisional `14 MB/accepted output` strict SSD budget. MTP не закрывает SSD gate сам по себе.

## Runtime patch delta against rollup v9

Already present in rollup v9 / pinned base:

- split-head `output_hi/output_lo` runtime path;
- MoE streaming/I-O pipeline/QD2;
- qwen4exp MTP semantics including upstream `eh_proj` one-matmul and full-width `hnorm` behavior;
- reduced-vocab `d2t` support.

Still required for exact Vulkan diagnostic:

- `runtime/boom_final/patches/llama-pr65-compat-vulkan-batchinvariance-v11.patch`, sha256 `a662a359a481cf77281957d786d74c43d5fed10128c7a47a1b7ae2a25f7facca`;
- default OFF/diagnostic-only;
- env controls: `GGML_VK_BATCH_INVARIANT_MM=1`, `GGML_VK_FORCE_MUL_MAT_VEC_ID=1`, `GGML_VK_FA_FIXED_SPLIT_K=4`.

No extra runtime patch is expected for a basic external reduced-vocab draft if the coordinator extraction matches the prior GGUF format. For integrated-style injection, an inverse GGUF surgery tool is missing: existing `strip_nextn_gguf.py` only removes blk.40 tensors and rewrites metadata; it does not append them.

## Minimum bounded experiment design

Executable harness prepared: `run_streaming_external_mtp_probe.py` sha256 `82d2a1bb6d678636e311ae77ebe99c6d61e8475d501624e1e71864724f3e14b4`.

Recommended first configuration after coordinator supplies deterministic draft:

- target: `/home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf`, sha256 `803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2`;
- first draft: rv64europlus q2K/outIQ1/embq2K, prior evidence sha256 `c499a3730eda109ecbb5a72bebf6af00dd531cd4921e682ea6e9d950516f22e9`, bytes `516,485,056`;
- arms in alternating order: no-spec, nmax1, nmax2, nmax2 repeat, nmax1 repeat, no-spec repeat;
- prompts: math/code/Russian/English;
- shape: Vulkan T4 Polaris-like disables, direct-I/O, streamed experts, cache `1024 MiB`, CPU-share `0.0`, batch8/ubatch8, ctx1024, greedy `top_k=1`;
- exact controls: v11 batch-invariant Vulkan env above;
- measurements: exact token-array equality vs no-spec, accepted output tokens/s only, process read bytes per accepted output, target decode batches/scans, draft tokens and accepted draft tokens, TTFT/end-to-end/decode timings, memory and GPU samples.

Abort condition: if exact token arrays mismatch, record exactness failure and make no speed claim. Rejected drafts are never counted as output.

## Decision

**Proceed with external-sidecar measurement, not integrated d3cc reconstruction.** Integrated reconstruction is blocked as a deterministic provenance task. The smallest credible next experiment is the prepared streaming-like external-MTP probe against q3d6 finalcandidate once coordinator supplies the sparse deterministic draft artifact. Integrated-style tensor injection remains a possible second-step package/memory optimization, but requires a new inverse GGUF surgery tool and exact validation.

No owner PC, no canonical integration, no RX570 claim, no paid resources.
