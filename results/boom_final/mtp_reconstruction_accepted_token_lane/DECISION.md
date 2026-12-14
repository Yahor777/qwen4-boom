# MTP reconstruction / accepted-token economics provenance

Status: **EXPERIMENT COMPLETE; exactness PASS; accepted-token economics FAIL/negative for rv64 external MTP under bounded streaming Vulkan T4; diagnostic-only; no canonical integration**.

## Короткий вывод

Bit-exact reconstruction integrated GGUF `d3cc7a681c7bb05d9ea1d1b9c334fd0ec8a9e5d0908e6f919e56bb52200d1acc` из текущих локальных inputs **не практичен и не доказан deterministic**. Это не означает, что MTP lane была априори закрыта: external sparse sidecar MTP был минимальным reconstructible путём и теперь измерен. Результат ниже отрицательный по accepted-token economics в cache1024 streaming shape, несмотря на PASS greedy exactness.

## Новый streaming external-MTP результат

Первичный bounded probe выполнен на deterministic rv64-europlus draft `83845ca1760d14ee8e32fa7e12fabc40d99d6168b5281351c595b255382137d1` against q3d6 finalcandidate. Результат **не является RX570 evidence**: это Linux/T4/Vulkan diagnostic с Polaris-like disables, direct-I/O, streamed experts, cache1024 MiB, batch8/ubatch8, greedy `top_k=1` и exact Vulkan controls.

### Exactness

PASS: для nmax1 и nmax2 все 4/4 prompt cases совпали по полному greedy token array с no-spec; repeat arms тоже совпали. Rejected draft tokens нигде не counted as output. Это greedy token-array exactness under batch-invariant diagnostic controls, не sampling-distribution proof и не полный logits-bitwise proof по всем длинам.

Raw JSON: `rv64europlus_streaming_probe/streaming_external_mtp_probe.json` sha256 `47272a5efb48cccb4aeda2c7cfd566e8620d8e3f14f147e0c8431d2d3a32e2ad`; summary sha256 `ac85c135c643bf80fc5a75e6656fed4be3ab5a92a1b10ee2bd67bf176362e46a`; distilled byte ledger `streaming_external_mtp_byte_ledger.json` sha256 `a633901c856285d3a02767654c640a2aaa38ef2067b435d9e73132733c173b12`. Per-arm `*.ledger.json` files are startup loader ledgers only and are overwritten by the later draft load; they are not decode byte evidence. Use the distilled byte ledger and request-level process/disk counters instead.

### Accepted-output economics

| arm | accepted decode tok/s server-weighted | speedup vs no-spec | process read bytes/output | bytes ratio | target scan reduction | draft acceptance | max GPU MiB | final VmHWM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| no-spec | 3.247 | 1.000 | 213.4 MB | 1.000 | 0.0% | - | 3033 | 1,487,126,528 B |
| nmax1 | 2.956 | 0.910 | 241.7 MB | 1.132 | 35.8% | 62.6% | 3361 | 1,826,525,184 B |
| nmax2 | 2.659 | 0.819 | 266.2 MB | 1.247 | 46.8% | 52.2% | 3362 | 1,883,078,656 B |

Repeat controls were stable: nmax1 repeat `0.892x`, nmax2 repeat `0.805x` server decode vs matching no-spec repeat; end-to-end repeat/first ratios were within `1.7%` for no-spec and `0.2%` for nmax1/nmax2. Thus the negative sign is not one-run noise.

Critical measured mechanism: target scans are fewer, but each multi-position verification scan reads more streamed expert bytes. The simplest explanation consistent with hit/miss and traffic data is that the union of experts across draft positions has limited overlap at cache1024; this is an inference from measured traffic, not a direct expert-by-expert proof:

| arm | outputs/target decode batch | implied process-read MB per target scan |
|---|---:|---:|
| no-spec | 0.955 | 203.9 |
| nmax1 | 1.488 | 359.8 |
| nmax2 | 1.794 | 477.6 |

Wall-time read throughput was `530/554/564 MB/s` for no-spec/nmax1/nmax2, so the workload is already streaming-I/O saturated on this host. Increasing bytes per accepted output directly decreases accepted-output speed. The analytical fixed-scan-cost MTP traffic model is therefore not valid for this cache1024 streaming MoE shape.

Even a perfect nmax2 draft with mean len 3 would have a rough upper bound of `477.6/3 = 159.2 MB/output` before draft overhead, only about 25% below the measured no-spec `213.4 MB/output`; real rv64 acceptance gives worse, not better, bytes/output. This bound is specific to cache1024 and measured expert routing/cache behavior, not a universal impossibility proof.

### Default-kernel sensitivity and exact controls

A smaller math+code n32 sensitivity without exact Vulkan controls also was negative: nmax2 server decode speedup `0.840x`, process/disk bytes per output `1.190x`, target scan reduction `46.4%`. Process read bytes and disk-sector bytes matched exactly in that run. Therefore exact batch-invariant controls are not the cause of the negative economics.

However the default-kernel sensitivity failed exact token equality on math (`false,true`): greedy paths diverge when batch composition changes. It is useful as cost sensitivity only, not exact-output evidence. Exact controls remain required for correctness claims.

Raw default sensitivity JSON sha256 `2d056105cee6ae3c189836eb9ca717adb86383793306be06ab3a3593feb8f56a`; summary sha256 `72cbd7215f1fe8d86be01a4f0ebc7162e8f384a7ce17fbb6fffebd942414b31d`.

### Instrumentation caveat

`LLAMA_BOOM_EXPERT_STREAM_STATS_JSON` enables byte-by-byte FNV hashing of every streamed upload and perturbs timing severely. The instrumented exact-pair run is used only for hit/miss/logical-byte corroboration, not for speed:

- no-spec: `14,049` small-ubatch hits, `12,332` misses, `16.669 GB` logical stream bytes;
- nmax2: `11,657` hits, `15,258` misses, `20.624 GB` logical stream bytes.

This independently supports the same mechanism: MTP lowers hit count/hit rate and increases unique expert traffic. Timing files from stat-instrumented runs must not be used as production-cost evidence. Distilled evidence: `expert_stream_stats_corroboration.json` sha256 `9a6c4d28820aaf9ed9b550f940428003b9f356ae552dfa7c9a0ba250d39810d7`.

### Memory/package implications

rv64 external sidecar fits the decimal 20GB package cap with q3d6+mmproj (`19,920,186,176` bytes, headroom `79,813,824`). Raw GPU samples are systemwide and include about `213 MiB` idle host memory: total max moves from `3033 MiB` no-spec to `3361-3362 MiB` with draft. A direct process-attributed nmax2 sample was `3148 MiB` (same estimate after subtracting idle memory), so the draft configuration exceeds the strict binary `3 GiB = 3072 MiB` process VRAM gate by about `76-77 MiB`; no-spec process estimate is about `2820 MiB` and fits. RAM stayed below `2 GiB` in this diagnostic (`VmHWM` up to `1.883 GB`), but this is not owner-hardware proof.

Full-vocab sensitivity was deprioritized because rv64 already reached 75.7% draft acceptance / mean len 2.47 on the code case yet still did not improve accepted-output speed or bytes. The dominant blocker appears to be target-side multi-position expert-union traffic, not reduced vocabulary alone. The full-vocab artifact was used for injection-layout dry-run validation only.

### Decision update

**FAIL economics for rv64 external sidecar MTP in this bounded streaming MoE shape.** Do not canonically integrate external MTP and do not use these T4 numbers as RX570 proof. Integrated MTP remains untested numerically here, but integration can only reduce draft-resident cost; it does not by itself remove the target-side verification expert-union traffic that dominates this negative result. Any future MTP lane must first demonstrate sublinear expert-byte scaling for multi-position verification or a cache policy that preserves hits under strict memory caps.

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

### Historical package ledgers (pre-reconstruction estimates)

Эти строки используют старые recorded deleted-artifact sizes и сохранены для provenance; фактические deterministic draft ledgers ниже имеют приоритет. Все значения включают mmproj `614,194,528` bytes и сравниваются с decimal cap `20,000,000,000` bytes.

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
- integrated-style injection потенциально экономит memory/package duplication; inverse GGUF surgery tool теперь реализован и structurally dry-run validated, но numerical/runtime validation отсутствует;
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

For external reduced-vocab draft in streaming mode an additional default-off runtime compatibility patch was required: `results/boom_final/mtp_external_streaming_runtime_fix/llama-spec-draft-resident-streamfix-v1.patch` sha256 `53bdc6ebe6a01f4c85c6e9b92935f031c9c34aff236a2c029fa4db7d49c5aa7c` (`LLAMA_BOOM_SPEC_DISABLE_DRAFT_EXPERT_STREAM=1`). Without it process-wide streaming env made the zero-MoE-cache draft context fail closed. For integrated-style injection, inverse GGUF surgery now exists as `runtime/boom_final/tools/inject_nextn_gguf.py`, but only structural/dry-run validation is complete; no real 19GB artifact or runtime numerical validation was written.

## Original minimum bounded experiment design (now executed)

Executable harness current sha256 `6081072283c49b8efcad7aa91000d9fdb3cb530669fed232e43255f569612745`; the original full matrix was launched from the immediately preceding pre-instrumentation revision, with identical server shape/arms. Later instrumentation additions are optional and default off because stats hashing perturbs timing.

Recommended first configuration after coordinator supplies deterministic draft:

- target: `/home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf`, sha256 `803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2`;
- first draft actually used: deterministic rv64europlus q2K/outIQ1/embq2K sha256 `83845ca1760d14ee8e32fa7e12fabc40d99d6168b5281351c595b255382137d1`, bytes `510,283,552`;
- arms in alternating order: no-spec, nmax1, nmax2, nmax2 repeat, nmax1 repeat, no-spec repeat;
- prompts: math/code/Russian/English;
- shape: Vulkan T4 Polaris-like disables, direct-I/O, streamed experts, cache `1024 MiB`, CPU-share `0.0`, batch8/ubatch8, ctx1024, greedy `top_k=1`;
- exact controls: v11 batch-invariant Vulkan env above;
- measurements: exact token-array equality vs no-spec, accepted output tokens/s only, process read bytes per accepted output, target decode batches/scans, draft tokens and accepted draft tokens, TTFT/end-to-end/decode timings, memory and GPU samples.

Abort condition: if exact token arrays mismatch, record exactness failure and make no speed claim. Rejected drafts are never counted as output.


## Deterministic draft artifacts received after initial provenance assessment

Coordinator supplied new deterministic artifacts; this worker verified sha256/size locally and did not duplicate reconstruction:

| artifact | bytes | package with q3d6+mmproj | headroom |
|---|---:|---:|---:|
| rv64-europlus `83845ca1...` | 510,283,552 | 19,920,186,176 | 79,813,824 |
| full-vocab `0aeda032...` | 582,872,832 | 19,992,775,456 | 7,224,544 |
| integrated-style q2K injection dry-run | 19,101,442,560 model | 19,715,637,088 | 284,362,912 |

Structural validation: both drafts have exactly 29 fused `blk.40` tensors / `305,732,608` payload bytes; rv64 has reduced output `[2048,65536]` IQ1_S plus `d2t` I64 len65536; full has no d2t. These are new deterministic artifacts, not bit-exact reproductions of deleted historical drafts; surrogate imatrix sha256 `28ee85f523b22d0f5691bafe12b96289ee4f73cf36b19af1dad5c9a2eb719182`.

## Final decision

**Integrated d3cc reconstruction remains blocked as deterministic provenance. External rv64 sidecar exactness PASS, but accepted-token economics FAIL in the bounded cache1024 streaming MoE measurement.** Therefore there is no current justification for canonical external-MTP integration or for spending immediate effort writing a real integrated 19GB artifact as a speed lane. Integrated-style injection dry-run evidence remains useful package/layout validation, but numerical/runtime validation is deferred unless a future mechanism first solves multi-position expert-union byte amplification under strict memory caps.

No owner PC, no canonical integration, no RX570 claim, no paid resources.
