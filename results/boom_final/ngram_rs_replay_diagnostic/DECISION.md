# NGRAM rs-replay diagnostic v1

## Статус

**INCONCLUSIVE как оптимизация, PASS как default-off exact diagnostic.** Patch не включать в canonical launch и не считать owner-shaped ускорением. В протестированных конфигурациях greedy token arrays bitwise identical, включая forced-reject и multi-slot rollback. Однако реальная экономика зависит от acceptance: на natural generated output acceptance был только `2/27` draft tokens (7.41%), а RS replay иногда увеличивает число последующих draft/verification проходов после rejection. Единственный явный выигрыш измерен на искусственно repetitive best-case output со 100% acceptance.

Это **не RX570 результат**: все прогоны на cloud NVIDIA T4 с Polaris-like Vulkan feature disables. Это также **не owner-shaped ub2 evidence**: v1 сознательно fail-closed требует `n_ubatch > n_rs_seq + 1`, поэтому depth8 тестировался на ub16.

## Гипотеза и формула

Для qwen4exp hybrid recurrent memory upstream ngram speculative decoding имеет `n_rs_seq=0`, поэтому любой positive draft rollback использует full speculative checkpoint. Целевая гипотеза: если draft depth `d` помещается в recurrent replay, заменить copy/restore checkpoint размером `C` на recompute/replay не более `d` pending tokens:

```text
checkpoint rollback cost ~= save(C) + load(C) + verification/replay control-flow cost
rs rollback cost       ~= recompute kept tokens through recurrent state replay
```

Где `C = 66,159,348 B` для ctx512/qwen4exp test shape. Экономия возможна только если acceptance достаточно высок и replay не увеличивает последующую verification work сильнее, чем устраняет copy. Измерения ниже показывают, что это не универсально.

## Patch

`ngram-rs-replay-diagnostic-v1.patch`

- sha256: `c2e21a8b269940817667a0185531b4c74ad1629472f8a9c4821cd16a9aea96b7`
- bytes: `9,895`
- additive files: `common/common.cpp`, `common/common.h`, `tools/server/server-context.cpp`
- default: OFF. `LLAMA_BOOM_SPEC_NGRAM_RS=1` включает ngram rollback depth; `LLAMA_BOOM_SPEC_NGRAM_RS=0` или отсутствие переменной не включает. `LLAMA_BOOM_SPEC_DIAG=1` включает counters/timing logs.
- нет изменений checkpoint/weights/model package.

Exact preimages, coordinator-verified rollup-v7 files:

| file | preimage sha256 | postimage sha256 |
|---|---|---|
| `common/common.cpp` | `7be4759f7687b19a0fa30aef45e6dc1528fb31d6961160046562c1af1ad5cb06` | `eee7307072aa01e4f1f9c2e3e4de4b9c947193608f7f723b36c2ac5cc3f73c28` |
| `common/common.h` | `8aa4024ab599c29ee4b0828f0ae58088dc489bb64bdb13ad0135c8689054dee5` | `81eaa29fe696afd61c22f31c59497b915223c573e086ed31e3f2fc367bc55e47` |
| `tools/server/server-context.cpp` | `deb0e27d14951df48c8e0f5aa522b3c57fcc8dc68cd732773014339f1f33cdce` | `1f11b46a664052ddffffb7271b1bb3105d37633ac0bbbf653fa015664c6d7ff3` |

Validation:

- `git apply --check` PASS, `git apply` PASS, postimage byte-identical tested files, `git apply --reverse --check` PASS, reverse PASS.
- Vulkan compile PASS: `cmake --build /home/ubuntu/llama-pr65-check/build-vulkan --target llama-server -j16`, rc0.
- valid smoke after final build PASS: ub16/b16/parallel1 depth8 started with `rs_replay=true`, 14 non-checkpoint rollbacks, zero checkpoints.
- default-off smoke PASS: `LLAMA_BOOM_SPEC_NGRAM_RS=0` keeps `n_rs_seq=0/rs_replay=false`, uses 7 checkpoint fallbacks for n16 forced reject, and returns the same token hash as final valid RS smoke (`4cbf13a2435335ec0def9e5a61ae8ef19f8971e5d6398cdd96ccb2b4e36c4339`).

Fail-closed exact errors:

```text
LLAMA_BOOM_SPEC_NGRAM_RS requires n_ubatch > n_rs_seq + 1 (n_ubatch = 8, n_rs_seq = 8)
LLAMA_BOOM_SPEC_NGRAM_RS requires n_batch >= n_seq_max*(n_rs_seq + 1) (n_batch = 16, n_seq_max = 2, n_rs_seq = 8)
```

Batch-capacity validation is intentionally conservative for the diagnostic. Equality relaxation (`LLAMA_BOOM_RS_ALLOW_EQUAL_UBATCH`) is **not** in this patch and must be a separate adversarial v2 series.

## Exact upstream behavior

В preimage `need_n_rs_seq()` учитывает только model-based `DRAFT_*` types и возвращает 0 для `NGRAM_*`. Runtime control подтверждает: ngram-cache depth8 startup даёт `n_rs_seq=0`, `rs_replay=false`, recurrent memory `63.09 MiB`; positive drafts создают full checkpoint. С `LLAMA_BOOM_SPEC_NGRAM_RS=1`: depth8 startup даёт `n_rs_seq=8`, `rs_replay=true`, recurrent memory `78.21 MiB`.

Depth selection использует actual max draft length по типу, не `draft.n_max`: simple/map variants `size_m`, ngram-mod `n_max`, ngram-cache fixed `8` in current implementation. qwen4exp использует shared recurrent replay path; kept pending inputs передаются в `ggml_gated_delta_net_ext` через pending tensors. MoE expert state does not participate in replay by construction.

## Memory/checkpoint cost

| quantity | measured |
|---|---:|
| full speculative checkpoint size | `66,159,348 B` = `63.094 MiB` |
| baseline recurrent memory | `63.09 MiB` |
| depth4 RS recurrent memory | `71.49 MiB` (+`8.40 MiB`/seq) |
| depth8 RS recurrent memory | `78.21 MiB` (+`15.12 MiB`/seq) |
| depth8 RS, parallel2 | `156.41 MiB` |
| steady checkpoint save | about `19.2-21.3 ms` per event; first save `73-105 ms` |
| checkpoint load | about `20.2-21.3 ms` per event; first load about `28 ms` |

## Correctness matrix

All exactness claims mean exact equality of returned greedy token arrays/hashes, not just text similarity.

| scenario | config | exact result |
|---|---|---|
| repetitive real output | no-spec vs checkpoint vs RS | PASS, all token arrays identical |
| forced all-reject ngram-cache depth8 | checkpoint vs RS | PASS, token arrays identical |
| forced all-reject ngram-simple depth4 | checkpoint vs RS | PASS, token arrays identical |
| natural generated output, code/math/RU | no-spec vs checkpoint vs RS | PASS, token arrays identical per prompt |
| multi-slot forced reject, parallel2, b32/ub16 | two concurrent slots | PASS, both slots same hash as single-slot forced-reject control |
| final valid smoke after final compile | RS depth8 | PASS startup/rollback behavior; smoke hash recorded |

Forced rejection used synthetic rates `0,...`; rejected draft tokens are never counted as output throughput.

## Speed/economics measurements, T4 diagnostic only

### Best-case repetitive output, ngram-cache depth8, ub16

Warm second repeat, 32 output tokens per request, acceptance `41/41` each repeat (`82/82` total):

| mode | warm decode tok/s |
|---|---:|
| no speculation | `16.183` |
| upstream checkpoint ngram | `17.709` |
| RS replay diagnostic | `19.270` |

This is a real generated repetitive-output measurement, but it is a best-case cache-friendly repetitive distribution and must not be generalized to normal text.

### Forced all-reject controls

| scenario | checkpoint tok/s | RS tok/s | note |
|---|---:|---:|---|
| ngram-cache depth8 | `0.995` | `3.231` | exact output, zero checkpoint events in RS, but draft_n differs `108` vs `212`; not a pure copy-cost comparison |
| ngram-simple depth4 | `2.704` | `2.410` | exact output; RS removes checkpoints but generates more drafts `114` vs `58` and is slower at zero acceptance |

At zero acceptance both modes are far below no-spec decode; speculation is economically harmful in this regime.

### Natural generated output, ngram-cache depth8, ub16, 3x64 tokens

Acceptance total `2/27` (7.41%). Decode tok/s:

| prompt | no-spec | checkpoint | RS |
|---|---:|---:|---:|
| code_python | `3.309` | `2.388` | `2.457` |
| math_explain | `2.587` | `2.496` | `2.485` |
| ru_explain | `3.799` | `3.751` | `3.782` |

Natural outputs were exact across all three modes. RS slightly improves over checkpoint where drafts occur, but does not beat no-spec broadly; low acceptance plus verification cost dominates. RU had no recorded drafts and is essentially unchanged.

### Multi-slot forced-reject, parallel2

With insufficient total batch (`b16/ub16`), two simultaneous depth8 verification groups require `2*(1+8)=18` tokens and the pre-existing server assert `batch must be large enough to hold the sampled and draft tokens` fired. This is a capacity hazard, not evidence of bitwise replay mismatch. The v1 patch now fails closed before startup for this configuration.

With adequate capacity (`b32/ub16`), two concurrent forced-reject requests completed exact: both token hashes `0221e7031ac0e431d17e02b7206d1a8f3f928bdeef4b3b12cc2d737c3e3d65ba`, zero checkpoint events, 30 non-checkpoint rollbacks per slot. Decode was slow (`~2.305 tok/s` per slot) because this is a synthetic all-reject multi-slot workload.

## Reproduction

Model:

```text
/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf
bytes 19,147,716,088
sha256 1eeb047f7adc29e99b0aa609996904bfe68800c837455e2fa9290c3f5c6e60e1
```

Harness files in `harness/`:

- `ngram_rs_matrix2.py` main single-slot matrix helper
- `ngram_forced_reject_matrix.py` forced-reject matrix
- `ngram_natural_matrix.py` natural generated-output matrix
- `ngram_multislot_rs_b32.py` adequate-capacity multi-slot probe
- `test_ngram_rs_validation.sh` fail-closed validation probe
- `test_final_rs_smoke.py` final valid smoke

Server shape used in the main matrix:

```text
-c 512 -b 16 -ub 16 -ngl all -t 4 --parallel 1 --cont-batching --lazy-mode on \
--load-mode dio -cmoe --moe-cache-mib 1024 --moe-cache-cpu-share 0.0 \
--fit off --reasoning off --ctx-checkpoints 0 -v
```

Vulkan diagnostic environment:

```text
GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1
GGML_VK_DISABLE_COOPMAT=1
GGML_VK_DISABLE_COOPMAT2=1
GGML_VK_DISABLE_BFLOAT16=1
GGML_VK_DISABLE_F16=1
LLAMA_SERVER_SPEC_ADAPTIVE=0
LLAMA_BOOM_SPEC_DIAG=1
LLAMA_BOOM_SPEC_NGRAM_RS=1   # only in RS arm
```

Raw JSON rows are in `results/*.json`; selected verbose server logs are in `results/selected_server_logs.tar.gz`.

Resource sample for the final forced-reject depth8 smoke run (`results/final_valid_rs_smoke_resources.json`, startup+decode+teardown on T4): peak GPU util `89%`, peak GPU memory `3064 MiB`, mean CPU `33.0%` of one logical core, peak CPU `119.9%` of one logical core. This is only a cloud diagnostic sample and not target-hardware utilization.

## Limitations / non-claims

1. No RX570, Windows, owner-PC, or target-hardware performance claim.
2. No canonical launch change; flags are default-off diagnostics.
3. Not owner-shaped ub2. Strict v1 validation rejects positive rollback depth at ub2. Equality relaxation is a separate future adversarial patch series.
4. Natural sample is small: three prompts, 64 output tokens, one repetition. It is sufficient as a caution, not a broad corpus measurement.
5. `draft_n` differs between checkpoint and RS after rejection because checkpoint replay uses `spec_is_replay` control flow. Therefore forced-reject speed ratios are not pure memory-copy measurements.
6. Batch-capacity check `n_batch >= n_seq_max*(n_rs_seq+1)` is conservative and may reject staggered feasible multi-slot schedules; this is deliberate fail-closed behavior for v1.
7. ngram-cache depth `8` matches the current implementation contract; if ngram-cache depth becomes configurable, depth calculation must be re-audited.
8. Sampling/distribution preservation was not tested; all correctness rows are greedy `temperature=0`, `top_k=1`, fixed seed.
9. No claim that ngram speculation is generally beneficial. Current evidence supports only an exact diagnostic and a narrow repetitive-text upside.

## Next bounded steps

1. Do not enable v1 in canonical production.
2. If owner-shaped ub2 is pursued, implement `LLAMA_BOOM_RS_ALLOW_EQUAL_UBATCH` as separate default-off v2 and run T1-T7 adversarial bitwise/termination/degeneration evidence; use actual depth1 only for ub2.
3. If economics are pursued, measure acceptance on a larger real generated corpus before investing in deeper ngrams; current natural acceptance is too low.
4. Independently continue expert-byte reduction/cache layout work; natural decode remains dominated by expert streaming rather than checkpoint copies.
