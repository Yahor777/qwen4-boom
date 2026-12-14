# Qwen4-Boom — финальный overnight отчёт

Сформировано координатором `devin-b65086b29bd3431281d9f0fe5306f031`, интеграция: [PR #65](https://github.com/Yahor777/qwen4-boom/pull/65).  
Время последнего обновления этого файла: 2026-12-13 06:55 UTC.

## Итоговое решение

**NO_RELEASE_GO.**

Полный strict-профиль одновременно не пройден. Ниже нет сборки PASS из разных конфигураций: для каждого gate указано, что измерено на одном и том же fallback artifact либо что доказано независимым ресурсным/quality ограничением. Рабочий fallback существует и сохранён, но это **не final acceptance**.

## Канонический runnable fallback

Release `boom-final-20261212-c`:

- language GGUF: `Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf`
  - bytes: `19,147,716,088`
  - sha256: `1eeb047f7adc29e99b0aa609996904bfe68800c837455e2fa9290c3f5c6e60e1`
- vision mmproj: `mmproj-Qwen4-35B-A3B-Q8_0.gguf`
  - bytes: `614,194,528`
  - sha256: `c9fef59704ee06d4dfdc462515f7553377c2e49a8ff771b0a6f5d63d3b6ffb21`
- complete package: `19,761,910,616 B`, headroom до 20 GB gate: `238,089,384 B`
- patched runtime full patch sha256: `783f5c1c6b755c6f8a3ccdfeb07497c02d198091ee2f260934b8173b9f851e71`
- incremental packed-runtime patch sha256: `61a21c15081c4dfae9325c6cf2093ffca19c36e83bf879b8fa39e3385b6127eb`

Windows/RX570 guarded fallback:

```powershell
.\download.ps1
.\build.ps1
.\start.ps1
```

`start.ps1` теперь по умолчанию использует `-ctk q8_0 -ctv f16`: это conservative memory/uncertain-quality-risk tradeoff с measured memory reduction и rollback-safe synthetic probes, но **не production-lossless** и не strict pass. Binaries на owner machine должны быть пересобраны через `build.ps1`; старые binaries считаются stale относительно final patch.

## Acceptance gates

| Gate | Итог | Точное measured/proof состояние |
|---|---|---|
| model identity | **PASS для fallback** | Artifact является производной Qwen4-35B-A3B; это не компенсирует остальные FAIL |
| package bytes | **PASS только по байтам** | `19,761,910,616 / 20,000,000,000 B` |
| offline | **PASS/частично** | Release assets и hashes проверены; offline model package существует. Runtime provisioning воспроизводим через patch/build, но не является независимым binary release |
| speed, single request | **FAIL measured** | RX570 streamed warm: `2.22–2.34 accepted tok/s`; старый unsafe/hybrid smoke около `4.3 tok/s`; требуется `100 tok/s` single request. Даже best cloud T4 diagnostic `44.3 tok/s` был вне target/resource legal |
| physical SSD | **FAIL measured/proof-level** | measured RX570 streamed request читал `6.844 GB` за 32 tokens; conditional floor именно для all-320 full routed expert reads/token даже при ideal `1 bit/weight`: `125.83 MB/token`, т.е. `125.83x` strict `1 MB/accepted token` при 100 tok/s. Это topology wall для full-expert streaming, **не** universal information-theoretic lower bound для shared/cached/compressed/retrained expert functions. Текущий fallback logical active weights: `2.209 GB/token` |
| RAM | **FAIL для strict context/concurrency** | allocation-time logical persistent state `1x128K`: `3023.4 MiB` (`~3.170 GB` decimal) до весов/runtime. Correction: это allocation на tiny prompt, не populated-target resident measurement; logical allocated, resident/file-backed RAM и GPU/host placement различны. Если 128K total context cells shared across 10 slots, projection с fixed recurrent state `3591.2 MiB`; если strict требует ten independent populated 128K windows, `30234.0 MiB`; `1M` total cells shared across 10 slots `24313.4 MiB`. Short 32-token streamed diagnostic был `693.1 MiB` resident, но это не final workload |
| VRAM | **UNVERIFIED/likely FAIL** | short streamed nominal device ledger `2.731 GiB` уже почти у лимита 3 GiB до complete driver/context/concurrency attribution; long context/concurrency закрываются memory arithmetic |
| CPU physical cores | **PARTIAL/UNVERIFIED** | topology подтверждена: logical 0–3 = два physical cores с SMT; strict enforcement на final artifact не является полным acceptance proof |
| 128K–1M context | **FAIL** | exact persistent state несовместим с RAM/VRAM; packed QSA уменьшает transient compute memory, но persistent KV/indexer/SSM не уменьшает. Compressed retrieval measured approximate on diffuse attention, не BF16-equivalent |
| 10 active concurrent | **FAIL** | previous parallel10 short sentinel: aggregate `2.74875 accepted tok/s`, peak RSS `12.503 GB` всего при ctx2048/slot; logical allocated state составляет `3591.2 MiB` для 128K total cells shared by 10 slots или `30234.0 MiB` для ten independent 128K windows; populated residency/placement unverified |
| quality vs BF16 | **FAIL measured + independently replicated** | original paired hybrid teacher KLD `0.21778`; independent replication надо читать раздельно: 4doc active hybrid mean KLD `0.2533` vs UD-Q3 `0.0586`, full6 `0.2013` vs `0.0513`. UD-Q3 около `30.87 GB`, поэтому это same-runtime/docs control, но **не** same-size control; absolute harmful-quality uncertainty remains, а noninferiority не established |
| vision | **SMOKE PASS, quality UNVERIFIED** | controlled synthetic smoke `6/6` PASS; широкого vision benchmark и BF16-teacher comparison нет; strict-resource vision run нет |
| MTP/rollback interface | **PARTIAL POSITIVE, not speed proof** | within-last-ubatch rollback/redecode bitwise exact dense/packed/F32/Q4/q8-cache probes; cross-ubatch fail-closed. MTP требует `n_ubatch >= draft_len+1`; acceptance/speed benefit на target не доказан |

## Что доказано за overnight интеграцию

### Runtime/state

1. Текущий qwen4exp integration runtime исполняет trunk layers 0–39 с indexer/QSA/hyperconnections/PLE/SSM/experts. Старый reduced-forward caveat относится к version-pinned measurement runtime; absent/unexecuted в fallback остаётся только blk.40/MTP.
2. Packed QSA exact в пределах top-k coverage, но persistent memory не уменьшает. CPU speed packed не является positive.
3. q8_0 K-only cache:
   - synthetic probe: near-lossless, flat scaling, rollback bitwise-exact;
   - measured populated 32K RSS delta в small-scale synthetic probe: `48.4 MB f16/f16 -> 35.8 MB q8 K-only` (`-26%`);
   - production full-trunk deterministic control показал, что synthetic near-lossless нельзя переносить на production: same-binary f16 rerun bitwise/distribution control имеет KLD ровно `0`. Первый ctx2048 chunk давал q8K/f16V mean KLD `0.03254`, q8K+q8V `0.03553`, q4K+q4V `0.04243`; более сильный paired 3-chunk followup (`CACHE3C_RANKING_SCREEN.json`) даёт q8K/f16V overall mean KLD `0.02788` (chunk means `0.03290/0.04018/0.01056`) и q8KV `0.02836`. Cache quantization — не production-lossless и потому memory/uncertain-quality-risk tradeoff, не validated quality-neutral improvement;
   - PPL smoke на том же corpus не различает эффект из-за noise/stderr: f16 `3.9651`, q8K/f16V `3.9513`, q8K+q8V `4.0130`, q4K+q4V `3.9560`; поэтому PPL не используется как quality ranking;
   - q4 cache дополнительно имеет approximate pooled-indexer recall только `0.906` против `0.995` у q8, то есть q4 sparse-attention frontier теряет качество сразу в двух местах;
   - recurrent SSM state остаётся F32 и не контролируется cache type: точный architecture floor около `63.1 MiB` recurrent state на sequence (`~630.9 MiB` уже для 10 concurrent) до weights/runtime/vision, даже если attention/indexer cache сжать идеально. Даже hypothetical resident q4/iq4 attention K+V остаётся около `0.70 GiB` на одну 128K sequence или `7.0 GiB` для 10 sequences до indexer/weights/runtime; cache quantization alone не закрывает memory gate.
4. Broader cache-type screen (`CACHE_COMPRESSION_SCREEN.json`) измерил q4_0/q4_1/iq4_nl/q5_0/q8_0 и asymmetric K/V combinations. Robust вывод — nonzero distribution change, а не ranking или calibrated quality harm: quantized cache отличается от same-binary f16 уже при ctx2048. Fresh canonical-runtime validation (`CANONICAL_CACHE_RUNTIME_VALIDATION.json`) подтверждает это на точном pinned+patch runtime: independent f16 reruns bitwise-identical, q8K/f16V mean KLD `0.02650`, q8KV `0.02549`. При этом legacy-vs-canonical f16 control тоже даёт mean KLD `0.02912` — implementation/build variation того же порядка. Поэтому KLD falsifies losslessness и требует conservative treatment, но не является калиброванным доказательством размера harmful quality loss. В paired 3-chunk followup q5KV имеет лучший aggregate PPL (`4.2607` против `4.2801/4.2859` у q8 variants), но худший overall mean KLD `0.03276`; против q8K/f16V q5 хуже во всех трёх chunks, а против q8KV один chunk чуть лучше. Поэтому q5_0 (`704 B` против `1088 B` q8 или `1568 B` q8K/f16V per position-layer-pair) не является validated improvement и не основание менять `start.ps1`; q8KV против q8K/f16V тоже остаётся unresolved.
5. Devin3 подтвердил implementation boundary: attention K и indexer raw/pool keys в pinned runtime жёстко используют один `type_k`; отдельного `type_k` для indexer нет. Значит любой q4/q5 attention-K saving в sparse mode неизбежно квантует indexer state и добавляет retrieval misranking. Разделение типов — bounded localized refactor, но не overnight fallback.
6. Minimal fallback CLI addition остаётся консервативным: `-ctk q8_0`; V остаётся `f16`. Для qwen4exp asymmetric K/V restriction не применяется, production key/value length `256` divisible by q8 block `32`. Это memory/uncertain-quality-risk tradeoff, не lossless improvement.
7. Fresh-clone reproducibility canonical patch проверена (`patch_reproducibility_b65086/PATCH_REPRODUCIBILITY_VERIFY.json`): pinned commit + exact patch `783f5c1c…` применяется чисто, production tools/QSA tests компилируются CPU/AVX2, production artifact делает 8-token smoke. Release manifest hash совпадает с `download.ps1`, все 14 asset URLs отвечают HTTP 200, local model/mmproj hashes совпадают с manifest, guard/attribution unit suite `30 passed` (`RELEASE_DOWNLOAD_VERIFY.json`). Важно: shared dirty `repos/llama.cpp` не является canonical source; source of truth — pinned commit + patch. Это не Windows/RX570/quality proof. `.gitattributes` теперь фиксирует LF для `*.patch`, чтобы exact patch hash не зависел от Windows autocrlf.
8. Devin4 runtime/speed handoff интегрирован как diagnostic evidence (`pr65_runtime_integration_20261212/accelerator_runtime_handoff.json`). v10: CPU reference-compatible batch-invariance bounded PASS; Vulkan fixed-MM + fixed FA split-K=4 даёт bitwise ub8-vs-ub32 PASS для bounded long136 и EN/code/RU/math на non-target T4; tiny ub1-vs-ub4 incremental/prefill остаётся FAIL. v11 supersedes v10 для numerical debugging: backend-internal tiny forced logits bitwise PASS across ubatch1/2/4/8/16/32, bounded fixed-seed sampling/incremental/rollback controls PASS, но cross-backend exact CPU reference остаётся FAIL (`[20,271,40,2688]` CPU против `[20,271,17,10]` Vulkan). Ordered T4 v11 probes показывают TTFT/prefill mean `31.595s -> 23.226s` (`1.360x`) при identical output hashes, но decode improvement unreliable и storage-attributed decode bytes выросли на `0.437%`; это не RX570 evidence и не strict improvement. Worker v10/v11 original patches не strict-apply к PR65 canonical tree из-за whitespace-only context mismatch; созданы compat patches, apply/reverse roundtrip PASS. v9/v10/v11 остаются optional numerical diagnostics и **не входят** в canonical `build.ps1/start.ps1` или normal acceptance benchmark (`BATCH_INVARIANCE_INTEGRATION_AUDIT.json`).

9. Owner-morning tensor/placement correction интегрирована: exact active/placement ledger Devin4 даёт total logical active `2,209,912,448 B/token`; Vulkan0-resident nonrouted dense/output/router/PLE projection `1,777,373,696 B/token`; routed experts logical active `432,537,600 B/token`; token embedding row только `1,152 B/token`; packed PLE sparse direct rows measured separately. Production PLE делает `16` row lookups/token by exact production header+runtime formula `(ngram_size-1)*heads_per_ngram=(3-1)*8`, не `8`; extraction confirms 16 `head_offsets/head_vocab_sizes` and flat packed table `3,232,072,536B`; bounded direct-row probe видит about `8,511` system-read-request bytes/token. Это уточняет traffic ledger и не меняет NO_RELEASE_GO.
10. Devin3 morning systems evidence интегрирована как bounded diagnostics: indexer type-untying patch (`-ctki`) strict-apply check PASS поверх canonical+capture tree и synthetic regression/memory reduction `-4.83MB@32K` measured, но production-scale selection sensitivity unverified, поэтому idx quantization не lossless. Cold-pager original prototype/reproduction НЕ accepted: P0 audit (`COLD_PAGER_P0_AUDIT.json`) подтвердил tag-only/false-hit cache semantics, invalid negative tests и provenance mismatch; same-code reproduction не исправляет semantics. Corrected independent payload implementation теперь physical PASS на bounded cloud Linux synthetic trace (`payload_pager_crosscheck_summary.json`): slice pool-layer-key `2,218,671/620,996 B/position` cache64/256, wholepool `2,095,189/584,960`, exact source/executable/trace hashes, zero verify/io errors, negative tests `6/6`. Это не production decode/RX570/strict acceptance. Raw-ring harness считается semantic smoke only, не production proof.
11. Devin4 portable q4.5 bank16 compute probe обновлён: initial row-major Vulkan/T4 fp32 expert-only upper bound был `61.49 tok/s`, но первичный row-fast kernel-layout proxy показывал sustained `399.82 tok/s` expert-only upper bound; после owner/speed-worker kernel-dispatch audit это значение **не используется** как evidence до revised benchmark. Строго proxy даже без этого: custom 32-value q4+half-scale layout, не GGUF Q4_K; synthetic random matrices; Vulkan/T4 не RX570; нет trained quality/full dense/output/state; Devin2 quality contract INCONCLUSIVE. Bank16 scan `283.1MB/token` не решает dominant dense/output scan `1,777,373,696 B/token = 1.655 GiB/token`.
12. Devin4 v12 observability patch (`LLAMA_MOE_CACHE_STATS_JSON`, default-off) validated apply-check на canonical+capture tree и imported: direct counters точно объясняют v11 decode byte delta как `+8` expert-pair cache misses (`+10,813,440` logical streamed bytes), не fixed-kernel read amplification. Это diagnostic observability, canonical behavior не изменён.
13. Build/start provenance hardened после owner audit: `build.ps1` теперь требует exact canonical runtime tree manifest (file set/status/hash), а не только reverse `git apply --check`; `start.ps1` требует build-info pinned/patch/tree flag и matching server binary SHA. Оба пути остаются diagnostic-only; guard disk max `3,221,225,472 B/s` explicitly не strict `100,000,000 B/s` acceptance gate.
14. Devin2 student-rollout audit исправлена по двум owner P0 rounds: provenance/scripts/input/weight hashes опубликованы, ранняя формулировка “bank beats byte-matched dense” изъята; correct arithmetic bank16 fp16 `100,663,296 B/layer`, dense2048 fp16 `25,165,824 B` против bank q4.5 `28,311,552 B`. Final worker closure сам по себе показывает failure tested configs, но **не** universal capacity/information ceiling: owner code audit подтвердил zero-gradient residual control, validation/frequency leakage и provenance/uncertainty defects. Поэтому integration статус — bounded negative/INCONCLUSIVE, NO_RELEASE_GO unchanged (`STUDENT_ROLLOUT_INTEGRATION_AUDIT.json`).
15. Coordinator-owned output-head/dense-core lane дал bounded positive frontier (`OUTPUT_HEAD_FRONTIER.json`): implementation-accurate ggml output-head PTQ на real captured states с exact downstream teacher logits. Uniform Q2_K bad (`validation KLD 0.153`); uniform Q3_K `0.0435`; frequency-tier Q3 top4096 `0.0149` против equal-byte random-tier `0.0380`; Q3 H16384 `0.01216` при `227.17MB`; uniform Q4_K `0.00777` при `286.06MB` против baseline Q5 `349.63MB`. Однако independent downstream verification закрывает implementable uniform-q3 lever: in-place GGUF surgery с identical runtime показывает `+0.03499` mean downstream KLD поверх уже damaged q5 candidate, positive во всех 4 val docs (`english +0.031`, `json +0.018`, `polish +0.048`, `russian +0.043`), FAIL decision rule `<0.01`; local `0.0435` propagates downstream nearly full strength. H16384 экономит `122.46MB/token` vs Q5 but only `58.89MB/token` vs implementable Q4; mixed-tier GGUF/kernel/runtime/BF16/RX570 не реализованы. Output-head quantization поэтому не integration lever для strict quality gates, только bounded negative frontier. P0-rerun artifact (`OUTPUT_HEAD_GGML_QUANT_EVAL_P0_H16384.json`) добавляет raw size/manifest checks, row metadata hash и hot/cold decomposition: uniform q3 validation hot-target KLD `0.0407`/cold `0.0503`; H16384 freq-tier hot `0.00639`/cold `0.02595` против random-tier hot `0.0321`/cold `0.0434`, но только `1843` rows have nonzero train frequency inside H16384, so this is mostly train-seen/unseen coverage plus zero-count filler, capture row identity remains unproven, and chunk statistics are not document bootstrap.
16. Coordinator qkv+gate local screen на real production-artifact captured `hc_mixed` inputs (layers 0/10/20/30/38, train/heldout disjoint): implementation-accurate ggml K dequant, raw size/manifest checks. Uniform q3_K снижает fused qkv+gate scan arithmetic на `100,270,080 B/token` (30 recurrent layers), но local validation activation error mean relL2 `0.0701` (range `0.0573-0.0821`; qkv slice `0.0877`, gate slice `0.0514`); q2_K worse `0.1331`; q4_K requant control near-zero `0.00368`, confirming evaluator sanity; production fused qkv+gate is already Q4_K, so Q4 requantization gives no scan reduction. Energy-tier q3 H4096 improves mean relL2 до `0.05446` vs random H4096 `0.05725`, но это **not byte-matched** (`11.93MB` vs uniform q3 `10.81MB`/layer), energy-vs-random separation only about5% relative, и mixed rows impossible inside the fused uniform-type ggml tensor without unmeasured split/kernel surgery; therefore tier numbers are unusable for integration decisions. Это bounded local linear-operator screen, не downstream/runtime/BF16 evidence; exact capture qcap hashes включены в artifact. Combined implementable-uniform arithmetic output-q3 (`131.11MB`) + qkv-q3 (`100.27MB`) would cross zero-overhead dense reduction threshold (`231.38MB` vs `209.37MB`), but output-q3 is now downstream-FALSIFIED (`+0.035` KLD); qkv-q3 sits upstream of recurrent attention with local relL2 `0.070`, so predicted downstream cost is severe and the combination is not a valid quality-preserving integration path. Minimal decisive qkv test is GGUF-surgery downstream paired KLD, not more tier screens (`QKV_GATE_SCREEN_AUDIT.json`).
17. Devin4 corrected dense packed-compute screen закрывает optimistic q4.5 dense-compute hypothesis even before quality/runtime integration: corrected dispatch defects fixed; cloud Vulkan/T4 synthetic production-shaped single-matrix controls дают fp32 q4.5 GEMV only `23-152GB/s` vs memory-only scan `167-255GB/s`; hypothetical all-q4.5 dense timing model уже `17.36ms/token` (`57.6 tok/s` optimistic compute-only upper bound) before experts/state/PLE/sampling и до RX570 penalty. Output head q4.5 isolated `1.877ms/token`; hc_downinject `52us/matrix`; AVX2 2-thread only about `3.2GB/s`. Это generic packed-compute evidence, не integration justification и не production/RX570 result; invalid earlier rowfast 400 tok/s evidence superseded. Corrected exact active scan is `2.058GiB/token` (worker prose previously mislabeled MiB as GiB in one place; byte ledger itself unchanged). `compact_representation_execution_requirements.json` arithmetic: even bank16 + hypothetical q4.5 dense hotspots lowers scan only to `1.538GiB/token` = `7.69ms` at optimistic `200GiB/s`, while measured nonmatmul GPU time is already about `8ms/token`; therefore 100 tok/s requires both major byte reduction below roughly `0.9-1.2GiB/token` and fusion/overlap, not kernel polish alone.
18. Coordinator production indexer decode capture completed and validated (`results/boom_final/production_indexer_capture/`): 930 records across 3 distinct long synthetic sequences (en/ru/code), prompt lengths `6791/4591/5461` tokens, 31 decode positions each, all 10 indexer layers. Extraction rejects two warmup records, verifies prefill qcap row sum exactly equals verbose `task.n_tokens`, assigns absolute decode positions `prompt_tokens..`, checks integer nonnegative pool IDs, and derives exact incomplete-pool tails. jsonl sha256 `5da78d29dccd0f543787d4bb1e84a7b4689611680e1bef5eeacc3da9cb08c89e`. Boundary: reference-selection semantics with packed path disabled, not packed internal sorted-cell trace; synthetic sequences/cloud CUDA, not broad distribution or target evidence. This replaced the final cold-pager trace evidence gap input, and the resulting production-scale replay is decisive negative.
19. Devin3 production pager replay closes current cold-pager design for strict gates, with an Astra-cross-validated correction (`production_pager_correction_v2.json` superseding `production_pager_replay_verdict.json`): the first published per-position values `137/10.2MB` were inflated `5.64x` by a divisor bug. Corrected values: cache `2.78/11.14MB` thrashes to `23.59296MB/position` with zero hits; even `57MB` cache/sequence reaches `92.6%` hits and reads `1.747MB/position`, `1.75x` over strict `1MB/token` SSD budget while costing about `570MB` RAM at10 concurrent sequences before writes/journal. Production decode selections still have cross-layer overlap only `57.7%`, `932-1523` distinct pools/layer over31 positions, and inherent top2048-positions demand `22.3MB/token` (`512 pools x 10 layers x 4352B`). Pager machinery itself validated, but no cache size satisfies RAM+disk simultaneously; per-pool cold slicing at production dispersion remains measured infeasible, not merely mis-sized. Boundary: 3 synthetic-but-long sequences, ctx `4.5-6.8K` not128K, reference-selection semantics; 460/930 records also have reversed tail ordering in extraction (pool traffic unaffected in replay), so this is decisive negative for the current design, not a universal proof for architectures with smaller topk/larger kpool/different byte layout.
20. Devin4 production Vulkan perf decomposition (`production_vulkan_perf_summary.json`, Linux/T4 Polaris-like non-target): memory-bounded expert streaming preserves about `0.55GiB` RSS/`3GiB` VRAM but reaches only `2.25 tok/s`; hostcache reaches `13.6 tok/s` while touching about `13.9GiB` file-backed expert RSS, violating RAM. Same greedy run has `6495` hits/`4318` misses and `5.836GiB` streamed/copied over35 tokens = `166.8MiB/token` logical expert traffic if the worker-reported `5.836GB` is decimal (about `170.7MiB/token` if interpreted as GiB); either way at100 tok/s this alone is about `16-17GB/s`, orders above strict `100MB/s`. Steady GPU kernel time is `65ms/token` streaming vs `23.8ms` hostcache; experimental staged ring negative (`2.00` vs `2.21 tok/s`). Routing locality weak for exact prefetch: same-layer consecutive top8 overlap mean `0.4489`, exact same top8 only `0.1665%`. This is production-runtime evidence on non-target cloud T4 and strict gates remain unmet. v13 direct timing further decomposes streaming cache lookup callbacks into `10.439s` direct expert file reads + `2.387s` upload submit over35 tokens; hostcache lookup callbacks still cost `1.538s` (`~44ms/token`), so disk misses and cache management are both measurable critical-path costs. Roofline companion: even lower-interference hostcache GPU-kernel time alone is `~23.8ms/token` (`~42 tok/s`) before strict memory/byte penalties; the first worker JSON had a units/serialization defect (`0.041946` in a tok/s field); the corrected artifact sha256 `0f9560b4b5faff029eae76c702af27243d66566cd2d207741b2a026e543763de` now records `41.946 tok/s` and is the version integrated here.
 Production concurrency arithmetic (`concurrency_memory_ledger.json`) is decisive for dense KV retention: attention KV alone is `20,480B/token/seq` f16 or `15,680B` q8K/f16V; even one 128K sequence exceeds the strict 2GiB RAM gate `1.7-2.0x` before weights/compute, and 128Kx10 exceeds it `17.4-20.3x`. Therefore RAM is arithmetically failed under the current architecture, not merely unverified.

21. Devin3 ring-indexer surgery closed as measured architectural negative (`ring_eviction_rootcause.json`): no-eviction ring path is bitwise exact and rollback preflight is fail-closed, but any active eviction diverges deterministically because selection expansion consumes member **indexer cell IDs** destroyed by eviction, not preserved positions. Cheap sentinel/layout fixes cannot solve it; exactness requires position-based expansion redesign, semantics restriction, or eager pooled-only attention. Therefore ring memory savings are not an integration lever and no memory claim is carried forward.
22. Coordinator ssm_out local screen on real captured `final_output` activations (layers 0/10/20/30/38, train/heldout disjoint) is negative for naive uniform quantization (`SSM_OUT_GGML_QUANT_LOCAL_SCREEN.json`): q5_K saves only `33.42MB/token` arithmetic but already has mean validation activation relL2 `0.0438` (range `0.0325-0.0607`); q4_K saves `64.88MB` at mean relL2 `0.0836`; q3_K saves `98.30MB` at mean relL2 `0.1800`. q6 requant control mean `0.00209`, so the evaluator is mechanically sane. Since ssm_out feeds the recurrent residual path across 30 layers, these errors are not quality-plausible without downstream evidence; do not count this scan saving in any candidate.
23. Exact tensor metadata scan (`TENSOR_SCAN_ROWS.json`) confirms dense hotspots by type/layout: qkv_gate Q4 `424.67MB/token`, ssm_out Q6 `206.44MB`, attn_q Q6 `137.63MB`, hc down-inject Q8 pair `181.04MB`, router F32 `83.89MB`, hc up Q6 pair `137.63MB`, attn_output Q6 `68.81MB`; this tensor-exact map is the basis for selecting further compression screens rather than broad hand-waving.
24. Coordinator router compression screen is closed as a naive integration lever. Low-bit requantization is not quality-plausible: implementation-accurate local q8/q6/q4 top8 overlap drops to about `0.993/0.981/0.934` mean even before downstream compounding. A separate exactness fact initially looked positive — all 40 production F32 router rows are exactly BF16 representable and one-pass GGUF conversion verifies zero nonzero low16 bits while reducing scan/package by `41,943,040B` — but direct runtime capture falsifies naive BF16 storage as semantics-preserving. In patched CPU runtime, layer10/layer30 exact ordered top8 fractions are only `39.0%/21.1%`, top8 overlap `96.96%/93.84%`, and sparse routing-vector relL2 `8.93%/13.87%` (`ROUTER_BF16_RUNTIME_CAPTURE_COMPARE.json`). The information loss is not in stored weights but in the standard BF16 kernel/input arithmetic; therefore BF16 router conversion is not integrated and router compression requires a custom exact dequant-to-F32 kernel or retraining, not naive tensor type surgery.
25. Devin4 scale/unary fusion is the first bounded positive backend candidate, but remains non-default diagnostic (`scale_fusion_decision_summary.json`, patch sha256 `8c7d2a650cd4d32b4829163e237f55d767161fb1536e0627009b7fd6a67059db`). Exactness controls pass on bounded probes: `15/15` ub1 and `6/6` ub4 full-logit FNV hashes equal, `4/4` greedy math/code/EN/RU stdout exact. Objective Linux/T4 Vulkan perf logger median total GPU kernel time decreases `23.897 -> 23.293ms/token` (`-603.854us`), with SCALE/SIGMOID/SILU category `-283.264us`; wall throughput is noisy and not claimed. This is not RX570 evidence, not canonical integration, and only `51/80` possible SCALE_SILU pairs fuse; next targets are clean rebuild, broader batch/context validation and RMS_NORM->SCALE->GATED_DELTA_NET fusion.

26. Owner math-first solver gate is now executable and exactly reproduced (`JOINT_CONSTRAINT_SOLVER_MANIFEST.json`, tests `4/4`): `155,520` grid configurations, `2,986` pass modeled memory for both `10x128Ki` and `1x1Mi`, `2,557` also pass ideal scan-only time, `155` pass the `70%/2ms` profile, `15` pass `60%/2ms`, and `0` pass `70%/8ms`; no configuration passes `10x1Mi` even ideal. The owner witness arithmetic is reproduced exactly: package `5,323,001,688B`, `10x128Ki` GPU/host `3,102,509,604/1,243,698,072B`, `1x1Mi` GPU `2,307,177,066B`, conditional times `8.901/9.954ms`. This is not quality or construction evidence. All `155` arithmetic survivors require one shared KV owner, q4-class KV/indexer state, ringed indexer state and SSM-on-GPU; these are exactly the components with negative or missing quality evidence. Devin3 solver audit (`solver_audit_extension_coefficients.json`) confirms the equations but shows they are optimistic witness-only arithmetic: SSD, compute, PLE page traffic, PCIe separation and compute-buffer memory are omitted. The executable sensitivity extension now shows that adding even the lower estimated `300MiB` compute-buffer term makes the owner witness exceed the 3GiB VRAM cap and reduces the survivor count from `155/15` to `71/10` (`70%/60%` profiles); at `800MiB` no survivors remain. A coordinator production CPU probe (`COMPUTE_BUFFER_PROBE.json`) measures current-graph compute buffers of `526.31/518.27/545.55MiB` at ctx `4096/32768/131072`; if the `545.55MiB` same-shape overhead applies, zero idealized survivors remain. This is not a universal lower bound for a redesigned compact architecture, but it removes the idea that arithmetic survivors are close to executable. The batch/context decomposition is sharper: current CPU batch/ubatch1 decode-shape scratch is only `21.22MiB` at 32Ki but `675.61MiB` at 1Mi, while the default batch2048/ubatch512 reservation reaches `2011.33MiB` at 1Mi.
27. Joint candidate matrix (`JOINT_CANDIDATE_MATRIX.json`) therefore records a bounded quality-backed NO-GO, not a universal impossibility proof. Devin3 independent validation adds the dominant weight-streaming wall: about `1.69GB/step` cold q4-class active weights vs `1MB/token` disk budget, `1688x` over batch1 or `169x` even with perfect 10-sequence amortization; 5GiB total memory can hold only about `26%` of a 19GB q4-class weight footprint. Devin2 cross-layer stage0 closes cheap CLA conversion: high-capacity MLP owner->client K/V train loss `0.0` but heldout-position relL2sq `0.85-0.95`; zero-shot is worse than ablation. The survivor quality matrix (`SURVIVOR_QUALITY_EVIDENCE_MATRIX.json`) further classifies every arithmetic-survivor assumption as direct/tested-family negative or untested inference-negative, states elimination is complete for cheap/frozen forms, and finds no cheap promotion probe; the optional core-halving ablation was deliberately not run because it cannot change the independent NO-GO. Coordinator bounded CLA mechanics checkpoint is allocation-only: after correcting worker reuse allocation semantics, the diagnostic reduces attention KV allocation log `640->64MiB` at `32768` cells, but output is quality-meaningless and end-to-end trained CLA remains unverified/outside current budget. Thus arithmetic survivors are research constraints, not trainable candidates. `MINIMUM_CHANGE_BOUNDARY.json` quantifies the required algorithmic changes: expert stream traffic alone must fall by about `175x` before dense/PLE I/O, 10x1Mi remains `2.78x` over VRAM even at the best in-grid point, same-shape compute buffer removes all idealized survivors, and the best 60% scan survivor has only `2.116ms` residual unmodeled time at 1Mi before PCIe/launch/compute/accepted-yield costs. Devin4 calibrated current-production nonmatmul coefficients now close the remaining timing ambiguity under conservative serial accounting: even after the validated direct SCALE/UNARY+GDN fusion estimate (`7.486ms` nonmatmul), zero solver survivors remain and the owner witness becomes `14.387/15.440ms` at 10x128Ki/1x1Mi. This is a measured cloud/T4 sensitivity transfer, not target proof or universal compact-architecture impossibility.

### Quality/package falsifications

1. Frequency-pruned PLE закрыт: train-hot rows покрывают только `46%` validation ngrams; damage на natural language близок к полной ablation. Нельзя просто выбросить 99.97% PLE rows.
2. Zero-training depth truncation закрыт: `prefix32` PPL около `11973` против full fallback `3.9487`; `prefix8` около `105908`.
3. Affine/lowrank posthoc stitching overfits и не обобщается.
4. Cross-layer expert weights почти orthogonal; universal zero-training shared expert bank не поддержан весовой структурой.
5. Static width256/top8 subset-MoE закрыт decisive layer30 screen:
   - correct target reconstruction validated: relL2 `0.00478`;
   - oracle exact width256 subset с исходными expert weights уже имеет validation relL2 `0.771`;
   - validation slot coverage train-frequency top64 только `53.7%`;
   - distant train-quarter top64 overlap падает до `28–43/64`;
   - trained student overfits, downstream patches хуже norm-matched teacher-direction alpha controls.
   Это не просто недообучение: static expert subset не generalizes across documents.

### Новая dynamic-expert граница

Самый важный новый positive research signal ночи — temporal locality expert routing:

- same-512-token-record oracle coverage top64: `92.99%` layer10, `90.70%` layer30;
- previous-record coverage: `82.38%` layer10, `81.89%` layer30;
- global static train-frequency coverage: только `64.27–66.42%`;
- adjacent top64 bank overlap: около `47/64`.

LRU64 oracle для width256/q4 compressed experts, projection на 40 layers:

| routing | expert traffic/token | при 100 tok/s |
|---|---:|---:|
| top8 | `16.6–26.0 MB/token` | `1.66–2.60 GB/s` |
| top1 | `0.777–0.814 MB/token` | `77.7–81.4 MB/s` |

Это первый measured механизм, который хотя бы попадает в масштаб strict expert-traffic budget. Но он **не является решением**:

1. Он требует radically retrained top1 architecture, а не текущий Qwen4 top8 MoE.
2. Metadata-only top1 ablation текущего artifact catastrophic: heldout PPL `2248.0082` против `4.2432` baseline.
3. Direct layer30 top1 width256 distillation не operator-plausible: validation relL2 около `1.003–1.012`, т.е. масштаб zero-output error; train/validation gap и instability есть.
4. cap64 expert cache width256/q4 занимает `2.013 GB` на 40 layers до dense/router/vision/context/runtime.
5. PLE, compressed long-context state, physical read amplification и full quality composition остаются отдельными нерешёнными gates.

Вывод: dynamic expert locality — законное направление будущего research, но не overnight candidate и не основание для READY.

Дополнительный capacity control: даже при полном `256/256` expert coverage width128 layer30 student не улучшается обучением на validation: initial relL2 `0.701`, train падает до `0.459`, validation монотонно растёт до `0.765`; best остаётся step0. Width256/full-coverage завершён как bounded screen: initial validation relL2 `0.539`, после 100 steps train `0.485`, но validation ухудшается до `0.645`; run остановлен как уже decisive negative. Это закрывает width128 и width256 reduced-width/full-coverage variants как operator-quality routes; остаётся только принципиально другое end-to-end retraining/distillation, не overnight patch.

### Новый attention/sparse-context screen

Ночью был проверен принципиально другой путь: уменьшение `qwen4exp.attention.indexer.top_k` без изменения shape/weights. Результаты смешанные и **не являются candidate**:

1. Oracle production attention концентрировано сильнее synthetic diffuse controls: при ctx2048 oracle top64+tail захватывает около `85.9%` softmax mass; при ctx8192 top512+tail около `92.9%`. Однако union selected positions растёт почти линейно, поэтому маленький fixed hot cache невозможен.
2. Metadata-only `top_k=64` на quantized fallback:
   - ctx2048 heldout PPL `4.2970` против `4.2432` baseline;
   - ctx8192 calibration PPL `3.6020` против `3.5016`;
   - hard needle/copy ctx8192: `20/20` answers, mean digit NLL `0.000668` против `0.000573`;
   - hard needle/copy ctx16384: `20/20` answers, mean digit NLL `0.002126` против `0.001244`;
   - hard needle/copy ctx32768: `20/20` answers, mean digit NLL `0.000427` против `0.000701`; aggregate PPL `1.0422` против `1.0394`. Это saturated positive retrieval signal, но не broad quality;
   - тот же top64 с q8 K+q8 V cache сохраняет needle: mean digit NLL `0.000628` против `0.000668` для f16 cache, PPL `2.5228` против `2.5443` при ctx8192; это short/moderate smoke, не broad proof.
3. Negative control `top_k=4` catastrophic: hard needle NLL `4.332`, PPL `9.474` против baseline `2.506`; значит needle test действительно зависит от indexer path, а не только от recurrent copy path.
4. Но paired mixed-domain distribution comparison уже показывает material degradation для top64: mean KLD `0.1263`, median `0.0199`, same-top-probability `89.25%`, RMS Δp `11.77%`. Это далеко от quality-preserving/BF16-noninferior. Dose-response тоже неблагоприятный: top128 mean KLD `0.0796`, top256 `0.0536`, top512 `0.0385`; даже top512 не сводится к нулю, а его worst-case cold q8 K/V traffic уже около `5.60 MB/token` против `0.73` у top64.
5. Context scaling против extrapolation: top64 это `0.781%` attention positions при ctx8192 и `0.391%` при ctx16384, но только `0.0488%` при 128K и `0.0061%` при 1M. Положительный moderate-context retrieval screen нельзя переносить на gate context.
6. Runtime resource wall не закрыт: даже exact pooled-only indexer scan при `1x128K` читает около `84 MB` f16 или `44.7 MB` q8 decimal incl scales (`80/42.7 MiB`) на output token across 10 full-attention layers (`8.39/4.46 GB/s` при 100 tok/s) и около `33.6 GFLOP/s`; при 1M это около `671/356.5 MB` decimal incl scales (`640/340 MiB`) на token (`67/35.7 GB/s`) и около `268 GFLOP/s`. Это до attention KV retrieval, expert/dense/PLE traffic и concurrency.
7. Ранняя ring/pooled-only exact-memory opportunity теперь отменена measured root-cause negative в item21: completed-pool raw rows действительно были бы removable only если expansion used stable positions, но текущая runtime semantics consumes indexer cell IDs destroyed by eviction; exactness requires major expansion redesign, not a moderate memory refactor. В любом случае dominant attention KV wall остаётся независимым blocker.
8. Дополнительный hard-negative dose point: `top_k=16` уже даёт hard needle digit NLL `0.192` против `0.000573` baseline (примерно `335x` хуже), несмотря на частичное сохранение отдельных answers. Значит снижение cold attention traffic ниже top64 имеет резкое measured quality cost; top64 — не доказанный safe point, но уже близко к минимальному масштабу, ниже которого retrieval начинает заметно ломаться.
9. Настоящий indexer не oracle, но главный gap структурный: offline alignment на captured production tensors показывает exact flat indexer top16 pools+tail `50.7%` exact attention softmax mass, cosine `0.945`, relL2 `0.382`. Per-head oracle top64 positions даёт `71.9%`/`0.987`/`0.191`, однако он недостижим для deployable shared index. Корректный deployable shared-pool oracle64 даёт только `54.5%`/`0.9545`/`0.356`. То есть exact indexer уже близок к shared-selection ceiling, а даже perfect scoring не может сделать top64 quality-preserving: нужна архитектура с большим числом positions, head-dependent retrieval или retraining под shared sparse attention.
10. Compressed/hierarchical indexer operator screens:
   - q8 indexer keys почти retrieval-lossless: recall exact flat top16 `0.995`, score-mass recall `0.996`; это поддерживает q8 scan fidelity, но не downstream quality. Approximate q4/q5 simulation уже заметно хуже: recall `0.906/0.952` — поэтому q4 KV frontier получает дополнительный retrieval degradation через quantized pooled indexer, а не только attention-value error;
   - one-level IVF/kmeans положителен как approximate-scan lead: clusters64/select8 recall `0.961` при scan ratio `0.178`, clusters128/select16 recall `0.981` при `0.215`, clusters64/select16 recall `0.994` при `0.307`;
   - two-level hierarchy не даёт бесплатного улучшения: лучший low-scan результат recall `0.948` при scan ratio `0.190`, хуже comparable one-level points из-за cascade routing errors;
   - medoid/farthest-first multi-representative clusters не улучшают centroid frontier (например recall `0.909–0.917` при scan `0.162–0.206` против `0.961` у centroid one-level);
   - PQ compression сам по себе теряет слишком много retrieval fidelity: direct recall `0.702` при 16 B/row и `0.834` при 32 B/row; PCA32+q8 direct recall только `0.650`, но top64 candidate содержит `95.0%` exact top16 truth. Поэтому compressed scan возможен только как two-stage candidate-generation + exact/q8 rescore после отдельной validation, не как готовый lossless index.
11. Local-window hybrid control: последние `64/128` positions действительно несут `19.6/38.7%` mean attention mass. Но union indexer top64+local64 достигает только `55.5%` mass/cosine `0.9617` при ~110 positions, а retrieval-only indexer top128 при ~128 positions даёт `61.6%`/cosine `0.9693`; top128 также не хуже top64+local128 при меньшем числе positions. Значит naive local window не является efficient repair: производное attention требует именно long-range retrieval, а не только локального контекста.
12. Low-rank post-RoPE attention K/V compression closed как quality-preserving route: PCA basis trained only on early positions и tested on late positions даёт при rank128 (уже только 2x fp16 byte reduction) output relL2 `0.410`, attention distribution KL `0.457`, cosine `0.901`; rank64/32 ещё хуже. Даже `88%` key variance недостаточно из-за чувствительности softmax. Следовательно, cold-KV compression должна быть quantization/custom codebook или retrained architecture, не simple linear low-rank projection.

Вывод: sparse/cold-KV attention — реальный measured research lead, но **не improvement для final fallback** и не доказанный путь к strict gates. Hierarchical/compressed indexer может уменьшить scan cost, однако даже ideal shared-pool oracle64 остаётся качественно lossy; это закрывает надежду на pure systems implementation без architecture/quality retraining. Направление должно оцениваться только вместе с cold-KV paging, quality retraining и joint traffic/memory ledger.

### Hypothetical research frontier ledger

`RESEARCH_FRONTIER_JOINT_LEDGER.json` — первая joint arithmetic одной гипотетической future architecture, а не candidate. В ней optimistic объединены:

- cold q8 attention KV только для top64 selected pools;
- pooled-only q8 indexer state;
- radically retrained top1 width128/q2 expert path с LRU oracle locality;
- resident compressed nonexpert core;
- 10x128K context accounting.

Даже в этой optimistic комбинации traffic subtotal около `0.911 MB/accepted token` (`0.944` если хвостовые позиции тоже cold) против strict `1.0`, а ideal memory около `4.05 GiB` перед runtime/OS. Дополнительная sensitivity scenario: q4 K/V top128 costs примерно столько же logical bytes, сколько q8 top64 (`0.965 MB/token` subtotal в той же гипотетике), но сохраняет больше attention mass; q4 top64 опускает logical subtotal до `0.596 MB/token`. Это уточняет quality/traffic frontier, однако q4 cache не имеет broad quality proof, а top128 всё ещё KLD-lossy. Это выглядит близко только до четырёх decisive caveats:

1. quality top1/width128 уже measured negative;
2. cold-KV/pool-aligned pager не реализован в production runtime, а logical `.911 MB/token` нельзя читать как physical traffic: q8 pool-of-4 уже `4352 B` per layer; если каждый pool-layer record independently aligned to 4KiB, он занимает `8192 B`, и top64 across 10 layers даёт `160 x 8192 = 1,310,720 B/token` до experts/PLE/metadata/write amplification. P0 audit отменяет ранее опубликованные cold-pager cache numbers как usable evidence: cache key omitting layer создавал false hits, hit path не доставлял/не проверял payload, negative tests были слабыми, а exact real-indexer trace irreproducible с published executable/source из-за out-of-range rescaled IDs и miss-count mismatch. Независимый corrected payload-correct implementation теперь physically подтвердил exact same arithmetic на cloud Linux O_DIRECT synthetic trace: correct `(pool,layer)` key slice cache64/256 даёт `2,218,671/620,996 B/position`, whole-pool `2,095,189/584,960`; negative tests `6/6`, physical read bytes exactly match aligned requests. Поэтому прежние `54–244KB/token` нельзя использовать ни в frontier, ни в release rationale; валиден только bounded вывод, что правильный packed/cross-layer/direct-I/O layout имеет эти measured synthetic byte costs. Это остаётся не production decode/Windows/RX570 и не acceptance evidence. q4 pool `2304 B`; всё равно нужен unimplemented cross-pool/direct-I/O layout. Дополнительно strict memory считает attributable OS/file-backed cache: обычное buffered paging холодных KV/experts само по себе загрязняет RAM budget, поэтому требуется direct-I/O или explicit eviction. Новые KV writes тоже amplify: q8 new-KV только `10,880 B/token` logical across 10 layers, но naive per-layer 4KiB writes уже минимум `40,960 B/token` при coalesced K/V и до `81,920 B/token` при separate K/V pages;
3. exact active ledger уточняет старую пессимистичную оценку: nonrouted Vulkan0-resident dense/output/router/PLE projection scan `1.777 GB/token` (`177.7 GB/s` при 100 tok/s), routed active experts `0.4325 GB/token`, total logical active `2.2099 GB/token` (`220.99 GB/s`). Даже dense-only scan `177.7 GB/s` примерно `3.6x` выше optimistic `50 GB/s` host DDR4 и оставляет мало места в theoretical RX570 `224 GB/s`; для `70/50%` RX570 bandwidth total active scan надо снизить на `0.642/1.090 GB/token` (`29.1/49.3%`), а nonrouted dense alone на `0.209/0.657 GB/token` (`11.8/37.0%`) до любого allowance на attention/experts/PLE/activations/PCIe;
4. 1M context, concurrency и vision остаются FAIL/UNVERIFIED.

Следовательно, ledger полезен как quantitative target frontier для будущей архитектуры, но не как evidence of feasibility и не как READY.

## Почему strict simultaneous GO сейчас невозможен

Несколько независимых walls активны одновременно:

1. **Traffic wall:** текущий full-MoE читает слишком много параметров на token; conditional `125.83 MB/token` floor закрывает именно full routed expert streaming даже при impossible-perfect 1bpw, но не является universal bound для принципиально иных expert representations.
2. **Memory wall:** exact long-context state сам по себе больше RAM gate.
3. **Quality wall:** активный fallback уже measurable хуже BF16 teacher; traffic/memory reductions ухудшают quality ещё сильнее.
4. **Bandwidth/compute wall:** текущий total logical active scan `2.2099 GB/token` почти исчерпывает theoretical RX570 bandwidth при 100 tok/s даже без overhead; exact nonrouted dense component alone `1.777 GB/token`.
5. **Concurrency wall:** 10 активных запросов линейно масштабируют state и не amortize SSD traffic в measured streamed layout.

Эти walls нельзя закрыть одним patch, потому что они относятся к разным ресурсам и одновременно делят один quality budget.

## Единственный оставшийся класс research direction

Не posthoc patch к 35B, а архитектурно новая производная:

1. compact resident core примерно `<=2–3 GiB` effective scan;
2. rare/amortized cold teacher/memory access заметно ниже `1 MB/accepted token`;
3. exact multi-token verification/amortization с accepted-token accounting;
4. compressed recurrent/retrieval context state с measured quality against BF16;
5. small vision pathway в том же ledger;
6. возможно dynamic/top1-style expert selection, но только если end-to-end distillation докажет quality — текущие direct screens negative.

Это не validated design. Это единственный класс, который не закрыт текущими proof-level negative results.

## Воспроизводимые entry points

- интеграция: [PR #65](https://github.com/Yahor777/qwen4-boom/pull/65)
- machine-readable joint ledger: `results/boom_final/JOINT_CANDIDATE_LEDGER.json`
- owner math-first joint solver/manifest: `runtime/boom_final/tools/joint_constraint_solver.py`, `results/boom_final/JOINT_CONSTRAINT_SOLVER_MANIFEST.json`
- solver sensitivity/evidence extension: `results/boom_final/JOINT_CONSTRAINT_SOLVER_EXTENDED.json`
- production compute-buffer probe: `results/boom_final/compute_buffer_probe_b65086/COMPUTE_BUFFER_PROBE.json`
- joint candidate quality/resource matrix: `results/boom_final/JOINT_CANDIDATE_MATRIX.json`
- minimum-change boundary: `results/boom_final/MINIMUM_CHANGE_BOUNDARY.json`
- speed calibration coefficients: `results/boom_final/joint_constraint_calibration/joint_constraint_calibration.json`
- bounded CLA mechanics checkpoint: `results/boom_final/nonexpert_core_b65086/CLA_MECHANICS_CHECKPOINT.json`
- final acceptance matrix: `results/boom_final/FINAL_ACCEPTANCE_MATRIX.json`
- critical path: `results/boom_final/CRITICAL_PATH.md`
- QSA/packed runtime reproduction: `results/boom_final/qsa_packed_1797112337/reproduction_manifest.json`
- independent replication: `results/devin2/cascade/ACTIVE_CANDIDATE_REPLICATION.json`
- PLE falsification: `results/devin2/cascade/PLE_REDESIGN_FEASIBILITY.json`
- layer30 subset-MoE decisive screen: `results/boom_final/moe_dense_distill_b65086/corrected/LAYER30_SMALL_MOE_DOWNSTREAM_SCREEN.json`
- dynamic expert oracle/arithmetic: `results/boom_final/moe_dense_distill_b65086/corrected/DYNAMIC_TOP1_SMALL_MOE_ARITHMETIC.json`
- dynamic top1 route screen: `results/boom_final/moe_dense_distill_b65086/corrected/TOP1_DYNAMIC_ROUTE_SCREEN.json`
- q8 production validation: `results/boom_final/cache_q8_production_validation/PRODUCTION_Q8K_VALIDATION.json`
- q8 populated-memory measurement: `results/boom_final/qsa_packed_1797112337/q8mem_populated_32k_summary.json`
- cache 3-chunk paired screen: `results/boom_final/indexer_topk_ablation_b65086/CACHE3C_RANKING_SCREEN.json`
- fresh-clone runtime reproducibility: `results/boom_final/patch_reproducibility_b65086/PATCH_REPRODUCIBILITY_VERIFY.json`
- release/download/guard reproducibility: `results/boom_final/patch_reproducibility_b65086/RELEASE_DOWNLOAD_VERIFY.json`
- Devin4 runtime/batch-invariance handoff: `results/boom_final/pr65_runtime_integration_20261212/accelerator_runtime_handoff.json`
- batch-invariance integration audit: `results/boom_final/pr65_runtime_integration_20261212/BATCH_INVARIANCE_INTEGRATION_AUDIT.json`
- morning systems integration audit: `results/boom_final/pr65_runtime_integration_20261212/MORNING_SYSTEM_INTEGRATION_AUDIT.json`
- exact active placement reconciliation: `results/boom_final/nonexpert_core_b65086/ACTIVE_PLACEMENT_RECONCILIATION.json`
- output-head implementation-accurate frontier: `results/boom_final/nonexpert_core_b65086/OUTPUT_HEAD_FRONTIER.json`
- output-head P0 hot/cold rerun: `results/boom_final/nonexpert_core_b65086/OUTPUT_HEAD_GGML_QUANT_EVAL_P0_H16384.json`
- output-head downstream q3 falsification: `results/devin2/cascade/OUTPUT_HEAD_DOWNSTREAM_VERIFICATION.json`
- qkv+gate methodology audit: `results/devin2/cascade/QKV_GATE_SCREEN_AUDIT.json`
- qkv+gate implementation-accurate local screen: `results/boom_final/nonexpert_core_b65086/QKV_GATE_GGML_QUANT_LOCAL_SCREEN.json`
- cold pager P0 audit: `results/boom_final/qsa_packed_1797112337/COLD_PAGER_P0_AUDIT.json`
- production indexer decode capture: `results/boom_final/production_indexer_capture/PRODUCTION_INDEXER_DECODE_CAPTURE_MANIFEST.json`
- production pager correction superseding replay verdict: `results/boom_final/qsa_packed_1797112337/production_pager_correction_v2.json`
- production Vulkan perf decomposition: `results/boom_final/production_vulkan_perf/production_vulkan_perf_summary.json`
- ring eviction architectural negative: `results/boom_final/qsa_packed_1797112337/ring_eviction_rootcause.json`
- independent PR65 integration audit: `results/boom_final/qsa_packed_1797112337/pr65_integration_audit.json`
- concurrency/PLE memory ledger: `results/boom_final/qsa_packed_1797112337/concurrency_memory_ledger.json`
- ssm_out quantization local screen: `results/boom_final/nonexpert_core_b65086/SSM_OUT_GGML_QUANT_LOCAL_SCREEN.json`
- exact tensor scan rows: `results/boom_final/nonexpert_core_b65086/TENSOR_SCAN_ROWS.json`
- router quantization/exactness/downstream runtime artifacts: `results/boom_final/nonexpert_core_b65086/ROUTER_GGML_QUANT_LOCAL_SCREEN.json`, `ROUTER_FLOAT_REPRESENTATION_EXACTNESS.json`, `ROUTER_BF16_CONVERSION_MANIFEST.json`, `ROUTER_BF16_RUNTIME_CAPTURE_COMPARE.json`
- scale/unary fusion positive candidate: `results/boom_final/graph_fusion_analysis/scale_fusion_decision_summary.json` and `runtime/boom_final/patches/llama-vulkan-hc-scale-unary-fusion.patch`
- production PLE header extraction: `results/boom_final/ple_production_b65086/ple_production_header.json`
- student rollout integration audit: `results/devin2/cascade/STUDENT_ROLLOUT_INTEGRATION_AUDIT.json`

## Explicit non-claims

- Нет claim, что cloud T4/CPU VM measurement является RX570/Windows result.
- Нет claim, что package-size PASS является strict GO.
- Нет claim, что q8 cache, packed QSA или rollback делают модель strict-compatible.
- Нет claim, что synthetic vision smoke является broad vision quality.
- Нет claim, что dynamic top1 oracle является качественной моделью или runnable artifact.
- Нет claim, что T4 Vulkan batch-invariance/TTFT diagnostic является RX570 speed evidence или acceptance improvement.
- Нет merge в main, force-push, удаления fallback или перезаписи worker branches.
