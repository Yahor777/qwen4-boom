# DECISION: streamed-expert cache/traffic mechanism

Статус: **INCONCLUSIVE для production speedup; PASS для воспроизводимой диагностики механизма**. Это не RX570 результат, не production integration и не large layout repack. Все измерения выполнены на T4/Vulkan diagnostic setup с production q3d6 artifact и exact greedy controls.

## Гипотеза

Steady-state decode ограничен прежде всего уникальными streamed-expert payload bytes, а не direct-I/O alignment/read granularity. Если это верно, увеличение effective expert cache должно почти пропорционально снижать bytes/output и ускорять decode, но за счёт VRAM; read amplification должна быть мала.

## Формулы и допущения

- Эксперт payload в production trace: `1,351,680 B` на expert (`901,120 + 450,560`).
- Логические miss bytes: `misses * 1,351,680`.
- Приближённое число slots: `floor(cache_bytes / 1,351,680) - 1` при `cpu_share=0`.
- Accepted-output-only: учитываются только final output tokens server response; rejected draft tokens не считаются.
- `union ratio(W) = |union активных experts по W позициям| / (8*W)`.
- Процессные `/proc/pid/io` и системные `/proc/diskstats` bytes сравнивались после старта server; warmup выделен отдельно в trace simulation.

## Источники и exact runtime

Target artifact: `/home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf`, bytes `18,795,708,096`, sha256 `803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2`.

Server binary: `/home/ubuntu/llama-pr65-check/build-vulkan/bin/llama-server`, sha256 `16560d3c6c9376e211161a6fe004c90248840ac1d1307bd5039b0d5d561e2445`; binary dynamically linked, поэтому provenance задаётся PR65/v11 patch series, а не одним hash.

Ключевые env controls: `LLAMA_BOOM_STREAM_EXPERTS=1`, `LLAMA_BOOM_IO_FAIL_CLOSED=1`, `LLAMA_BOOM_EXPERT_STREAM_PIPELINE=1`, `LLAMA_SERVER_SPEC_ADAPTIVE=0`, `LLAMA_BOOM_SPEC_DISABLE_DRAFT_EXPERT_STREAM=1`, `GGML_VK_BATCH_INVARIANT_MM=1`, `GGML_VK_FORCE_MUL_MAT_VEC_ID=1`, `GGML_VK_FA_FIXED_SPLIT_K=4`, plus CPU compatibility disables in harness.

Cache sweep exact command shape, отдельно для `c in 1024 2048 3072`:

```sh
python3 results/boom_final/mtp_reconstruction_accepted_token_lane/run_streaming_external_mtp_probe.py \
  --baseline-only \
  --outdir results/boom_final/expert_cache_traffic_mechanism/cache${c} \
  --moe-cache-mib ${c} \
  --n-predict 48
```

Trace analysis exact commands:

```sh
python3 results/boom_final/expert_cache_traffic_mechanism/analyze_moe_cache_trace.py \
  results/boom_final/expert_cache_traffic_mechanism/traces/nospec.mct \
  --out results/boom_final/expert_cache_traffic_mechanism/nospec_trace_analysis.json
python3 results/boom_final/expert_cache_traffic_mechanism/analyze_moe_cache_trace.py \
  results/boom_final/expert_cache_traffic_mechanism/traces/nmax2.mct --no-segment --slots 793 \
  --out results/boom_final/expert_cache_traffic_mechanism/nmax2_trace_union_analysis.json
python3 results/boom_final/expert_cache_traffic_mechanism/compare_cache_policies.py \
  results/boom_final/expert_cache_traffic_mechanism/traces/nospec.mct \
  --out results/boom_final/expert_cache_traffic_mechanism/cache_policy_comparison.json
```

## Cache sensitivity: measured production-shaped nospec sweep

Fixed prompts: math/code/RU/EN, `n_predict=48`, exact same streaming harness. Token arrays, token sha256 и content sha256 идентичны across cache sizes for all 4 cases.

| cache MiB | slots est. | accepted decode tok/s | ratio | bytes/output MiB | ratio | wall total s | proc VRAM MiB max | RAM VmHWM GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 793 | 3.329 | 1.000x | 203.56 | 1.000x | 127.60 | 2817 | 1.386 |
| 2048 | 1587 | 4.739 | 1.423x | 134.59 | 0.661x | 107.19 | 3841 | 1.386 |
| 3072 | 2382 | 6.064 | 1.821x | 99.51 | 0.489x | 96.05 | 4865 | 1.386 |

`bytes/output MiB` выше пересчитаны из exact bytes в MiB; JSON хранит bytes exact. Process bytes и disk bytes равны в каждом request delta. Implied decode read rate остаётся high (`~632-711 MB/s` как `bytes/output * decode tok/s`), поэтому speedup в основном следует снижение уникальных bytes, а не рост disk bandwidth.

Ограничение: cache2048/3072 не являются production configurations в текущем q3d6 layout: strict 3 GiB VRAM уже превышен. Они показывают sensitivity механизма и мотивируют VRAM/package headroom от denseC/split-head, но не доказывают owner-target feasibility.

## Trace validation и temporal reuse

Runtime exact validation: Python simulator для slots793 на nospec trace дал `uses=26381`, `hits=14049`, `misses=12332`, logical miss bytes `16,668,917,760`, что bitwise/count-wise совпадает с ранее instrumented runtime cache stats. Это подтверждает, что simulator воспроизводит текущую frequency-class CRF/LRU policy для cpu_share=0.

Decode-only cache simulation, math+code trace:

| slots | runtime hit rate | decode misses | decode miss GB |
|---:|---:|---:|---:|
| 396 | 0.4645 | 10625 | 14.36 |
| 793 | 0.6315 | 7311 | 9.88 |
| 1190 | 0.7088 | 5778 | 7.81 |
| 1587 | 0.7652 | 4658 | 6.30 |
| 2382 | 0.8270 | 3432 | 4.64 |
| 3176 | 0.8667 | 2644 | 3.57 |

Adjacent-token locality сильная: mean intersection `3.6016/8`, Jaccard `0.31669`; reuse-distance histogram `{1:8788, 2:1415, 3-4:1859, 5-8:1568, 9-16:1062, 17-32:715, 33-64:217}`, first uses `4216`. Это объясняет почему cache size сильно влияет на bytes/token.

## Cache-policy headroom

Offline comparison на тех же events, с warmup+prompt state и decode-only counting:

| slots | current CRF/LRU | global LRU | Belady future-knowledge upper bound |
|---:|---:|---:|---:|
| 793 | 0.6315 / 7311 misses | 0.6142 / 7655 | 0.7836 / 4294 |
| 1587 | 0.7652 / 4658 | 0.7648 / 4667 | 0.8816 / 2350 |
| 2382 | 0.8270 / 3432 | 0.8322 / 3330 | 0.8946 / 2091 |

Интерпретация: текущая policy уже лучше simple global LRU при малых cache sizes и близка к LRU при больших. Future-knowledge upper bound показывает значительный theoretical headroom (`7311 -> 4294` misses at slots793, `-41.3%`; `4658 -> 2350` at slots1587, `-49.6%`), но Belady не implementable. Простой sweep CRF half-life `16..1e6` почти не меняет результат: лучший observed `half_life=32` даёт `7206` misses против `7311` at 128 (`-1.4%`), поэтому trivial tuning закрыт как material optimization.

## Multi-position verification union

Для external nmax2 trace, width3 records `1240`: mean union ratio `0.6738575`, mean union `16.1726` experts против `24` raw selections. Значит multi-position unions действительно sublinear и runtime dedup/union semantics дают около `32.6%` reduction против naive `3x`; однако residual scan footprint всё ещё `3*0.6738575 = 2.0216x` на verification pass. Это объясняет negative external-MTP economics и не оставляет большого дополнительного dedup mechanism within the same activation sequence.

## Alignment/read granularity amplification

На math/code nospec trace logical unique expert payload misses сравнивались с measured process/disk bytes. Process и disk deltas identical. Combined ratio:

`process_read_bytes / logical_expert_miss_bytes = 15,620,989,440 / 15,609,200,640 = 1.0007552469`

Excess only `11,788,800 B` (`+0.0755%`). Вывод: **read/alignment amplification immaterial; fail closed**. Cache traffic состоит почти полностью из true unique expert payload bytes. Large layout repack ради alignment alone не оправдан.

## Mechanism ranking

1. **Effective expert-cache capacity / hit-rate improvement — highest measured sensitivity.** Doubling cache 1024→2048 дал `1.423x` decode и `0.661x` bytes/output; tripling до3072 дал `1.821x` и `0.489x`. Production blocker — attributable VRAM, not mechanism uncertainty.
2. **Future-aware or improved expert-cache policy — potentially large but unproven.** Offline upper bound large; trivial CRF tuning almost zero. Needs a real implementable predictor/policy experiment, not just cache constant changes.
3. **Exploit adjacent-token temporal reuse through prefetch/pipelining — plausible supporting mechanism.** Locality is real, but current cache already captures part of it; benefit depends on overlap and memory, not established here.
4. **Multi-position union dedup — already mostly accounted and insufficient.** Width3 union is sublinear (`0.674`) but still `2.02x` scan footprint; explains MTP byte failure rather than offering a new large win.
5. **Alignment/read-granularity optimization — fail closed.** Measured excess only `+0.0755%`; not a meaningful speed lever.

## Byte ledger / resources

- cache1024 sweep wall total `127.601498 s`; process read bytes/output exact mean `213,445,229.333 B`; disk read bytes/output identical.
- cache2048 sweep wall total `107.194809 s`; process read bytes/output `141,124,829.333 B`; process VRAM max `3841 MiB`.
- cache3072 sweep wall total `96.046677 s`; process read bytes/output `104,341,064.000 B`; process VRAM max `4865 MiB`.
- RAM VmHWM stable around `1.487 GB` in all sweeps.
- Traces are small diagnostic artifacts: nospec `153K`, nmax2 `179K` approximately; exact hashes in `MANIFEST.json`.

## Limitations

- T4/Vulkan diagnostic only; no RX570 performance inference.
- Strict target constraints not satisfied: even cache1024 process VRAM `2817 MiB` is close to 3 GiB, while larger caches exceed it; measured speeds are far below 100 accepted tok/s.
- Cache sweep includes four fixed prompts with `n_predict=48`; long-context/multiseed/concurrency gates are not tested here.
- Trace reuse/policy analysis uses math/code only because trace probe was bounded to those cases.
- Belady is an offline upper bound using future knowledge and does not prove an implementable policy.
- No large layout repack, no canonical integration, no checkpoint modification.

## Decision

**INCONCLUSIVE** as a production speedup direction, because direct cache-capacity scaling is real but memory-infeasible under current strict VRAM budget, while implementable cache-policy improvement is not yet proven. **PASS** as a mechanism measurement: streamed-expert traffic is dominated by true unique payload bytes, cache capacity strongly controls accepted-output bytes/token, alignment amplification is negligible, and current cache policy has theoretical but unrealized headroom.
