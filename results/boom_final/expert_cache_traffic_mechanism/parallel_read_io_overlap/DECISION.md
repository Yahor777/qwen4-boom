# DECISION: parallel streamed-expert read overlap

Статус: **PASS как validated bounded exact diagnostic speedup; INCONCLUSIVE для production/canonical enablement**. Это не RX570 proof, не owner PC result, не canonical integration и не изменение checkpoint/weights.

## Hypothesis

Текущий streamed-expert critical path включает не только unique payload bytes, но и poor overlap между direct-I/O reads и pinned-stage -> GPU upload. `LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1` uses the existing parallel-read implementation with four pinned stage buffers and should improve latency without changing logical bytes or numerics.

## Exact setup

Same production q3d6 artifact, exact v9+v11 nospec streaming harness, fixed math/code/RU/EN prompts, exact Vulkan controls. Compared arms:

- default: `LLAMA_BOOM_EXPERT_STREAM_PIPELINE=1`;
- parallel: same plus inherited `LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1`.

Base command shape:

```sh
LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1 \
python3 results/boom_final/mtp_reconstruction_accepted_token_lane/run_streaming_external_mtp_probe.py \
  --baseline-only --outdir <outdir> --moe-cache-mib <cache> --n-predict <n>
```

Additional owner-like shape used `--threads 2 --batch 2 --ubatch 2`; the strict sensitivity control additionally pinned harness+server inheritance with `taskset -c 0,1`.

## Repeat variance, cache1024/cache3072

| cache | run | default accepted decode tok/s | parallel | ratio | token arrays exact | bytes identical |
|---:|---|---:|---:|---:|---|---|
| 1024 MiB | first | 3.3287 | 4.0844 | **1.2270x** | yes | yes |
| 1024 MiB | repeat | 3.3565 | 4.0188 | **1.1973x** | yes | yes |
| 3072 MiB | first | 6.0639 | 6.9056 | **1.1388x** | yes | yes |
| 3072 MiB | repeat | 6.0446 | 6.9293 | **1.1464x** | yes | yes |

Run-to-run variance is small and does not change the sign:

- cache1024 default repeat ratio `1.00834x`, parallel repeat ratio `0.98393x`;
- cache3072 default repeat ratio `0.99681x`, parallel repeat ratio `1.00343x`.

Thus the overlap win remains positive in all four independent arm comparisons, with cache1024 benefit about `1.20-1.23x` and cache3072 about `1.14-1.15x` in this diagnostic.

## Helper-thread CPU and strict two-core sensitivity

`process_cpu_utilization_wall` is total process CPU seconds divided by wall time; `1.0` means one fully busy core on average.

| shape | default CPU cores avg | parallel CPU cores avg | delta | thread count delta | decode ratio |
|---|---:|---:|---:|---:|---:|
| cache1024, `t4/b8/ub8`, four domains | 0.3071 | 0.4076 | +0.1005 | +1 | **1.1973x** |
| cache3072, `t4/b8/ub8`, four domains | 0.4565 | 0.5636 | +0.1071 | +1 | **1.1464x** |
| cache1024, owner-like `t2/b2/ub2`, math+code | 0.2192 | 0.2952 | +0.0761 | +1 | **1.2207x** |
| same plus `taskset -c 0,1` | 0.2277 | 0.2825 | +0.0548 | +1 | **1.1257x** |

Owner-like unpinned per-case decode ratios: math `1.2080x`, code `1.2331x`. Strict affinity per-case ratios: math `1.1348x`, code `1.1168x`.

The helper thread therefore costs roughly `0.05-0.11` average core in these disk/streaming-bound diagnostics, not a full extra core. The strict two-CPU affinity control remains exact and positive, although absolute parallel throughput is lower than the unpinned owner-like run (`3.920` vs `4.130` accepted decode tok/s). This is sensitivity evidence only, not owner-hardware proof.

## Memory/VRAM ledger

At nvidia-smi sampler resolution, process VRAM is unchanged in every compared pair:

- cache1024: `2817 MiB` default and parallel;
- cache3072: `4865 MiB` default and parallel;
- owner-like `t2/b2/ub2`: `2814 MiB` default and parallel, both unpinned and strict-affinity.

Host VmHWM increases by only a few MiB:

- cache1024 repeat: `+1,974,272 B` (`1.88 MiB`);
- cache3072 repeat: `+4,050,944 B` (`3.86 MiB`);
- owner-like unpinned: `+2,183,168 B` (`2.08 MiB`);
- owner-like strict affinity: `+2,109,440 B` (`2.01 MiB`).

The expected direct cost is two additional 1 MiB pinned stage buffers. The cache3072 `3.86 MiB` delta includes allocator/residency noise beyond that direct expectation, so the honest bounded conclusion is: no VRAM regression observed, and host RAM regression is small single-digit MiB in these diagnostics, not zero.

## Exactness and bytes controls

For every compared pair:

- token arrays are exactly identical, not only hashes;
- owner-like `t2/b2/ub2` outputs are exact prefixes of the corresponding `t4/b8/ub8` controls for math/code in both default and parallel arms;
- process read bytes are identical per request;
- disk read bytes are identical per request and equal to process bytes;
- logical bytes/output remain unchanged: cache1024 `213.445 MB/output`, cache3072 `104.341 MB/output`, owner-like short-run cache1024 `241.521 MB/output` because fixed prompt cost is amortized over only 32 output tokens.

Parallel overlap is therefore a latency/overlap optimization, not a byte-reduction mechanism.

## Interpretation

This is the best currently validated immediate speed lever in the streamed-expert path. It raises measured process read wall throughput while preserving exact output and bytes. The benefit is larger when miss traffic is larger, but remains material at cache3072.

It does **not** close the SSD byte budget. Even with the win, cache3072 remains about `104.3 MB/output`, far above the strict owner budget when interpreted per accepted output token. It also does not prove any RX570 speed.

## Limitations

- T4/Linux/Vulkan diagnostic only; no RX570 inference.
- Short fixed prompts; no long-context, multi-seed, ten-concurrent-request, or owner Windows validation.
- CPU utilization is process-average wall utilization, not a full kernel-level cgroup attribution or owner Ryzen measurement.
- Strict affinity used two cloud logical CPUs, not physical Ryzen cores; it is a sensitivity control only.
- RAM ledger uses VmHWM and sampler-resolution process VRAM, not a complete driver/device allocation attribution.
- No canonical default change. The implementation remains opt-in through `LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1` plus pipeline.

## Decision

**PASS (validated bounded diagnostic)**: parallel streamed-expert read overlap remains exact and positive across repeat variance, cache1024/cache3072, owner-like `t2/b2/ub2`, and a strict two-CPU affinity sensitivity control. Measured decode speedups are `1.197-1.227x` at cache1024, `1.139-1.146x` at cache3072, and `1.126x` under the strict affinity owner-like control.

**INCONCLUSIVE (production)**: this is sufficient for runtime/coordinator to consider an opt-in owner diagnostic flag, but not silent canonical enablement and not any RX570/target-gate claim.
