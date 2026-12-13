# DECISION: parallel streamed-expert read overlap

Статус: **PASS как bounded exact diagnostic speedup; INCONCLUSIVE для production/canonical enablement**. Это не RX570 proof, не owner PC result, не canonical integration и не изменение checkpoint/weights.

## Hypothesis

Текущий streamed-expert critical path включает не только unique payload bytes, но и poor overlap между direct-I/O reads и pinned-stage -> GPU upload. `LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1` uses the existing parallel-read implementation with four pinned stage buffers and should improve latency without changing logical bytes or numerics.

## Exact setup

Same production q3d6 artifact, exact v9+v11 nospec streaming harness, fixed math/code/RU/EN prompts, `n_predict=48`, exact Vulkan controls. Compared arms:

- default: `LLAMA_BOOM_EXPERT_STREAM_PIPELINE=1`;
- parallel: same plus inherited `LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1`.

Command shape:

```sh
LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1 \
python3 results/boom_final/mtp_reconstruction_accepted_token_lane/run_streaming_external_mtp_probe.py \
  --baseline-only --outdir <outdir> --moe-cache-mib <cache> --n-predict 48
```

## Results

| cache | accepted decode tok/s default | parallel | ratio | bytes/output ratio | process read wall MB/s default | parallel |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 MiB | 3.329 | 4.084 | **1.227x** | 1.000x | 539.6 | 677.4 |
| 3072 MiB | 6.064 | 6.906 | **1.139x** | 1.000x | 454.3 | 537.6 |

Per-case ratios are consistent:

- cache1024: math `1.200x`, code `1.224x`, RU `1.219x`, EN `1.263x`;
- cache3072: math `1.128x`, code `1.145x`, RU `1.116x`, EN `1.166x`.

Exactness/bytes controls:

- token arrays are exactly identical for every case at both cache sizes, not only hashes;
- token sha256 and content sha256 identical;
- process read bytes identical per request;
- disk read bytes identical per request and equal to process bytes;
- parallel process VRAM max unchanged (`2817 MiB` cache1024, `4865 MiB` cache3072 within sampler resolution);
- RAM VmHWM changed only slightly (`1.4895 GB` parallel vs `1.4874/1.4875 GB` default), not a full accounting of helper-thread cost.

Raw artifacts are in `../cache1024_parallelread/` and `../cache3072_parallelread/`; aggregate exact values are in `parallel_read_io_overlap_summary.json`.

## Interpretation

This is a real latency/overlap optimization, not a byte-reduction mechanism. It raises measured process read wall throughput and decode speed while preserving bytes exactly. The larger benefit at cache1024 (`1.227x`) than cache3072 (`1.139x`) is consistent with more miss traffic making serialization cost worse, but even at cache3072 the benefit remains material.

The result does **not** close the SSD byte budget. Cache1024 remains `213.4 MB/output`; cache3072 remains `104.3 MB/output`. Parallel overlap only hides read latency better.

## Limitations

- One wall-clock run pair per cache size; repeat variance not quantified, though all four cases move in the same direction.
- Parallel read uses an additional helper thread. CPU utilization/attribution and impact under the strict owner 2-physical-core gate are not measured.
- T4/Vulkan diagnostic only; no RX570 inference.
- Fixed short prompts and `n_predict=48`; no long-context, multi-seed, batch-size matrix, or ten-concurrent-request validation.
- No canonical default change. Enabling by default requires broader exactness and resource validation.

## Decision

**PASS (bounded diagnostic)**: existing parallel streamed-expert read overlap is a concrete exact speedup candidate: `1.227x` at cache1024 and `1.139x` at cache3072 with identical token arrays and bytes.

**INCONCLUSIVE (production)**: CPU-thread cost, repeat variance, RX570 behavior and broader shape coverage remain unproven; it must not yet be enabled canonically.
