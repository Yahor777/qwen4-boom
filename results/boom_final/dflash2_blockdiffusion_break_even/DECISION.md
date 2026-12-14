# DECISION: DFlash2 block-diffusion break-even screen

## Статус

**FAIL как путь к strict gates из текущей production shape; INCONCLUSIVE_POSITIVE только для умеренного diagnostic speedup.** Это arithmetic/ceiling screen без implementation, download или RX570 inference. Даже perfect acceptance length 8 не даёт strict `100 accepted tok/s`; strict byte floor `14,000,000 B/output` тоже недостижим при width8 из текущего `108.3 MiB/output` baseline.

## Inputs и формулы

Coordinator-supplied production shape:

| input | value |
|---|---:|
| width1 MTP cache3584 ub4 mathcode | `7.485 tok/s`, `108.3 MiB/output` |
| fixed width2 | `6.787 tok/s`, `112.5 MiB/output` |
| adaptive width2, context only | `7.584 tok/s`, `109.8 MiB/output` |
| strict gates | `100 tok/s`, `14,000,000 B/output = 13.35144 MiB/output` |
| DFlash2 Q4_K_M | `240,356,608 B = 229.2219 MiB`, sha256 `a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac` |
| published greedy AL, not trusted for this runtime | `4.664` at width8 |

Measured width2 evidence is only a lower/optimistic penalty because width2 already had positive acceptance:

- time cost lower evidence: `7.485/6.787 = 1.1028437` per width1-equivalent cycle;
- byte cost lower evidence: `112.5/108.3 = 1.0387812`.

Model per DFlash2 cycle:

```text
T = C8_time + f
S = AL / T
B = 108.3 MiB * C8_bytes / AL
```

`f` is one block-draft forward as a fraction of the width1 production cycle. Because DFlash2 emits one block per draft forward, `f` is not multiplied by depth. The q4 draft is treated as device-resident after load, so recurrent draft SSD reads are zero in the optimistic byte screen.

Width8 verification scenarios:

| scenario | `C8_time` | `C8_bytes` | meaning |
|---|---:|---:|---|
| optimistic saturated at width2 | `1.1028437` | `1.0387812` | no further cost growth after width2; very optimistic |
| linear extrapolation, uncertain | `1.7199057` | `1.2714681` | linearly extrapolated width1/width2 lower evidence; **not measured** |
| pessimistic disjoint expert union | `8.0` | `8.0` | worst-case union/verification cost proportional to width |

Important baseline correction: current width1 is already MTP. A local bounded cache3584 nmax1 diagnostic had `41/52` accepted/generated draft tokens, hence mean length sensitivity `1+41/52 = 1.7884615` output/cycle. This is not the exact ub4 coordinator shape, so it is used only as a sensitivity divisor. Tables below show both:

- `ceiling` — assumes width1 meanlen were `1`; optimistic absolute ceiling;
- `calibrated` — divides speedup and multiplies bytes by `1.7884615`; more relevant for replacing existing nmax1 MTP, but not exact ub4 evidence.

## Results at draft cost `f=0.05`

Representative draft forward cost is 5% of a width1 production cycle. Full `0/0.05/0.10` matrix is in JSON.

| AL | verification scenario | ceiling tok/s | calibrated tok/s | ceiling MiB/output | calibrated MiB/output |
|---:|---|---:|---:|---:|---:|
| 1.5 | optimistic | 9.74 | 5.45 | 75.00 | 134.13 |
| 1.5 | linear uncertain | 6.34 | 3.55 | 91.80 | 164.18 |
| 1.5 | pessimistic width8 | 1.39 | 0.78 | 577.60 | 1033.02 |
| 2.0 | optimistic | 12.99 | 7.26 | 56.25 | 100.60 |
| 2.0 | linear uncertain | 8.46 | 4.73 | 68.85 | 123.14 |
| 2.0 | pessimistic width8 | 1.86 | 1.04 | 433.20 | 774.76 |
| 3.0 | optimistic | 19.48 | 10.89 | 37.50 | 67.07 |
| 3.0 | linear uncertain | 12.69 | 7.09 | 45.90 | 82.09 |
| 3.0 | pessimistic width8 | 2.79 | 1.56 | 288.80 | 516.51 |
| 4.664 | optimistic | 30.28 | 16.93 | 24.12 | 43.14 |
| 4.664 | linear uncertain | 19.72 | 11.03 | 29.52 | 52.80 |
| 4.664 | pessimistic width8 | 4.34 | 2.42 | 185.76 | 332.23 |
| 8.0 perfect | optimistic | 51.94 | 29.04 | 14.06 | 25.15 |
| 8.0 perfect | linear uncertain | 33.83 | 18.92 | 17.21 | 30.78 |
| 8.0 perfect | pessimistic width8 | 7.44 | 4.16 | 108.30 | 193.69 |

Draft-cost sensitivity at untrusted `AL4.664`:

- optimistic verification, zero draft cost: ceiling `31.65 tok/s`; with `f=0.10`, `29.02 tok/s`;
- linear uncertain verification, zero draft cost: `20.30 tok/s`; with `f=0.10`, `19.18 tok/s`;
- therefore draft cost in the plausible `0–10%` range is secondary to verification width cost and acceptance length.

## Strict-gate arithmetic

Speed:

```text
required speedup over 7.485 tok/s = 100/7.485 = 13.3601x
let current width1 mean length be m >= 1 output tokens/cycle and cycle time be T1:
  current width1 throughput R1 = m/T1
  ideal width8 DFlash2 throughput with no cost increase and zero draft cost <= 8/T1
  therefore speedup over current width1 <= 8/m <= 8
  absolute upper bound <= 8 * 7.485 = 59.88 tok/s
  calibrated to existing nmax1 meanlen 1.7884615 = 33.48 tok/s
```

Thus **strict 100 tok/s is impossible from the current production shape with width8 DFlash2**, before considering acceptance quality, draft latency, expert unions, synchronization, or RX570.

Bytes:

```text
required reduction = 108.3 MiB / 13.35144 MiB = 8.11148x
let current width1 cycle bytes be X and mean length m >= 1:
  measured baseline bytes/output = X/m = 108.3 MiB
  ideal perfect-AL8 DFlash2 bytes/output with zero width inflation = X/8 = 108.3*m/8
  because m >= 1, the lowest possible value is 108.3/8 = 13.5375 MiB/output
strict gate requires 13.35144 MiB/output
```

So even perfect AL8 and impossible zero width8 byte inflation miss the strict byte gate. With the optimistic measured width2 byte penalty, perfect AL8 gives `14.0625 MiB/output`; calibrated to existing nmax1 meanlen it is `25.15 MiB/output`. Required AL for strict bytes is `8.1115` in the impossible width1-meanlen1 lower-bound case and `14.507` in the calibrated sensitivity.

## Best-practical interpretation

If published `AL4.664` were reproducible exactly in this runtime, and if width8 expert reuse were close to the optimistic width2 lower evidence, the upper ceiling is about `3.88–4.05x` over a nonspec width1-output-equivalent reference (`29.0–30.3 tok/s` at draft cost `5–10%`). Against the already accelerated current nmax1 production shape, the sensitivity estimate is only about `2.17–2.26x` (`16.2–16.9 tok/s`). With linear width-cost extrapolation it falls to `1.43–1.47x` (`10.7–11.0 tok/s`). Pessimistic disjoint expert unions are a regression.

These are not performance claims. They show the maximum economic headroom before implementation.

## Memory screen

The draft file is `229.22 MiB`. Measured cache3584 text-shape process VRAM was `5184 MiB` (`960 MiB` headroom to 6 GiB); the coordinator-quoted vision-capable shape was `5765 MiB` (`379 MiB` headroom). The file nominally fits both, but draft activation/scratch/KV memory is not included, so this is not a production memory pass.

## Limitations

- No implementation, no model download/training, no RX570 inference.
- Width1/width2 production inputs are end-to-end accepted-output measurements, not isolated scan/kernel costs; using them as cost scaling is optimistic.
- Width8 linear extrapolation is uncertain: routed expert unions can overlap sublinearly or grow toward width-proportional cost.
- Published `AL4.664` is external/untrusted for this runtime. Prior local Phase13 strict greedy exactness for DFlash2 was FAIL/diagnostic-only, so exact target-distribution preservation remains unproven.
- Q4 file size `229.22 MiB` does not determine draft forward latency; kernel/scratch/KV memory is not included.
- One-time draft load/package bytes are not amortized in recurrent bytes/output.

## Reproduction

```bash
cd /home/ubuntu/repos/qwen4-boom
python3 results/boom_final/dflash2_blockdiffusion_break_even/compute_dflash2_break_even.py
python3 -m json.tool results/boom_final/dflash2_blockdiffusion_break_even/dflash2_break_even_summary.json >/dev/null
```

Reference artifact hashes:

- cache3584 pacer summary sha256 `e349f8025aac1ae9972e05262c53427e97311126b2273b63ecdc17778509d074`
- host-tier slope analysis sha256 `52b087200e90370b66c4a7f68a51bb3d6dba0cf33b7f7d7bc27585e53ceef9d3`
- Phase10 DFlash decision sha256 `c333ba874eb7d7fa8a586f41bc9f6cdcbf8d62ee83868d5f231a40e60c820d81`
- Phase13 width8 benchmark sha256 `a044126fccf5a2910ad604fabb9bf4f74e98fb5d5f59512d84d21692714300e8`

## Decision

**FAIL for strict 100 tok/s and strict 14MB/output from the current production width1/cache3584 shape.** Do not start implementation as a strict-gate breakthrough. DFlash2 may still be worth a bounded exactness/verification-cost probe only if the goal is a moderate diagnostic speedup and exactness can first be made PASS; the key unknown to measure is real width8 verification scan cost/expert union, not another acceptance-only benchmark.
