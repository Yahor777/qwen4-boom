# FINAL: DMTP speculative lane measured FAIL-CLOSED

## Статус

**FAIL-CLOSED for this streaming target due measured ROI/economics.** This is not a claim that exact speculative execution or a DFlash/DMTP runtime is impossible. It is a measured negative economic decision for the current streaming target. No further implementation work is recommended or performed.

## Decisive fixed-width measurement

Coordinator-supplied correct-template longen cache3072 measurement, `LLAMA_SERVER_SPEC_ADAPTIVE=0`, denseC integrated target, fixed nmax7:

| measurement | value |
|---|---:|
| generated draft tokens / verification rounds | `596/87 = 6.85` mean width |
| plain DFlash acceptance length | `2.18` |
| plain warm throughput | `1.691 tok/s` |
| nospec warm throughput | `3.67 tok/s` |
| plain speed ratio | `0.4608x` |
| plain read bytes | `29.739 GB/192 = 154.9 MB/output` |
| nospec read bytes | `79.2 MB/output` |
| plain bytes/output ratio | `1.9558x` |
| warm read per verification cycle | `341.8 MB` |
| byte cost per cycle vs single-token baseline | `4.3157x` |
| time cost per cycle vs single-token baseline | `4.7313x` |

Thus fixed full-width plain DFlash2 is decisively negative in both time and bytes on this streaming target.

## Ideal DMTP AL5.05 ceiling

Use the untrusted external DMTP claim `AL5.05` as if it transferred exactly, before any native-MTP first-token overhead:

```text
time speedup <= 5.05 / 4.7313 = 1.0674x nospec
               ~= 3.917 tok/s from warm nospec 3.67 tok/s

byte reduction <= 5.05 / 4.3157 = 1.1702x
bytes/output   ~= 341.8 / 5.05 = 67.68 MB/output
               = 0.8546x nospec bytes
```

Native-MTP first-token cost makes the time side worse:

| extra cost per block, normalized | DMTP vs nospec | estimated tok/s |
|---:|---:|---:|
| 0.00 | 1.067x | 3.92 |
| 0.05 | 1.056x | 3.88 |
| 0.10 | 1.045x | 3.84 |
| 0.20 | 1.024x | 3.76 |
| 0.50 | 0.965x | 3.54 |

Even the zero-overhead ideal is only marginal against nospec and is below the existing width1 MTP production reference (`7.485 tok/s` in the prior cache3584 ub4 mathcode shape). The matrixes are not identical, but the incumbent requirement is clear: DMTP must beat width1 MTP, not merely fixed nmax7 or nospec. No evidence supports that.

Required acceptance length at the measured width cost:

| target | required AL before overhead |
|---|---:|
| 1.5x time speedup | `7.097` |
| 2x time speedup | `9.463` |
| strict `14 MB/output` at `341.8 MB/cycle` | `24.414` |

A width7/8 DMTP design cannot plausibly satisfy the 2x or strict-byte requirements, and realistic open-ended target divergence makes even `AL5.05` uncertain.

## Adaptive-width caveat

Prior nmax7 width-cost inference was invalid because `LLAMA_SERVER_SPEC_ADAPTIVE` is enabled by default and reduced generated draft width to about `2.45/round`. The decisive result above explicitly disabled it.

Adaptive width remains a separate possible policy: it can reduce harmful width when acceptance is low, but it also sacrifices the wide-block premise needed for high AL. Preliminary adaptive warm data supplied by coordinator:

| adaptive preliminary | value |
|---|---:|
| throughput | `2.65 tok/s` vs nospec `3.67` = `0.7221x` |
| AL | `1.98` |
| bytes | `18.56 GB/192 = 96.67 MB/output` |
| bytes vs nospec | `1.2205x` |

This is not full-width evidence and is only preliminary, but it does not rescue the economics: speed remained negative and bytes were worse than nospec in that bounded row.

## Decision

**FAIL-CLOSED for this streaming target.** The reason is measured ROI/economics: fixed full-width verification costs about `4.73x` time and `4.32x` bytes per cycle, while even ideal untrusted `AL5.05` yields only `1.07x` time or `1.17x` byte reduction before native-MTP overhead. It must also beat existing width1 MTP and preserve exactness; neither is shown. No further DMTP/DFlash implementation work should be spent on this streaming target unless a fundamentally lower wide-verification byte/time cost is first measured.

## Reproduction

```bash
cd /home/ubuntu/repos/qwen4-boom
python3 results/boom_final/dflash2_blockdiffusion_break_even/compute_dmtp_al505_cache3072.py
python3 -m json.tool results/boom_final/dflash2_blockdiffusion_break_even/dmtp_al505_cache3072_addendum.json >/dev/null
```
