# ADDENDUM v2: DMTP AL5.05 with exact nmax7 full-width anchor

## Статус

**INCONCLUSIVE, leaning marginal/negative for the current production shape.** Public DFlash2 metadata/loader uses `block_size=8`; therefore the existing cache3072 `nmax7` run is already the exact full-width verification shape relevant to DMTP width7, not an extrapolated width. This addendum replaces the earlier nmax3->width8 extrapolation with that measured anchor. No implementation or probes were run.

## Measured anchors

Correct-template cache3072 nmax3, exact PASS:

| domain | nospec tok/s | plain tok/s | plain speed ratio | plain AL | inferred effective width3 cost |
|---|---:|---:|---:|---:|---:|
| math | 2.19 | 2.56 | 1.1689x | 2.67 | 2.2841x |
| code | 2.58 | 2.41 | 0.9341x | 2.56 | 2.7406x |
| en | 2.75 | 2.48 | 0.9018x | 2.47 | 2.7389x |

Raw-template cache3072 math width-scaling pair:

| shape | value |
|---|---:|
| nospec | `3.02 tok/s` |
| nmax3 | `AL2.19`, `2.26 tok/s` |
| nmax7 | `1.83 tok/s`, AL not supplied |
| cache1024 nmax7 contrast | `0.943 tok/s` vs nospec `1.471 tok/s` = `0.6411x` |

The raw pair is useful for width-cost scaling because the fixed-width DFlash draft forward cost is the same at nmax3 and nmax7. It is not the corrected-template run, so it is not merged with the exact-PASS quality interpretation.

Derived exact width anchor:

```text
r3 = 2.26/3.02 = 0.748344
C3 = AL3/r3 = 2.19/0.748344 = 2.92646
T7/T3 = (AL7/AL3) * (2.26/1.83)
      = (AL7/AL3) * 1.234973
```

If deeper verification does not reduce acceptance length (`AL7/AL3 >= 1`), total width7 cycle cost lower bound is:

```text
C7_lower = 2.92646 * 1.234973 = 3.61410
```

True `C7` is `3.61410 * (AL7/AL3)`. Since nmax7 AL was not supplied, the acceptance-gain scenarios below are cost-inference scenarios, not claims that acceptance causes cost.

## DMTP AL5.05 screen at exact width7 anchor

Model:

```text
r_dmtp = 5.05 / (C7 + f_extra)
```

`f_extra` is additional native-MTP first-token cost per block, normalized to one nospec token cycle. Zero-extra rows:

| assumed `AL7/AL3` | inferred `C7` | DMTP vs nospec | est. tok/s | vs plain nmax3 | vs plain nmax7 | max extra cost to match nospec |
|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 3.614 | 1.397x | 4.22 | 1.867x | 2.306x | 1.436 |
| 1.2 | 4.337 | 1.164x | 3.52 | 1.556x | 1.922x | 0.713 |
| 1.5 | 5.421 | 0.932x | 2.81 | 1.245x | 1.537x | -0.371 |
| 2.0 | 7.228 | 0.699x | 2.11 | 0.934x | 1.153x | -2.178 |

Critical threshold:

```text
AL7/AL3 < 5.05/3.61410 = 1.3973
```

If actual `AL7/AL3` exceeds `1.3973`, then even zero-extra-cost DMTP cannot match nospec under this measured width-cost scaling. Positive DMTP economics therefore require the low inferred-cost branch; they are not established by the acceptance claim alone.

As a non-transferable illustration only, the old upstream CPU width8 diagnostic had mean length about `2.625`; relative to raw `AL3=2.19` this is gain `1.199`, close to the `1.2` row. In that branch DMTP is only `1.164x` nospec before native-MTP cost, or about `1.138x` at `f_extra=0.10`. This is not production evidence, but it shows that even a favorable interpretation may be marginal rather than breakthrough.

## Cold-start vs steady-state uncertainty

Both harness rows are cold-cache and only 48 output tokens. This matters in opposite directions:

- cold frequency-cache warmup can overstate steady-state read bytes;
- the same cold-cache traffic can also overstate measured cycle cost and understate steady-state speed;
- therefore the exact nmax7 width-cost anchor is a bounded cold-start measurement, not a steady-state production measurement.

The exact nmax7 read-byte delta was not supplied in the coordinator anchor, so no exact byte decomposition is claimed. The old byte proxy is retained only to show scale: using cache3072 reference nospec `104.341064 MiB/output`, DMTP AL5.05 would be `21.46 MiB/output` under optimistic saturated byte cost, `25.47` under linear uncertain width byte scaling, and `144.63` under disjoint width7 expert unions. Even the optimistic proxy remains above strict `13.35144 MiB/output`; cold-start warmup makes these unsuitable for steady-state byte conclusions.

## Decision

The exact nmax7 anchor removes the need for speculative width extrapolation, but does not remove uncertainty because nmax7 AL and exact byte delta are missing. `AL5.05` can overcome the measured width inflation only in the low inferred-cost branch; at plausible acceptance-gain branches around `1.5x` it is already below nospec even before native-MTP first-token cost. The correct next measurement is the planned repeated/long-generation correct-template warm-cache matrix with exact cycle time, AL and read bytes at nmax3/nmax7. DMTP remains **not implementation-ready**, and exactness is unproven for DMTP.

## Reproduction

```bash
cd /home/ubuntu/repos/qwen4-boom
python3 results/boom_final/dflash2_blockdiffusion_break_even/compute_dmtp_al505_cache3072.py
python3 -m json.tool results/boom_final/dflash2_blockdiffusion_break_even/dmtp_al505_cache3072_addendum.json >/dev/null
```
