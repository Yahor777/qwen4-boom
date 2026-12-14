# ADDENDUM: DMTP sidecar AL5.05 vs measured cache3072 width inflation

## Статус

**INCONCLUSIVE / not implementation-ready.** Claimed DMTP `AL5.05` can overcome the measured width inflation only if width8 verification cost stays close to the already measured nmax3 effective cost. If the nmax3 cost anchor is linearly extrapolated to width8, DMTP is negative even with zero extra native-MTP first-token cost. No probes duplicated and no implementation started.

## Measured plain-DFlash2 anchors

Correct-template cache3072 nmax3, exact PASS:

| domain | nospec tok/s | plain tok/s | plain speed ratio | plain AL | inferred effective width3 cost |
|---|---:|---:|---:|---:|---:|
| math | 2.19 | 2.56 | 1.1689x | 2.67 | 2.2841x |
| code | 2.58 | 2.41 | 0.9341x | 2.56 | 2.7406x |
| en | 2.75 | 2.48 | 0.9018x | 2.47 | 2.7389x |

Macro-average plain speed ratio is `0.9907x`: approximately neutral/negative. Effective cost is `C3 = AL / measured_speed_ratio`; it includes verification, draft and runtime overhead because no isolated scan cost exists.

## DMTP AL5.05 zero-extra-cost screen

Model:

```text
r_dmtp = 5.05 / (C8 + f_extra)
```

`f_extra` is the additional native-MTP first-token cost per block, normalized to one nospec token cycle. Width8 scenarios:

- `optimistic saturated`: `C8 = C3` — no further inflation after nmax3; very optimistic.
- `linear uncertain`: `C8 = 1 + 3.5*(C3-1)` from a linear width-cost intercept model; not measured.
- `width-proportional`: `C8 = C3*8/3`; upper scaling sensitivity.

Zero-extra results:

| domain | optimistic DMTP vs nospec | optimistic tok/s | optimistic vs plain | linear DMTP vs nospec | linear tok/s | linear vs plain |
|---|---:|---:|---:|---:|---:|---:|
| math | 2.211x | 4.84 | 1.891x | 0.919x | 2.01 | 0.786x |
| code | 1.843x | 4.75 | 1.973x | 0.712x | 1.84 | 0.762x |
| en | 1.844x | 5.07 | 2.045x | 0.713x | 1.96 | 0.790x |

Width-proportional scaling is worse: `0.829x/0.691x/0.691x` vs nospec for math/code/en.

Native-MTP first-token cost matters but is secondary in the optimistic case. At `f_extra=0.10`, optimistic ratios become math `2.118x`, code `1.778x`, en `1.779x` vs nospec. In the linear case there is no positive allowance at all: even `f_extra=0` is already below nospec and below plain DFlash2.

Break-even cost thresholds confirm the dichotomy:

- optimistic saturated `C8`: zero/small extra cost can win; maximum extra cost to match nospec is `2.77/2.31/2.31` width1-cycle units for math/code/en;
- linear extrapolated `C8`: threshold is negative (`-0.44/-2.04/-2.04`), so no nonnegative native-MTP cost can break even.

## Byte/output proxy

No matched per-domain cache3072 byte rows were supplied. As a proxy only, baseline cache3072 nospec reference is `104.341064 MiB/output` and width byte scaling uses the prior fixed width2 lower penalty `112.5/108.3=1.0387812`.

| byte scenario | plain nmax3 MiB/output math/code/en | DMTP AL5.05 MiB/output | DMTP/plain |
|---|---:|---:|---:|
| optimistic saturated at width2 | 40.6 / 42.3 / 43.9 | 21.5 | 0.49–0.53x |
| linear uncertain width scaling | 42.1 / 43.9 / 45.5 | 26.3 | 0.58–0.62x |
| pessimistic disjoint expert union | 117.2 / 122.3 / 126.7 | 165.3 | 1.30–1.41x |

Even the optimistic DMTP proxy remains above strict `13.35144 MiB/output`. Byte reduction is plausible only when expert reuse across width is high; disjoint unions make both speed and bytes worse.

## Decision

`AL5.05` is economically meaningful only under the saturated optimistic width-cost assumption. It is **not sufficient evidence for implementation** because the measured nmax3 anchors already imply large width inflation, and linear width8 extrapolation makes DMTP negative before any native-MTP cost. The decisive missing measurement is real width8 verification scan cost / expert union bytes on the exact cache3072 production shape. Exactness of DMTP is also unproven; exact PASS applies only to the supplied plain corrected-template rows.

## Reproduction

```bash
cd /home/ubuntu/repos/qwen4-boom
python3 results/boom_final/dflash2_blockdiffusion_break_even/compute_dmtp_al505_cache3072.py
python3 -m json.tool results/boom_final/dflash2_blockdiffusion_break_even/dmtp_al505_cache3072_addendum.json >/dev/null
```
