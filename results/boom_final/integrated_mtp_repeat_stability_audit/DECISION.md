# DECISION: integrated-MTP repeat-stability audit

Статус: **PASS WITH CAVEATS / NO FATAL ARITHMETIC OR CONFIG ERROR**. Audit-only; implementation и duplicate measurements не выполнялись. Audited PR65 commit `c1cbe6bd4c6a75cf4ecd89a85576a109d5e54f8d`.

Audited artifact hashes:

- `INTEGRATED_MTP_REPEAT_STABILITY.json` sha256 `78a7474139137e02dadca5597964ad1253f55bb4cc10bf4ddc018a3be7ab9b2e`
- `analyze_repeat_stability.py` sha256 `fe98bd861e508f63bb1560b9b663dea7b4912e14a0df8c654e8236198880a323`

## PASS

1. Arithmetic correct. `accepted_decode_tps_server` correctly uses `n/predicted_ms`; apparent mismatch with server log `predicted_per_second` is exactly the server's `47/48` off-by-one convention. End-to-end uses request wall time, bytes divide per-request process read bytes by 48 accepted outputs. Mean/stdev/min/max and paired ratios reproduce.
2. Script byte-reproduces summary hash `78a747...` from the same relative raw layout.
3. Keyed case+repeat exactness is true: all 6 rows cache3584 and all 6 rows cache4096 have identical token/content hashes nospec vs nmax1.
4. Server configs are identical except intended spec args. nmax1 has exact `--spec-draft-ngl all`, `draft-mtp`, `nmax1/nmin1/pmin0.5`. Environments identical.
5. No stats files/env are present and harness enables stats only with `--stream-stats`; this supports no stream-stats/upload-hash contamination, though outer invocation is not preserved.
6. denseC-noNextn nospec has exactly identical per-row byte sequence and token/content hashes vs integrated nospec cache4096. Vision arithmetic correct: `6144-6298=-154MiB`.

## Corrections / missing caveats

1. **Cache warming/order is material.** Repeats are not independent stationary repetitions: same server process, persistent expert cache, ordered `math0,code0,math1,code1,math2,code2`. First row cold, later rows warm/cross-warmed; MTP changes cache evolution. cache4096 effect is domain asymmetric: mean decode ratio math `1.0738`, code `1.1798`. cache3584 neutral hides cancellation: math `0.9512`, code `1.0492`. Artifact does not report this.
2. **Separate-process pairing is not interleaved/randomized.** No preserved timestamps or arm execution order. Time-dependent GPU/system state can correlate with arm. All-six-positive cache4096 ratios are strong within this exact trajectory, not general causal proof.
3. `read_bytes_per_accepted_output` is full per-request prompt+decode traffic and warm-cache dependent, not decode-only and not strict physical SSD sectors.
4. Shape is `pmin0.5`; do not mix with earlier `pmin0.0` width1 probes.
5. MTP memory cost is material: about `+50MiB` sampled process VRAM and `+314MiB` VmHWM vs nospec. VRAM is sampled process attribution, may miss peaks, and is not full device memory. Vision JSON lacks gpu_samples; `6298MiB` is coarse but already above the `6144MiB` gate.
6. Vision probe uses `--mmproj`, `--jinja`, `-ctk q8_0`, `-ctv f16` and one synthetic image; it is vision-shape evidence, not an apples-to-apples text-command delta or broad vision-quality proof.
7. Exactness is greedy math+code n48 only, not sampling distribution/multilingual/long-context/vision/concurrency proof.
8. Runtime provenance incomplete: no v13 binary hash; outer harness command proving no `--stream-stats` and taskset affinity is absent.
9. Analyzer zips rows rather than keying case+repeat; correct here because ordering is identical, but fragile. Raw `exact_tokens_vs_nospec=false` is expected for separate-process baseline and can confuse consumers.

## Paced delta supplied during audit

Coordinator supplied fixed `1.4GB/s` cache4096 3-repeat results after the audited commit: decode ratio mean `0.942354` (`nospec 7.269291` vs `nmax1 6.850500`), end-to-end ratio `0.913548`, bytes/accepted ratio `1.039317`; supplied raw hashes nospec `f06b7d756d5915dd35091addaae752eaf8d9427409d2d36069b69e5e33fd7507`, nmax1 `87a0f21b15f5c4f11871631d3d27c0fe4df62550fac71032cba9e180bb1658e7`. These raw files were **not yet integrated at `c1cbe6bd`**, so I could not independently audit their arithmetic/config. If accurate, they supersede the unpaced cache4096 positive for owner-bandwidth decisions.

## Bottom line

Unpaced cache4096 MTP positivity is credible **only inside the cache-warmed ordered-sequence T4 diagnostic boundary**. Under the owner-like bandwidth cap, the supplied paced result makes integrated MTP width1 not owner-recommendable. Primary candidate direction should indeed be **denseC/noNextn nospec**, with the explicit caveat that a paced noNextn owner-shape confirmation is still absent; identical unpaced byte sequences plus removal of unused NextN make it cleaner, not yet a proven owner win.
