# DECISION: exact lever >5% audit at fixed 1.4GB/s

Статус: **LANE CLOSED — no remaining exact lever plausibly exceeds 5% end-to-end at fixed 1.4GB/s**. Analysis-only; новых probes и implementation не было. Linux/T4 diagnostic only, не RX570/Windows proof.

## Threshold

Using existing PR65 fixed-1.4GB/s paced artifacts:

| reference | decode tok/s | end-to-end tok/s | end-to-end ms/output | 5% threshold |
|---|---:|---:|---:|---:|
| denseC/noNextn nospec cache4096 | 6.910887 | 4.946136 | 202.177 ms | **10.109 ms/output** |
| integrated nospec cache4096 | 7.213426 | 5.231977 | 191.132 ms | **9.557 ms/output** |

Even using decode-only time (`~138.6ms/output`, 5% = `6.93ms`) does not change the conclusion.

## Evidence screen

| lever | existing evidence | audit result |
|---|---|---|
| parallel-read over pipeline | fixed1.4GB/s exact control: decode `1.061855x`, end-to-end `1.084785x`, bytes exactly unchanged | **only proven >5% exact lever, but already canonical; not remaining upside** |
| integrated MTP width1 | paced cache4096 decode ratio `0.942354`, end-to-end `0.913548`, bytes ratio `1.039317` | negative under cap |
| async host-tier | cache1024 e2e `0.999302x` with CPU `1.851x`; cache3584 MTP e2e `0.967938x`, zero hits, bytes unchanged | measured fail-closed |
| v14 HC/GDN exact fusion | exact/bytes/RAM/VRAM pass; adjacent reverse control decode `0.9910x`, cache4096 e2e `1.00188x`; direct estimate `0.365ms/accepted`, optimistic `0.566ms` | exact but speed-unproven, far below 5% |
| matmul scan/kernel-layout | existing upper envelope `3.993056ms/accepted` if 200GiB/s attained | upper envelope only `~1.98%` of e2e; below 5% even before implementation risk |
| additional scheduling/read-depth/stage | read-depth4 exact but slower; scheduling lane closed after canonical pipeline+parallel | no remaining measured upside |
| QSA gather/layout redesign | ctx32k aggregate `1.00672ms/token` is cost envelope, not measured elimination | unproven and below 5% |
| compressed/predictive experts | audit valid only as first-order sensitivity, not exact replay/strict ceiling | not an exact validated lever |
| denseC/noNextn packaging | package smaller but per-row process-read bytes exactly identical | package hygiene, not throughput lever |

## Bottom line

The only measured exact `>5%` end-to-end mechanism at fixed 1.4GB/s is **parallel-read**, but canonical production already uses pipeline+parallel-read; it is not remaining upside. No remaining exact candidate plausibly crosses 5% end-to-end. Therefore implementation hold is correct and this speed-lever lane is closed until a byte-exact traffic/model innovation appears.

Artifact: `EXACT_LEVER_5PCT_FIXED1400_AUDIT.json`.
