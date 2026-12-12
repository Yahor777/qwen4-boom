# Natural-route adjacent-token block byte measurement

Status: FAIL_AS_STRICT_SPEED_PATH_WITH_WHOLE-EXPERT_OR_WIDTH-ONLY_SCALING

## Hypothesis and method

Use Devin2's real natural-route MCT traces rather than synthetic random routes.
Decode records are aligned in groups of 40 layers with `n_ids=8` per token.
For batch size B, adjacent decode-token blocks are used as a proxy for a
multi-row verification block: for each layer, expert IDs are unioned across B
adjacent natural tokens, then multiplied by exact q3d6 routed-expert bytes.

This is not a direct speculative verification trace. Adjacent natural tokens
are context-correlated, so it may understate diversity of independent batch
rows; it is therefore useful primarily as a lower/optimistic traffic indicator,
not as proof of exact MTP cost.

Exact q3d6 routed expert bytes per expert are `1351680` B, derived from the
verified q3d6 active-byte ledger: `432537600 / (40*8)`. Full-width batch1 is
therefore exactly 432.5376 MB per decode scan.

## Results across math/code/multilingual traces

| adjacent rows B | unique routed bytes/scan | ratio vs B=1 | ideal bytes/output if every row accepted | tail-width320 lower bound per ideal output |
|---:|---:|---:|---:|---:|
| 1 | 432.54 MB | 1.000 | 432.54 MB | 270.34 MB |
| 2 | 670.98 MB | 1.551 | 335.49 MB | 209.68 MB |
| 4 | 1044.77 MB | 2.415 | 261.19 MB | 163.24 MB |
| 8 | 1626.35 MB | 3.760 | 203.29 MB | 127.06 MB |
| 16 | 2418.23 MB | 5.590 | 151.14 MB | 94.46 MB |

Mean unique routed experts per scan: 320, 496.4, 772.9, 1203.2, 1789.1 for B=1/2/4/8/16.

The width scenarios in `natural_route_blocks.json` are scaling bounds only:
`manifest_mean_width_scaled=0.82` is approximate because exact per-expert width
assignment is unavailable; `uniform_tail320_lower_bound=0.625` is an absolute
optimistic lower bound if every selected expert could use width 320. Neither is
a runnable or quality-preserving implementation result.

## Interpretation

Even in the impossible ideal case that all 8 rows are accepted as output and
every selected expert uses the minimum measured adaptive width 320, routed
expert traffic alone remains about 127 MB per output token under this optimistic
adjacent-token proxy. The strict target budget at 100 accepted tok/s and 100
MB/s is about 1 MB/token, so this is still roughly 127x above the routed-only
budget before dense/head/PLE bytes, KV/state traffic, latency, or imperfect
acceptance.

Thus the primary constraint is active expert weight bytes, not merely cache
policy, generic matmul shape, or output-head cost. Width-only scaling bounded
by the current adaptive-width evidence (at most 1.6x reduction) cannot close
the gap. Route grouping/prefetch can reduce transfers only if it does not add
target evaluations, but it cannot change compulsory unique bytes within a scan
unless actual routes overlap much more than this natural proxy.

## Decision

Do not invest further in whole-expert cache sizing/policy or width-only scaling
as a strict final-speed path. Any continuation must reduce the number of active
expert channels/bytes actually needed for correctness (for example a verified
channel-sparse execution contract) or increase accepted outputs per scanned
byte far beyond current evidence, while preserving exact outputs. This artifact
does not prove such a design exists.

## Reproduction

```bash
python3 results/boom_final/natural_route_blocks/analyze_natural_route_blocks.py \
  > results/boom_final/natural_route_blocks/natural_route_blocks.json
```

Script sha256 `f9b4d9848d81315eb5e552af06140d039cbc84033bb054c191c9434422b120e8`;
JSON sha256 `0fe04132414ad9d8c34e0efd2625934614067b0fccc59957683c1374eac522d1`.
Scan-aware cache script sha256 `ca6998d8a4c2f5c0e917f88f148ecc0b9f4cf7b8fd7ec2d84cbaa02e745330f0`;
scan-cache JSON sha256 `cc06806f2388509c937069a124dde8bfcd56823063e27a004eed94b9693ebf46`.

Input traces: `results/boom_final/routing_traces_t4/held_math.mct`,
`held_code.mct`, `held_multilingual.mct` (existing Devin2/natural-route trace
artifacts; not regenerated here). Cloud T4 provenance is not RX570 evidence.
