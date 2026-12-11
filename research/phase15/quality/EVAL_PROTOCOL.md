# Phase15 frozen evaluation protocol — Agent4

Status: frozen before candidate comparison. Phase8 seven-chunk corpus is screening only, never final evidence.

## Evidence separation

Every result must be labeled one of `MEASURED`, `PROJECTED`, `ANALYTICAL`, `SURROGATE`, `BLOCKED`, or `UNVERIFIED`. Controlled IQ3/GGUF + external PLE intervention is a surrogate, not original full-BF16 parity. Tesla T4 measurements are never RX570 performance evidence. Publisher benchmark scores remain unreproduced until independently run on pinned artifacts.

## Candidate priority

1. Real complete <=20GB candidate: LAMQ 11.8GB backbone revision `cbce1b22e6cbf9bf36058a934c7565c8da00c01b` plus vision `2.5bpw` revision `36c564cb898919db32160ede13451944d0e1500b` if runtime compatibility and license/weights provenance are acceptable.
2. GGUF-compatible quality-first hybrid using all256 experts where possible, quality PLE, compatible vision; exact byte ledger before selection.
3. PR53/PR14 Ready UD-IQ1_S target-only profile is a diagnostic fallback only because it exceeds 20GB with vision.

## Exact package ledger

Count all required installed files: target tensors, embedding/output head, PLE/table/index, vision/projector/processor, tokenizer/chat template/config, codebooks/LUTs/router maps/adapters, and optional draft separately. No hardlink double-counting, sparse holes, hidden external tables, or archive-vs-installed ambiguity. `SIZE20_PASS` requires physical installed required bytes <=20,000,000,000.

## Data and contamination

- Selection/calibration/validation/final test must be disjoint by document and prompt. Near/exact duplicates are removed and hashes recorded in `CONTAMINATION_AUDIT.json`.
- Prior corpora and benchmark outputs may not be used for training or tuning. Final test is locked after candidate lock.
- Screening domains: EN/RU/PL, math, Python/code execution, JavaScript/tool JSON, rare factual recall, instruction following, long-context recall, vision OCR/chart/document/math/spatial.
- Small screens report power/uncertainty; underpowered noninferiority is `INCONCLUSIVE`, not pass.

## Metrics

- Identity control must be exact or numerically explained before comparisons.
- KL direction is teacher||student. Full-vocab KL where feasible. Any top-k+tail approximation must be labeled and validated on an exact subset.
- PPL ratio is `exp(mean(student NLL) - mean(reference NLL))` on identical positions/weights. PR50 pooled CSV discrepancy must be reconciled before reuse; corrected exact control should be approximately 1.
- Screening targets: mean-domain KLD <=0.03, worst-domain <=0.05, paired PPL ratio <=1.05. These are not proof of intelligence.
- Practical noninferiority target: aggregate accuracy delta lower 95% confidence bound >= -2pp and each key domain >= -5pp, with sample-size justification.
- Generation settings must match tokenizer/template/reasoning effort/max tokens/sampling/seed. Speed claims use accepted output tokens and wall time, never rejected draft tokens.

## Parallel and hardware gates

`PARALLEL10_PASS` requires ten independent simultaneously active requests on one shared model/server, isolated per-sequence state, distinct prompts, serial controls, overlap evidence, cancellation/slot reuse checks, and no cross-request or cache contamination. Ten HTTP requests alone or a serial queue do not pass.

`TARGET_HARDWARE_PASS` and RX570 speed require measurements on the user's Ryzen 5 5600 / RX570 / 24GB Windows machine. T4/CPU VM results are diagnostics only. `SPEED_SINGLE_100_PASS` uses sustained accepted output tokens/s with matched output settings and reports TTFT/E2E separately.

## Locked gates

`RUNNABLE`, `SIZE20_PASS`, `QUALITY_SCREEN_PASS`, `ORIGINAL_PARITY_PASS`, `VISION_PASS`, `TARGET_HARDWARE_PASS`, `SPEED_SINGLE_100_PASS`, `PARALLEL10_PASS`, `SPEC_EXACT_PASS` (`N/A` only if speculative decoding is disabled by default). Gates are independent and never averaged into a pass.
