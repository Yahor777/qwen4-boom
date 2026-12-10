# Phase 11 Integration Handoff

## Agent2 — compressed experts

RC1 cannot accept a byte-only expert artifact. Required before integration:

1. Exact physical layout and codec version, including scales/codebooks/index alignment.
2. Random-access decode of one expert matrix without decompressing the full expert tensor.
3. Heldout downstream evidence on independently reset documents, not only local layer metrics.
4. SHA256 manifest and exact byte count.
5. Router semantics compatible with `RC1_CONTRACT.json`: 256 experts/layer, top-k 8, expert id dimension explicit.
6. No dictionary/pruned-expert candidate may be integrated while its oracle error remains at PR36 levels.

Current status: **BLOCKED — no quality-passed deployable artifact**.

## Agent3 — compressed PLE

Required before integration:

1. Byte-exact layout including metadata/index overhead.
2. Random-access row decode API; full unpack into RAM is not acceptable as the deployment path.
3. Heldout functional error close to the Agent3 recovery target, not merely 10–20% improvement.
4. Exact conformance vectors that may be small enough to commit as test data; otherwise external hash plus reproducible generator.
5. Downstream quality evidence before any GO claim.

Current status: **BLOCKED — mixed6/base17/PVQ are diagnostic or NO-GO, not production codecs**.

## Agent4 — error compensation / quality

Required before integration:

1. Fixed greedy prompt battery baseline vs compressed target.
2. KLD/PPL/domain probes on independently reset documents.
3. Vision regression once mmproj/vision path is integrated.
4. Report whether any compensation changes runtime distribution; if yes, it is not exact execution.

## Runtime integration non-negotiables

- Rejected draft tokens are diagnostics, never generated-output throughput.
- Greedy target-only vs speculative text equality is minimum; logits-level equivalence remains required for strong exactness evidence.
- 145.6GB/s is a hardware theoretical upper input, never measured kernel throughput.
- q4p20 is an experimental explicit repacked layout. It does not prove QMoE correctness or final compressed-format speed.
