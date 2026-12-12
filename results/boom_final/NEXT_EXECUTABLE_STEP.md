# Next executable step — b65086

Immediate executable step, ordered:

1. Finish CUDA-capable local llama.cpp build without changing the installed NVIDIA driver; run bounded production-fallback diagnostics on T4 with exact byte/time/memory telemetry. Label all results `T4 cloud diagnostic`, never target proof.
2. At the next safe worker checkpoint, notify Devin2/3/4 exactly once that active integration is PR #65 / `devin/boom-final-integration-b65086` and coordinator is `devin-b65086b29bd3431281d9f0fe5306f031`. Do not restart or duplicate H20/runtime/speed work.
3. Request/reuse compact aligned teacher/student capture artifacts rather than downloading another copy of BF16 teacher. Required schema: document-disjoint train/validation/heldout manifests, token ids, compressed logits, `result_norm`, PLE tensors where available, exact model/input hashes.
4. Use the validated capture/injection harness for downstream A/B evaluation of real adapters. Zero-control is already bit-exact; random-control mutates logits. No vector-only quality claims.
5. Start a budget-first compact-resident-core distillation feasibility probe: quantify per-domain teacher agreement/KLD/PPL and how much cold teacher traffic would remain, before investing in full conversion/training.

Current blocker: no local BF16 teacher capture/model on this VM; worker-owned captures must be reused first to avoid duplicated huge downloads.
