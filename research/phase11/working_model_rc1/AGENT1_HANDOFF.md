# Agent1 handoff — Phase11

## BLOCKER

No integrated target+draft runtime/artifact exists that can load a compact Qwen4-Boom candidate. DFlash2 remains an upstream/runtime integration project, not a validated RC1 component.

Required before Agent4 can evaluate speed/speculation:

1. exact model artifact identity and byte ledger;
2. target/draft GGUF or native packed files with complete SHA256;
3. correct mixed-attention feature capture for compressed target, validated against exact tap references;
4. target-only greedy vs speculative greedy equality on identical prompts;
5. rollback/KV/GDN state tests;
6. per-domain accepted tokens/step, verification iterations, wall time;
7. RX570/Vulkan end-to-end measurement path.

Do not report drafter-only or synthetic-kernel throughput as model throughput.
