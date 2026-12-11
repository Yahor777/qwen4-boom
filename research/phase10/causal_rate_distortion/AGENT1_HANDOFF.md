# AGENT1 handoff — DFlash2 execution blockers and acceptance requirements

Acceptance measurements не выполнялись. Это не negative acceptance result; это compatibility BLOCKED.

## Exact blockers

1. `RadixArk/Qwen4-35B-A3B-Dflash2` BF16 Safetensors exact size `790326352` bytes, `has_embed_tokens=false`. Draft не содержит embedding/output head. README требует target model для embedding, output head, tokenizer и chat template.
2. In-tree conversion expects target HF Safetensors через `--target-model-dir`. Full BF16 target download запрещён. Подстановка dequantized tensors из compressed GGUF требует отдельной validation и не является verified published artifact.
3. Local qwen4exp DFlash capture currently uses hc stream mean, while Qwen4 DFlash2 requires mixed attention input capture as in upstream PR33695. Need exact layer index validation for target taps `[19,23,27,31,35]` after converter `+1` mapping.
4. External pooled AL `4.354` на GB300/NVFP4 не transferable to this compressed target, T4 или RX570.

## Required before any acceptance benchmark

- verified draft GGUF with explicit embedding/output-head provenance matching the exact target being tested;
- validated mixed-attention capture semantics in local runtime;
- greedy equivalence/termination control;
- paired measurement on identical prompts for exact-PLE controlled target and Scalar1-PLE target;
- per-domain accepted tokens/step, verification iterations, termination, output equivalence;
- no T4-to-RX570 throughput transfer.

PR33 execution constraint remains relevant: projected verification step `29.006 ms` requires approximately `2.901` accepted tokens/step. Acceptance below that does not meet the execution target even before memory/quality constraints.
