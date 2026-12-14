# DFlash2 acceptance — precise BLOCKED report

Классификация: **BLOCKED before GPU execution**. Ни одна speculative acceptance measurement не запускалась; GPU budget не расходовался на DFlash2.

## Проверенные artifacts

- Draft: `RadixArk/Qwen4-35B-A3B-Dflash2`, BF16 Safetensors, exact HTTP content length `790326352` bytes.
- Config: `DFlash2DraftModel`, 5 causal GQA layers, hidden 2048, 16 query heads / 2 KV heads, sliding window 2048, block size 8, target layer taps `[19, 23, 27, 31, 35]`, selector rank 256/top-k 16, `has_embed_tokens=false`, mask token id 248077.
- README прямо требует target model для embedding, output head, tokenizer и chat template.

## Exact blockers

1. **Published draft artifact is not a standalone servable draft.** Its checkpoint is about 395M BF16 parameters and `has_embed_tokens=false`; one target embedding table alone has `248320*2048=508559360` parameters. Therefore embedding/output head are not in the draft checkpoint. The in-tree DFlash conversion path expects `--target-model-dir` with target HF Safetensors to inject those tensors. Downloading the full BF16 target checkpoint is explicitly prohibited, and substituting dequantized IQ3/Q6 tensors from the controlled GGUF would be an unvalidated semantic replacement rather than the published compatible artifact.

2. **Local qwen4exp runtime capture semantics do not match the Qwen4 DFlash2 draft.** Upstream PR33695 adds/describes capture of the mixed attention input for Qwen4-35B-A3B. The local research fork's existing DFlash infrastructure captures the hyperconnection stream mean through the boolean `embeddings_layer_inp` mechanism. Correct integration requires changing context parameter representation, graph capture, extraction ordering and speculative wiring, then validating exact layer indices `[20,24,28,32,36]` after the converter's `+1` transformation. This is not a bounded drop-in integration in the available research fork, especially because upstream PR33695 is open and merge-conflicted.

3. **No compatible target/draft pair is therefore available for measurement.** External pooled acceptance length 4.354 was measured on a GB300/NVFP4 serving stack at long context/concurrency and is not evidence for this compressed IQ3_XXS+PLE surrogate, Tesla T4, or RX570.

## Consequence

`DFLASH_ACCEPTANCE.csv` is intentionally absent because no valid paired acceptance measurement exists. Reporting acceptance from an incorrectly captured hidden-tap stream or a reconstructed embedding/head would create false precision. The remaining GPU budget was preserved for causal Value-recovery measurements.

## Minimum unblock requirements

- Publish or construct a verified draft GGUF whose embedding/output head provenance exactly matches the target being verified.
- Backport and validate Qwen4 mixed-attention layer capture semantics from PR33695 in the local fork, including layer-index alignment and a greedy equivalence control.
- Only then measure bounded paired acceptance on: exact-PLE controlled target, Scalar1-PLE target, and any future CPU candidate that passes screening.
