# External MTP draft artifacts — 2026-12-14, devin2

Both artifacts are full-vocab standalone draft GGUFs reproducing the q2 baseline recipe of
`/home/ubuntu/models/qwen4-mtp-full-q2k-outiq1-embq2k.gguf` with ONLY the blk40 expert
quantization changed. 31 tensors each. Source BF16 sidecar converted from sparse HF extraction
of the original Qwen4-35B-A3B mtp.* tensors (payload byte-exact vs original shards, extraction
manifest sha256 c5293abf626717d339c4fb8b507f1737485cc29edca571b91a0a874c4405ae9b).

## Variant 1: both experts q3_K
- file: qwen4-mtp-full-q3kexps-outiq1-embq2k.gguf
- sha256: ecc48b17942ba8c68924c4d53c12f2d75fea00da3c7b9d7b3fedf5dd88062db7
- bytes: 664,661,760
- blk.40.ffn_gate_up_exps.weight = Q3_K, blk.40.ffn_down_exps.weight = Q3_K

## Variant 2: asymmetric down q3_K + gate_up q2_K
- file: qwen4-mtp-full-dnq3-guq2-outiq1-embq2k.gguf
- sha256: e6eec2a160518d5d85073bff7c5a4275b265214099dc9971e09dfe0adf531d36
- bytes: 610,135,808
- blk.40.ffn_down_exps.weight = Q3_K, blk.40.ffn_gate_up_exps.weight = Q2_K (unchanged)

## Recipe identical to q2 baseline for all other tensors
token_embd.weight Q2_K (base), output.weight IQ1_S (override),
blk.40.attn_k/q/v/output.weight Q6_K, blk.40.ffn_down/gate/up_shexp.weight Q5_K,
blk.40.hc_attn_down_inject.weight Q8_0, blk.40.hc_attn_up.weight Q6_K,
blk.40.hc_ffn_down_inject.weight Q8_0, blk.40.hc_ffn_up.weight Q6_K,
nextn/hc_head/norm tensors base Q2_K or unquantized as in baseline.
Verified by direct tensor-type dump: 31 tensors, types exactly as above.

## Conversion/quantization commands
1. Extraction: python3 extract_sparse.py (extract_manifest.json; payload-verified)
2. Conversion: python3 convert_qwen4_mtp_sidecar.py qwen4-mtp-sparse-hf ->
   mtp-Qwen4-Mtp-Sparse-Hf-BF16.gguf (BF16, 3,763,551,776 B)
3. imatrix: llama-imatrix -m hybrid_joined.gguf -f runtime/boom_final/eval/mixed_activation_calib.txt
   --process-output -c 512 -ngl 0 (14 chunks; same calib file as baseline provenance;
   NOTE: production trunk has no blk40, so blk40 tensors have no imatrix entries —
   same limitation applies to baseline since iq1_s output override is imatrix-optional
   and K-quants do not require imatrix)
4. Quantize (llama-quantize, llama.cpp build-cpu):
   llama-quantize [OVERRIDES] --imatrix output.imatrix.gguf SRC OUT Q2_K 14
   OVERRIDES = --tensor-type '^output\.weight$'=iq1_s --tensor-type blk.40.attn_k.weight=q6_K
     --tensor-type blk.40.attn_output.weight=q6_K --tensor-type blk.40.attn_q.weight=q6_K
     --tensor-type blk.40.attn_v.weight=q6_K --tensor-type blk.40.ffn_down_shexp.weight=q5_K
     --tensor-type blk.40.ffn_gate_shexp.weight=q5_K --tensor-type blk.40.ffn_up_shexp.weight=q5_K
     --tensor-type blk.40.hc_attn_down_inject.weight=q8_0 --tensor-type blk.40.hc_attn_up.weight=q6_K
     --tensor-type blk.40.hc_ffn_down_inject.weight=q8_0 --tensor-type blk.40.hc_ffn_up.weight=q6_K
   variant1 adds: --tensor-type blk.40.ffn_gate_up_exps.weight=q3_K --tensor-type blk.40.ffn_down_exps.weight=q3_K
   variant2 adds: --tensor-type blk.40.ffn_down_exps.weight=q3_K
   CRITICAL GOTCHA: overrides are regex_search — bare "output.weight" also matches
   blk.40.attn_output.weight and silently requantizes it to iq1_s. The anchored
   '^output\.weight$' pattern is required.

## Caveats
- Quantizer binary is llama.cpp v9-lineage build-cpu, not the integration tree; K-quant
  arithmetic is identical, but metadata strings may differ slightly from baseline.
- imatrix computed on 14 chunks vs baseline 3 chunks (same calib file) — affects only
  iq1_s output.weight marginally and equally in both variants; A/B comparison controlled.
