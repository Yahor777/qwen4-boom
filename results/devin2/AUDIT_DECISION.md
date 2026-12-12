# Devin2 audit + methodology decision — 2026-12-12

worker_role: devin2_quality_compression
session: devin-658de5e8a9964c75a1c86004c276bc61
branch: devin/boom-worker-quality-r1 (base PR55 d639b0d)

## Resource verification (contract item)

- Cloud VM measured: 32 vCPU, 125 GiB RAM, 480 GB free disk, NVIDIA Tesla T4 15360 MiB.
- No paid/priority resources spawned. No spawn tool used. Work confined to this session VM.
- This is the first team machine where the full BF16 teacher fits: text weights 110.02 GB
  (measured from safetensors headers) vs 123 GiB available RAM; inference via mmap, no full RAM load.
- ORIGINAL_BF16_PREFLIGHT.json documents the previous VM was BLOCKED for BF16 (31 GiB RAM):
  all pre-existing activation captures were surrogate/quantized-runtime, not BF16 teacher.

## BF16 teacher artifact verification

- Source: unsloth/Qwen4-35B-A3B-GGUF BF16 shard triple (36,113,704,416 + 35,736,365,888 + 40,960,917,696 bytes).
- Cross-check against original Qwen/Qwen4-35B-A3B safetensors @c93e56b8:
  - blk.0.ffn_gate_exps blk.10/20/39 same: byte-EXACT (bf16, after documented ggml layout reshape)
  - blk.10/20/39 ffn_down_exps: byte-EXACT
  - token_embd: byte-EXACT
  - ffn_gate_inp (router): stored as F32 in GGUF (lossless upcast from bf16), values verified consistent
    via recomputation check below, not byte identity.
  - evidence: results/devin2/gguf_verify.json + validate capture recomputation.

## Capture validation (results/devin2/capture)

- Patched llama-imatrix (devin2 capture hook, pinned llama.cpp 59b716523) dumps per-token expert
  input x (slot0 of MUL_MAT_ID src1), full top8 expert ids, and runtime router logits per layer.
- Validation on smoke capture: recomputing logits = x @ router^T in fp32 matches dumped runtime
  logits max-abs-err 5.2e-06 (rel 5.2e-07); captured ids exactly equal top8 of dumped logits
  for all 1536 smoke rows. Capture is position-aligned and numerically consistent.
- Corpus: 34 documents, 6 domains (en/ru/pl/python/math/json_tool), each document wholly
  assigned to train/val/test (document-disjoint, TRUNC_MANIFEST.json). 768 tokens/doc truncation.
  Wiki titles disjoint from phase2b/phase8 corpora titles; overlap spot-check pending.

## Legacy MRCA pilot audit (run_mrca_l10_exact_pilot.py @812529d) — confirmed defects

1. up/down lists not mutually exclusive: upgrade pool = all 256, downgrade pool = eligible set;
   overlap possible in every method incl. random control. Byte ledger invalid when overlapping.
2. eligibility asymmetry: downgrade requires >=32 train assignments, upgrade unrestricted.
3. greedy_select ignores prefer='damage': downgrades selected by most-negative marginal,
   i.e. train-noise cancellation exploitation, not least-damage conservative choice.
4. raw global softmax weights p_e used as mixture weights; qwen4exp runtime uses norm_w
   (p_e/sum_top8) [coordinator evidence 2026-12-12]. Objective mismatch.
5. contiguous chunk split, not document-disjoint.
6. activations surrogate (quantized runtime), not BF16 teacher.
Decision: legacy MRCA-vs-independent rankings NOT reusable; full rebuild with fixes 1-6.

## Methodology locks for devin2 pilot

- exact ggml q2_K/q3_K/q4_K packed bytes (quant_roundtrip_tool vs pinned ggml; tool verified:
  q3_K row bytes match ggml_row_size, dequant roundtrip consistent).
- same-byte exact ledger: upgrades q3->q4 balanced by downgrades q3->q2 within byte_err minimized.
- exact marginal 2<r,d>+||d||^2 on train rows only; independent control identical budget.
- rare experts: min-32-train-assignment eligibility for BOTH up and down candidacy.
