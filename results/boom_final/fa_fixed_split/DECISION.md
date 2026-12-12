# DECISION: fixed-split flash attention prototype

PASS for prototype batch-invariant attention exactness; INCONCLUSIVE for speed/MTP. Recommendation: NEEDS_DOWNSTREAM behind default-off `GGML_CPU_FA_FIXED_SPLIT`.

## Mechanism

Default prefill uses tiled attention while long decode uses split-KV attention whose chunk boundaries depend on total KV length and thread count. Equal token positions can therefore use different online-softmax reduction boundaries in prefill and decode. The prototype uses fixed 64-token KV chunks for all batch shapes, computes chunk partials independently, and merges them in ascending chunk order through one shared noinline merge helper. Masked future-only chunks produce empty partials and do not change the arithmetic, so row numerics no longer depend on how many future tokens happen to be present in the prefill batch.

## Evidence

- Long natural prompts 704/743: exact 2/2 in two independent server runs, including the shared-merge build.
- Direct long bitwise harness: fresh768 versus misaligned `1+767` continuation gives `0/248320` mismatched logits on both AVX512 and AVX2 builds.
- Short direct boundary 1: `0/248320` bitwise equal at NTH1, NTH8 and NTH12.
- Patch dry-run applies cleanly: sha256 `fa169fd26f80fecf32f5278f40041011195bc39295ba9f5edfee50b13f340f8d`.

## Preliminary speed, cloud only

Pinned AVX2 NTH12 repeated medians after 768-token prefill show no large single-token penalty: batch1 scans are default 68.372 ms, exactfull 67.395 ms, fixedsplit 67.486 ms. Verification-like scans scale substantially with width: batch2 default 107.391 ms versus fixedsplit 111.483 ms; batch3 default 146.494 ms versus fixedsplit 149.557 ms. Thus exactness infrastructure is near decode cost parity, but multi-token verification remains expensive. These are cloud diagnostics only, not Ryzen/RX570 or speed proof.

## Cost and limitations

Partial storage is `n_q_heads*n_kv_chunks*(2+DV)` floats, so memory grows linearly with context. Observed compute buffer at context 768 is 64.53 MiB. No 128K, Vulkan, sampling, or integrated-MTP validation is claimed here. Prefill is still reference-style row chunking rather than a fast batch-invariant tiled kernel. Force-invariant tiled MM/MMID is not viable as-is: AVX2 short decode is about 299 ms/token versus 64 ms/token with the disable-based exact configuration. Efficient small-batch bitcompatible matmul kernels remain open. Keep the flag default OFF.
