# Next steps after Phase 1

## Immediate blockers

1. **GPU driver unavailable**: the T4 is visible on PCI but `nvidia-smi` is missing.  Decide whether to install the driver session-only or encode it in the environment blueprint.  Do not design conclusions around GPU performance until measurements exist.
2. **No full-model quality baseline**: tensor-level compression error is not enough.  A practical baseline inference path is required before approximate compression can be accepted or rejected.

## Recommended Phase 2 scope

### A. Exact compression container

Build a small random-access exact codec for BF16 tensors:

- static or adaptive entropy coding over uint16 symbols;
- compare Huffman, ANS/rANS, and bit-plane plus entropy coding;
- include tensor-level dictionaries/metadata in byte accounting;
- measure decode throughput and latency, not just compressed size;
- preserve row/expert random access;
- prove byte-exact reconstruction with SHA-256.

Success criterion: approach measured entropy ratios without making decode cost dominate inference memory bandwidth.

### B. N-gram-first structural research

N-gram embeddings are 38.187 GiB, so they are the dominant non-expert research target.

Cheap falsification experiments:

1. frequency-aware n-gram row pruning using corpus-derived counts;
2. bigram/trigram separation and head-wise compression;
3. row norm/sparsity/importance distribution;
4. product quantization with larger codebooks and activation-weighted error;
5. hash-family-aware predictors rather than raw index-only predictors;
6. SSD random-row access cost at realistic queue depths.

Success criterion: compress or remove a large fraction of n-gram storage while preserving measured model quality.

### C. Expert pruning/merging with quality feedback

Tensor-level expert redundancy was weak, but that does not eliminate functional redundancy.  Evaluate:

- expert activation frequencies;
- output-sensitive merging;
- pruning low-importance experts;
- calibration-aware quantization per expert group;
- full-model logit/KL/perplexity impact.

Success criterion: significant byte reduction at negligible measured quality loss, not merely low parameter count.

### D. Baseline inference and evaluation harness

Before claiming approximate compression quality:

1. select a feasible runtime (llama.cpp/GGUF, vLLM, or a custom research loader);
2. evaluate baseline perplexity/logits on held-out text;
3. measure accepted tokens/s rather than raw forward passes;
4. separately measure MTP enabled/disabled;
5. include code, math, multilingual and long-context probes.

### E. Hardware-aware kernel research

Do not assume direct-LUT execution is fast.  Compare:

- optimized dense GEMV/GEMM;
- quantized integer dot products;
- bit-serial or bit-plane arithmetic;
- gather-based dictionary execution;
- CPU AVX2/AVX-512 implementations;
- Vulkan implementations appropriate for RX 570/Polaris.

### F. Performance-model refinement

Replace assumptions with measurements:

- SSD sequential and random read bandwidth;
- RAM bandwidth;
- PCIe transfer bandwidth;
- kernel launch overhead;
- cache hit rates under expert routing;
- n-gram random row reads;
- output-head memory traffic.

## Explicitly deprioritized after Phase 1

- generic byte delta coding;
- block deduplication;
- exact compression as the sole path to <=10 GB;
- dense-residual co-compute;
- naive index-only n-gram predictors;
- claims that LUT execution is inherently fast.

## Decision gate for the <=10 GB target

Continue pursuing the original <=10 GB complete-capability target only if Phase 2 demonstrates at least two of the following with measured quality preservation:

1. n-gram storage can be reduced by more than 5×;
2. routed experts can be reduced below about 5–6 GB total;
3. token/output embeddings can be compressed or restructured without dominating the budget;
4. accepted-token throughput can avoid reading most compressed bytes per generated token.

Without those, the evidence favors redefining the target as a smaller approximate derivative rather than a complete capability-preserving model.
