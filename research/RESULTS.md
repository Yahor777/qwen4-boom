# Phase 1 results and final report

Status: **tensor-level research completed**.  Full-model inference quality was **not** evaluated because the complete checkpoint was intentionally not downloaded and the VM GPU driver is unavailable.  All quality-sensitive compression statements below are therefore tensor-level unless explicitly labeled exact byte compression.

## 1. Actual environment resources

The research VM had 8 Xeon Platinum 8259CL cores, 31 GiB RAM, 112 GiB free root disk, AVX2/AVX-512, working network access, and a visible Tesla T4 PCI device whose driver was not installed.  No CUDA/GPU benchmark is claimed.  Full details: `research/ENVIRONMENT.md`.

## 2. Model architecture and exact sampled tensor inventory

The official BF16 checkpoint at revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d` contains:

- 1,466 tensors;
- 56.823B scalar parameter elements;
- 113,646,523,896 bytes / 105.842 GiB payload;
- 60.000 GiB main routed experts;
- 38.187 GiB n-gram embeddings/PLE;
- 0.832 GiB vision;
- 1.599 GiB dedicated MTP tensors.

A streaming range-request reader inspected all safetensors shard headers without downloading the complete model.  Exact per-tensor shapes, dtypes, byte extents and file placements are in `results/tensor_inventory.csv`.  Architectural details are in `research/MODEL_ARCHITECTURE.md`.

## 3. Lossless compression measurements

Representative BF16 byte samples totaling 32 MiB were measured.  Key exact results:

- raw zstd-3 ratios: **0.777–0.805**;
- raw zstd-19 ratios: **0.767–0.798**;
- bit-plane-separated zstd-9 ratios: **0.695–0.748**, excluding container metadata;
- zero-order uint16 entropy ratios: **0.654–0.690**;
- exact static Huffman ratios including explicit metadata: **0.675–0.688** on representative samples;
- delta coding made compression worse;
- 4 KiB block deduplication found no useful duplicate blocks.

All final exact transforms were roundtrip-verified by byte equality/SHA-256.  Raw details: `results/compression_audit.json`, `results/huffman_u16_audit.json`.

## 4. Cross-expert structural redundancy measurements

Eight seeded experts from layer 0 were sampled for both `gate_up_proj` and `down_proj`.

- Pairwise cosine similarity was near zero: absolute mean approximately **0.00069–0.00086**.
- Mean-expert prediction left relative Frobenius error about **0.935**.
- Raw expert zstd compression and mean-expert residual compression were nearly identical, so predicting one expert from the mean did not create a useful compressed residual.

Interpretation: no cheap global expert-copy or mean-structure redundancy was found.  This is tensor-level evidence, not a proof that semantically useful expert merging is impossible.

## 5. Factorization and dictionary results

### Factorization

- Independent randomized-SVD rank 128 still had mean relative error **0.739** for sampled `down_proj` and **0.786** for sampled `gate_up_proj`.
- Shared-input/shared-output bases were generally worse than independent factorization at the same rank.
- Compressed residual bytes remained about 77.5% of raw residual bytes.  Adding them usually erased all factorization savings.
- The co-compute identity was numerically validated, but dense residual execution required **1.047×** the direct FLOPs and was slightly slower in measurement.

### Dictionary execution

Measured single-expert additive vector quantization:

- best compression/error tradeoff without residuals: block size 4, two stages, size ratio **0.244**, relative error **0.115**;
- smaller ratios had much larger tensor error;
- direct LUT execution was **15×–97× slower** than optimized dense CPU matrix multiplication in the measured microbenchmarks.

Details: `results/expert_structure.json`, `results/dictionary_execution.json`.

## 6. N-gram compression results

A reproducible sample of 4,096 rows from n-gram shard 0 showed:

- no duplicate rows;
- exact zstd-3 ratio about **0.777**;
- zero-order uint16 entropy ratio about **0.654**;
- exact Huffman ratio including metadata about **0.688**;
- product quantization subdim 16: ratio **0.096**, relative error **0.692**;
- low-rank rank 64: optimistic full-table ratio **0.500**, relative error **0.652**;
- tiny learned index predictor: only **1.7%** variance reduction and essentially no compressed-residual improvement.

Details: `results/ngram_compression.json`.

## 7. Actual measured GPU microbenchmarks

None.  The VM exposes a Tesla T4 PCI device, but `nvidia-smi` is absent because the driver is not installed.  Phase 1 therefore includes only:

- CPU/NumPy microbenchmarks for dictionary execution;
- CPU timings inside compression/factorization experiments;
- analytical hardware upper-bound modeling.

This limitation is explicit and no T4/RX570 performance is claimed as measured.

## 8. Best measured Pareto configurations

A machine-readable portfolio is in `results/pareto_portfolio.json` and `results/pareto_candidates.csv`.  The size/quality frontier is dominated at the extremes by:

| representation | size ratio | tensor-level relative error | category |
|---|---:|---:|---|
| shared-input rank 8, no residual | 0.005 | 0.992 | APPROXIMATE |
| additive VQ block16, one stage | 0.034 | 0.758 | APPROXIMATE |
| additive VQ block8, one stage | 0.064 | 0.576 | APPROXIMATE |
| additive VQ block4, one stage | 0.123 | 0.327 | APPROXIMATE |
| additive VQ block4, two stages | 0.244 | 0.115 | APPROXIMATE |
| static Huffman u16 | 0.675 | 0.0 | EXACT |

There is no measured configuration that is simultaneously near 10 GB, fast, and demonstrably quality-preserving.

## 9. Estimated full-model size, with uncertainty

Uniform extrapolation is uncertain because tensor statistics vary and real formats need metadata/random access.  Nevertheless:

- exact zstd-like full-checkpoint estimate at 0.78: about **82.6 GiB**;
- exact Huffman-like full-checkpoint estimate at 0.675: about **71.4 GiB**;
- idealized zero-order entropy at 0.654: about **69.2 GiB**;
- hypothetical uniform 4-bit core text model excluding vision/MTP: about **25.9 GiB**;
- hypothetical uniform 2-bit core text model excluding vision/MTP: about **12.9 GiB**.

Reaching 10 decimal GB for the core text BF16 checkpoint requires about **9.0%** of the original bytes, equivalent to approximately **1.44 bits per original BF16 element** before metadata.  Existing Unsloth `UD-IQ1_S` GGUF totals about **19.811 GiB**, which is independent evidence that the current architecture does not trivially fit in 10 GB even with extreme quantization.

## 10. Disproven hypotheses

Phase 1 evidence disproves or strongly weakens these cheap hypotheses:

1. Exact lossless compression alone can reach <=10 GB.
2. Delta coding improves compressibility of these weights.
3. Block deduplication provides meaningful savings.
4. Routed experts have strong mean/shared low-rank redundancy exploitable without large tensor error.
5. Dense-residual co-compute reduces arithmetic cost.
6. LUT execution is automatically faster than dense matrix multiplication.
7. N-gram embeddings have easy low-rank/product-quantization/index-predictor structure at acceptable tensor error.
8. Existing community GGUF practice already demonstrates a <=10 GB complete standalone variant; measured sizes say otherwise.

## 11. Hypotheses deserving further development

1. A production static/conditional entropy coder close to the measured 0.65–0.69 exact-compression regime, with random access.
2. Architecture-aware n-gram pruning, frequency-aware truncation, swapping, retraining, or replacement.
3. Expert pruning/merging evaluated through full-model quality, not merely tensor error.
4. Mixed-precision quantization with calibration and full-model evaluation.
5. Output-head/vocabulary compression or approximate logits with measured generation impact.
6. Vulkan/CPU low-bit kernels designed around memory traffic rather than naive gather LUTs.
7. MTP-aware speculative execution, because accepted-token cost may differ from raw token-step cost.

## 12. Whether the 10 GB target remains plausible

For a **complete standalone text model preserving original capabilities**, the <=10 GB target is **not plausible based on Phase 1 evidence**.

Exact compression is at least an order of magnitude too weak.  Approximate compression can reach the byte scale only by entering roughly 1–2 bit/weight territory, but the measured tensor error of simple methods is large and no full-model quality evidence exists.  The n-gram embedding system alone is 38.187 GiB in BF16 and is not adequately compressed by the simple structural methods tested.

A <=10 GB derivative may still be possible if the research goal changes to permit n-gram removal/pruning/retraining, substantial quality loss, or architectural replacement.  That is a different claim and must be evaluated through full-model benchmarks.

## 13. Exact commands to reproduce results

```bash
python3 -m pip install --user -r requirements.txt
export PYTHONPATH=src

python3 -m pytest -q tests

python3 experiments/collect_inventory.py
python3 experiments/compression_audit.py --no-lzma
python3 experiments/huffman_u16_audit.py
python3 experiments/expert_structure.py --num-experts 8 --max-rank 128
python3 experiments/dictionary_execution.py
python3 experiments/ngram_compression.py
python3 experiments/performance_modeling.py
python3 experiments/pareto_portfolio.py
```

The scripts cache small metadata and selected tensor slabs in `data/hf_cache`.  Delete that directory to force fresh range downloads.  No complete model download is required.

## 14. Git commit identifier

The commit identifier is the repository `HEAD` containing this report; inspect it with:

```bash
git rev-parse HEAD
```

The final response for this Phase 1 run also records the exact commit hash because a commit cannot contain its own hash.

## 15. Proposed next research phase

Phase 2 should be narrower and evidence-driven:

1. build a small exact random-access entropy container for selected tensors and measure decode cost;
2. obtain GPU/Vulkan benchmark capability before designing runtime kernels;
3. run baseline inference on a practical quantized artifact if feasible, then measure logit/perplexity deltas;
4. focus structural research on n-gram embeddings because they are 36% of the checkpoint;
5. evaluate expert pruning/merging by model quality rather than Frobenius error alone;
6. explicitly model accepted tokens per second with and without MTP rather than raw token-step throughput.
