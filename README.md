# Qwen4-Boom — current status: PARTIAL / NO_RELEASE_GO

The current integration branch is `devin/boom-final-gpu` and the user-facing reproduction instructions are in `research/boom_final/REPRODUCE.md`. The best fallback package is release `boom-final-20261212-c` (19,761,910,616 model bytes including mmproj). It is runnable only as a guarded direct-I/O streamed-expert diagnostic through `start.ps1`; legacy `smoke.ps1`, `run.ps1`, and `validate_strict_rx570.ps1` are fail-closed by default because they are incomplete or unsafe launch paths.

This is not a final accepted model: strict RAM/VRAM/SSD/CPU/speed/quality/context/concurrency gates are not jointly met. The measured speed on RX570 streamed diagnostics is only about 2.2-2.3 tok/s, far below 100 accepted output tok/s. Quality is close but not near/noninferior to the BF16 teacher, and long context plus ten active concurrent requests remain unproven under strict memory. See `results/boom_final/RELEASE_DECISION.md`, `results/boom_final/FINAL_STATUS_REPORT_RU.md`, and `results/boom_final/FINAL_ACCEPTANCE_MATRIX.json` for the current evidence boundary.

The remainder of this file is primarily an archived Phase 1 compression-research summary. It is useful as negative evidence about weak compression hypotheses, but its hardware notes and quick-start instructions are not the current final runtime procedure.

---

# Qwen4-Boom — Phase 1: Extreme Neural Compression Research

This repository contains a reproducible Phase 1 research toolkit for investigating whether `Qwen/Qwen4-35B-A3B` can be represented much more compactly without hidden quality loss.

The work here is deliberately **not** a production inference engine.  It is a set of bounded measurements, mathematical tests, and evidence-backed conclusions intended to reject weak compression hypotheses before large implementation effort is spent on them.

## Headline Phase 1 findings

1. The official BF16 checkpoint payload is **105.842 GiB** across 1,466 tensors and **56.823B parameters**.  The main non-n-gram language model is almost exactly 35B parameters; n-gram embeddings add 20.501B parameters.
2. Routed experts dominate storage: **60.000 GiB (56.69%)**.  N-gram embeddings are second: **38.187 GiB (36.08%)**.
3. Exact lossless compression of representative BF16 tensors is real but limited: zstd-3 encoded samples at about **0.777–0.805 of original size**.  Bit-plane-separated zstd reached about **0.695–0.748**, before container metadata.  This is far from the roughly 10× reduction implied by the 10 GB target.
4. Cross-expert tensor structure in the sampled layer was weak: pairwise expert cosine similarity was near zero, and mean-expert prediction left about **93.5% relative error**.
5. Low-rank/shared-subspace approximations were also weak at tensor level.  Even rank-128 shared bases left roughly **0.83–0.91 relative Frobenius error** for sampled expert matrices.  Once compressed residuals were included, total size usually approached or exceeded the original size.
6. Direct dictionary/LUT execution compressed bytes in approximate mode, but measured CPU execution was **15×–97× slower** than optimized dense matrix multiplication in these microbenchmarks.  This hypothesis cannot be assumed faster without a very different kernel implementation.
7. N-gram embeddings did not reveal cheap structure in the bounded sample: no duplicate rows, low-rank error remained high, product quantization caused large error, and a small learned index predictor reduced residual compressed size by only about **0.004%**.
8. Existing community GGUF evidence is consistent with the difficulty: Unsloth `UD-IQ1_S` totals about **19.811 GiB**, and its second shard is byte-identical across several low-bit variants.  The n-gram/embedding side is therefore a central storage problem, not a side detail.
9. The <=10 GB standalone target remains **not plausible with the evidence collected in Phase 1** if all original capabilities are preserved.  It is not ruled out for a quality-losing, architecture-changing, or n-gram-pruned derivative, but that is a different research claim.

## Repository layout

- `src/qwen4boom/` — reusable streaming, compression, and performance-model library code.
- `experiments/` — reproducible experiment entry points.
- `tests/` — exactness and correctness tests.
- `results/` — raw numerical outputs as JSON/CSV.  Large payloads are not committed.
- `research/` — audit, architecture, mathematical analysis, findings, references, and next steps.
- `benchmarks/` — reserved for later kernel/inference benchmarks.
- `data/` — local caches; intentionally excluded from Git.

## Quick start

```bash
python3 -m pip install --user -r requirements.txt
export PYTHONPATH=src
python3 -m pytest -q tests
```

Run the Phase 1 experiments:

```bash
PYTHONPATH=src python3 experiments/collect_inventory.py
PYTHONPATH=src python3 experiments/compression_audit.py --no-lzma
PYTHONPATH=src python3 experiments/expert_structure.py --num-experts 8 --max-rank 128
PYTHONPATH=src python3 experiments/dictionary_execution.py
PYTHONPATH=src python3 experiments/ngram_compression.py
PYTHONPATH=src python3 experiments/performance_modeling.py
```

The streaming reader uses HTTP range requests.  It downloads only selected tensor slabs and caches them in `data/hf_cache`; it does not require downloading the complete checkpoint.

## Quality terminology

The project keeps three categories separate:

- **EXACT** — original tensor bytes are perfectly recoverable and verified by byte comparison/SHA-256.
- **DISTRIBUTION-PRESERVING** — output distribution is preserved by a mathematically correct execution method.
- **APPROXIMATE** — quality must be established numerically or empirically.

No approximate method in this repository is described as lossless.

## Current hardware limitation

The VM has a Tesla T4 device visible on PCIe, but the NVIDIA driver is not installed (`nvidia-smi` is unavailable).  Consequently Phase 1 contains CPU microbenchmarks and analytical performance envelopes, not measured GPU kernel results.  This is recorded in `research/ENVIRONMENT.md` and `research/NEXT_STEPS.md`.

## Important constraint

Never commit model weights, checkpoint shards, large caches, secrets, or large binary artifacts.  The `data/` directory is excluded by `.gitignore`.
