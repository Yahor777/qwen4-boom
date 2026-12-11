# Phase 8 reproduction — width-adaptive MoE oracle

## Входы

- Repository branch: `devin/phase8-width-adaptive`.
- CPU only. GPU не используется.
- Original HF checkpoint используется только через HTTP range slices: `Qwen/Qwen4-35B-A3B`, revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`.
- Полный checkpoint не скачивается.
- Activation capture: локальный patched `llama.cpp` build `build-cpu/bin/llama-imatrix` с `experiments/llama_cpp_activation_dump.patch`.
- Capture model paths совпадают с Phase 6/7 setup:
  - `/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
  - `/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf` как existing second-shard substitute.

Важно: capture даёт real routed hidden-state inputs для local GGUF research model. Expert weights в oracle — pinned original BF16 HF slices. Это не full-BF16 end-to-end teacher forward; ограничение явно записано в `DATA_AUDIT.json`.

## Canonical capture

```bash
cd /home/ubuntu/repos/qwen4-boom
OUT_DIR=/home/ubuntu/repos/qwen4-boom/data/phase8_activation_dump_full \
CHUNKS=28 MAX_PER_TENSOR=14336 THREADS=8 \
bash experiments/phase8/width_adaptive/capture_width_activations.sh
```

Фактический canonical capture содержит 27 полных chunks = 13,824 rows, потому что corpus tokenization gives 14,334 tokens and `floor(14334/512)=27`. На этой машине capture занял около 4.3 минуты и создал около 12 GB local ignored data. Chunk-start rows `0,512,...,13312` исключаются из splits conservatively, потому что llama.cpp may replace первый token каждого chunk with BOS.

## Oracle screen

```bash
cd /home/ubuntu/repos/qwen4-boom
PYTHONPATH=src:. python3 experiments/phase8/width_adaptive/run_phase8_width_oracle.py \
  --activation-dump data/phase8_activation_dump_full
```

Canonical artifacts are written to `results/phase8/width_adaptive/`:

- `OUTPUT_SPECTRA.npz`
- `CHANNEL_GRAM.npz`
- `RANK_ORACLE.csv`
- `WIDTH_RATE_DISTORTION.csv`
- `TOKENWISE_ERRORS.csv`
- `SELECTED_CHANNELS.npz` (explicitly empty/status-only because STOP fired)
- `PHYSICAL_LAYOUT.json`
- `DATA_AUDIT.json`
- `EXPERT_SUMMARY.csv` (additional compact diagnostics)

## Input resolution

The oracle prefers self-contained `capture_corpus.txt`, `capture_corpus.txt.domains` and `capture_tokenizer.json` beside the activation dump when present. It validates corpus/domain-label sha256 values against `capture_manifest.json` when available. If no tokenizer is supplied or co-located, it fetches the small `tokenizer-compat/tokenizer.json` metadata file from the pinned HF revision into the HF cache; no full checkpoint download is needed.

## Tests

```bash
cd /home/ubuntu/repos/qwen4-boom
PYTHONPATH=src:. pytest -q tests
```

Phase 8 unit tests verify:

1. width112/width128 accounting exactly matches the user reference values;
2. the implicit covariance spectrum matches direct SVD on random matrices;
3. calibration projection error matches the Eckart–Young tail on training data.

## Split/leakage protocol

Token-to-document boundaries use exact tokenizer byte offsets from full-corpus tokenization, not approximate per-line token counting. Because llama.cpp resets KV context at chunk boundaries, the canonical split is contamination-conservative: documents crossing chunk boundaries are excluded and whole independently reset chunks are assigned to calibration/validation/test as indivisible units. This is stricter than document-only splitting and prevents calibration activations from attending to held-out documents earlier in the same chunk. Validation/test are not used for expert selection, covariance/spectrum estimation, projection directions or tuning.

Strict document-count sufficiency is reported separately from raw slot-count sufficiency in `RANK_ORACLE.csv`. Even the full corpus does not provide more independent documents than ranks 64–384 in every evaluation split, so positive low-rank evidence would remain BLOCKED. In this run the oracle errors are large enough that the conclusion is a negative screen rather than a positive deployability claim.
