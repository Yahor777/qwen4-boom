# Phase 10 reproduction

CPU-only; no GPU execution and no full BF16 target checkpoint download.

```bash
cd /home/ubuntu/repos/qwen4-boom
python3 experiments/phase10/dflash_integration/build_phase10_outputs.py
python3 -m pytest experiments/phase10/dflash_integration -q
```

Inputs already committed/copied in this branch:

- `results/phase10/dflash_integration/input_evidence/layer10_expert_compact_capture.npz` from PR34 branch;
- `results/phase10/dflash_integration/input_evidence/CAPTURE_MANIFEST.json`;
- `results/phase10/dflash_integration/input_evidence/DFLASH_GGUF_METADATA_INVENTORY.json`, extracted from HTTP-range GGUF headers/metadata only.

To regenerate GGUF inventory without downloading weights, run `python3 experiments/phase10/dflash_integration/extract_gguf_metadata.py`; it performs HTTP range requests for the initial metadata of:

- `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`
- `foobarbif/Qwen4-35B-A3B-DFlash2-GGUF/dflash2-Qwen4-35B-A3B-Q8_0.gguf`

Upstream source inspection used llama.cpp PR33695 commit `a659fb2e6` and parent chain. Local hardware validation requires running `research/phase10/dflash_integration/LOCAL_MICROBENCH.ps1` on the Ryzen5600+RX570 machine and returning the generated CSV. Until then all RX570 execution evidence is BLOCKED.
