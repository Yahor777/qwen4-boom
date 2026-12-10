# Phase 11 reproduction — expert knowledge redistribution (EWU)

CPU-only. Do not use GPU. Do not download the full BF16 checkpoint; the pipeline
fetches only pinned first-dim expert slices from `Qwen/Qwen4-35B-A3B` revision
`e45bb9529f2e6c3f4c2c91984926a3e1619f296d` through `HfStreamingCheckpoint`.

## Inputs

- activation capture `data/phase8_activation_dump_full` (self-describing via
  `capture_manifest.json`; corpus/domain labels sha256-validated);
- document-disjoint calibration/validation/test splits inherited from Phase 8
  (chunks assigned indivisibly; boundary-crossing documents excluded);
- calibration is further split into calfit (85%) and calhold (15%) by whole
  512-row chunks (chunk-indivisible, so attention context cannot leak holdout
  text into fit rows sharing a chunk); hyperparameters use calhold only.
  Validation/test never fit anything.

## Runs

Recovery screen (methods A/B/C, selections influence/frequency/coverage, k 120/64):

```bash
PYTHONPATH=src:. python3 experiments/phase11/expert_redistribution/run_phase11_ewu.py \
  --methods A,B,C --outdir results/phase11/expert_redistribution
```

Nonlinear screen (methods D/E with Adam snapshots):

```bash
PYTHONPATH=src:. python3 experiments/phase11/expert_redistribution/run_phase11_ewu.py \
  --selections influence --methods D,E --adam-steps 100 \
  --outdir results/phase11/expert_redistribution_de
```

Physical quantized candidate + packing + codec vectors:

```bash
PYTHONPATH=src:. python3 experiments/phase11/expert_redistribution/run_phase11_physical.py \
  --selection influence --k 120 --method B --bits-list 2,4 --pack
```

Streaming packer smoke (bounded slice):

```bash
python3 experiments/phase11/expert_redistribution/pack_moe_streaming.py --layers 10 --k 120 --bits 2
```

Tests:

```bash
PYTHONPATH=src:. pytest -q tests/test_phase11_expert_redistribution.py
```

## Outputs

- `results/phase11/expert_redistribution/EWU_RECOVERY.csv` — per config/split relative L2
- `results/phase11/expert_redistribution_de/EWU_RECOVERY.csv` — D/E incl. per-step snapshots
- `results/phase11/expert_redistribution/MOE_PARETO.csv` — physical quantized rate-distortion
- `results/phase11/expert_redistribution/MOE_CANDIDATE.json` — candidate spec
- `results/phase11/expert_redistribution/packed_l*_*/` — real packed MQE1 expert bytes
- `results/phase11/expert_redistribution/CODEC_TEST_VECTORS.npz`
- `results/phase11/expert_redistribution/DATA_AUDIT.json`

## Interpretation rules

- `calfit`/`calhold` are calibration-internal; scientific conclusions use validation/test.
- Adam fit loss near zero with high validation error is memorization evidence, not quality.
- All errors are relative L2 of the student routed mixture vs exact original mixture
  at teacher inputs (F_student(x_teacher) vs F_teacher(x_teacher)).
