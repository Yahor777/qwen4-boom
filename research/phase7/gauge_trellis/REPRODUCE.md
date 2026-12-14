# Phase 7 reproduction

## Environment

CPU only. GPU not used and not required. Tested with Python + PyTorch CPU in the session VM.

Pinned model:

- `Qwen/Qwen4-35B-A3B`
- revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`

The full checkpoint is not downloaded. Expert/router tensors are fetched by HTTP range reads into the existing bounded cache under `data/phase5_hf_cache`.

Upstream trellis implementation:

- repository `https://github.com/ShinMegamiBoson/lookatmyquant`
- local inspected commit `2d6dfc6528898fd09ed922d2edaad30aa6333cf4`
- trellis table `cache/codes/trellis_L12_k1_T256_s0_ema.pt`
- table sha256 `cc851ed258c7a7a82ff28b00bacba0c93469608904ded3670815fa04ec08cde7`

Clone/checkout example:

```bash
git clone https://github.com/ShinMegamiBoson/lookatmyquant /home/ubuntu/repos/lookatmyquant
git -C /home/ubuntu/repos/lookatmyquant checkout 2d6dfc6528898fd09ed922d2edaad30aa6333cf4
```

The upstream package expects a SmolLM2 config at import time. For codec-only CPU reproduction, only the small `config.json` was placed in the Hugging Face cache; no SmolLM2 weights are needed.

## Exact command

From the repository root:

```bash
OPGRAPH_DEVICE=cpu python3 experiments/phase7/gauge_trellis/run_phase7_screen.py \
  --layers 0 10 20 39 \
  --experts-per-layer 4 \
  --trellis-experts 1 \
  --trellis-layer -1 \
  --lookatmyquant /home/ubuntu/repos/lookatmyquant
python3 experiments/phase7/gauge_trellis/make_phase7_deliverables.py
PYTHONPATH=src:. pytest -q tests/test_phase7_gauge_trellis.py
```

Observed bounded runtime in this session: about 137 seconds for measurements. Observed test result: 6/6 passed for phase7 tests; 29/29 passed for the full test suite.

## Inputs

- activations: `data/phase5_activation_dump_test`
- corpus: `experiments/phase6/entropy_expert_coding/mixed_activation_corpus.txt`
- exact domain labels: `experiments/phase6/entropy_expert_coding/mixed_activation_corpus.txt.domains`
- tokenizer: `data/phase5_hf_cache/small/tokenizer-compat/tokenizer.json`

Split rule: inside each exact domain label, first 60% rows calibration, next 20% validation, final 20% test. Counts: calibration 612, validation 204, test 208 rows. Validation/test are not used for expert selection, covariance, scale vectors, permutations, bit allocation, quantization, or threshold tuning.

## Outputs

- `results/phase7/gauge_trellis/CHANNEL_STATS.npz`
- `results/phase7/gauge_trellis/RATE_DISTORTION.csv`
- `results/phase7/gauge_trellis/TOKENWISE_ERRORS.csv`
- `results/phase7/gauge_trellis/POSITION_ALIGNED_RESIDUALS.npz`
- `results/phase7/gauge_trellis/PHYSICAL_LAYOUT.json`
- `results/phase7/gauge_trellis/DATA_AUDIT.json`
- `results/phase7/gauge_trellis/CHANNEL_CORRELATIONS.csv`

`CHANNEL_STATS.npz` contains `layer_ids`, `expert_ids`, `up_norms`/`down_norms` as root-mean-square row/column norms (a constant-factor rescaling of L2 norms), down-column max/q10/q50/q90 arrays, `gate_norms`, `contrib_norms`, intermediate-product `activation_rms`, separate gate preactivation/SiLU-gate/up RMS and q90 activation arrays, `sensitivity`, `scale_vectors`, and calibration slot counts. `scale_vectors` axis 1 order is identity, downrms, joint, sensitivity.

`POSITION_ALIGNED_RESIDUALS.npz` is intentionally bounded and stores validation residuals for scalar1/trellis1 variants with per-sample sequence/token positions, routing weights, layer/expert identity, activation hashes, and reference-weight hash metadata.

## Trellis implementation scope

`trellis1_upstream_ldlq` uses upstream LookAtMyQuant row-trellis representation, input-only randomized Hadamard incoherence, FP16 per-row scales, and block LDLQ with calibration covariance. It is an upstream implementation configuration, not a homemade QuIP/QTIP approximation. Coverage is still bounded: one calibration-frequency expert per layer for trellis variants, so it is not representative full-MoE validation.
