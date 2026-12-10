# Phase 12 — Agent2/Agent3 handoff

Compact exact fp32 layer10 package:

- URL: `https://app.devin.ai/attachments/3072a2c5-ff24-4aec-ab5a-605625ed346f/phase12_layer10_handoff.tar.zst`
- SHA256: `5491ed4c045747ce1bd38fed539d2626fcb8f6aa35726414cd772f0ace91734d`
- size: about 140MB zstd tar

Schema:

- `reference_input.f32`, `student_input.f32`: row-major float32 `[3584,2048]`
- `reference_moe_output.f32`, `student_moe_output.f32`: row-major float32 `[3584,2048]`, captured after runtime hook point
- `qmoe_replacement_delta.f32`: row-major float32 `[3584,2048]`, compressed candidate minus captured native IQ3 mixture on reference inputs/ids
- `reference_ids/`, `student_ids/`: raw GGML expert-id chunk blocks; load with `load_activation_dump` in `experiments/phase12/quality/run_consecutive_capture.py`
- `router_matrices.npy`: float32 router matrices for layers `[9,10,11]`
- `recovery_*`: failed rank16 adapters, retained only as negative-evidence artifacts

Splits: calibration chunks `0..3` (`english/russian/python_code/math`), validation chunks `4..6` (`json_tool/javascript/polish`). Position is `chunk_index*512 + local_pos`.

Negative result: rank16 independent/progressive adapters worsen validation endpoints, so do not scale these adapters without a new positive held-out signal. Full consecutive hidden states for layers9/10/11 are exact fp32 on the session VM and reproducible through `research/phase12/quality/REPRODUCE.md`; hashes/schema are in `CONSECUTIVE_LAYER_CAPTURES.json`.
