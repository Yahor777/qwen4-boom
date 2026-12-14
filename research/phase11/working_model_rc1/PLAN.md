# Phase 11 — Working Model RC1 execution plan

Pre-registered before GPU execution.

1. Reuse only fingerprint-valid aligned Phase8/Phase6 artifacts. Do not download full BF16 checkpoint.
2. Measure a bounded same-corpus causal interaction matrix for exact / compressed-PLE / compressed-MoE / joint arms. This is isolated teacher-forced evidence, not integrated codec validation.
3. Do not spend GPU on PR39 PVQ because its CPU gate already failed (12.20% validation output-error reduction <20%). Do not spend GPU on PR36 because oracle ceiling fails pre-quantization.
4. Treat Agent1 runtime as BLOCKED until an integrated target+draft artifact exists. Treat Agent2 packed MoE as BLOCKED until physical layout/recovery artifact exists. Treat Agent3 PVQ as failed-screen rather than RC1 candidate.
5. Produce release gates honestly: no original parity, speed, vision or integrated runnable claim without direct evidence.
