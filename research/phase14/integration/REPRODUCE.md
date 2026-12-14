# Phase14 reproduction

1. Use branch `devin/phase14-integration` stacked on PR51 commit `0d7040c63a23513723d640057232d45542f6b4d8`.
2. Build patched llama.cpp according to `research/phase12/integration/REPRODUCE.md`; do not use unverified binaries.
3. Download only the compact Ready profile through `download.ps1 -Profile alpha_compact_reference_ud_iq1s_dflash2` or reproduce the exact file layout from `runtime/rc1/ready_profile.json`.
4. Run `runtime/rc1/tools/smoke_ready.py` for API text/code/RU/PL/image smoke.
5. Run `runtime/rc1/tools/benchmark_concurrent.py` for concurrent measurements. It writes the same PARALLEL_* filenames used here.
6. Regenerate aggregate artifacts with `python3 experiments/phase14/integration/build_phase14_artifacts.py` after placing raw outputs under `research/phase14/integration/raw/`.

No step in this branch fabricates model outputs. VM measurements must not be relabeled as Windows/RX570 measurements.
