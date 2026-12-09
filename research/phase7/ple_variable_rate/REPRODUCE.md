# Phase 7 reproduction

CPU-only. Do not download the full checkpoint.

```bash
git checkout devin/phase7-ple-variable-rate
python3 -m pip install -r experiments/phase7/ple_variable_rate/requirements.txt
python3 experiments/phase7/ple_variable_rate/run_variable_rate_screen.py
python3 experiments/phase7/ple_variable_rate/run_binary_assignment_diagnostic.py
python3 experiments/phase7/ple_variable_rate/validate_phase7_results.py
python3 experiments/phase7/ple_variable_rate/write_phase7_report.py
PYTHONPATH=src python3 -m pytest -q tests
```

Pinned model revision: `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`
Teacher archive SHA256: `4e5d3277d899517ee84628c425c62c747c1dd6d2a6b7ac689cbee8d4cc72a9d8`
Random rows SHA256: `f9eead65de9f75a1b2bb166b91f5e5a80be736fc51c92ec5b0a70fc974069b68`
ROW_STATS SHA256: `63442639900c6b212aa00cf59f8244ae8c1ea034e636795dd022180a0fb7b74c`
Frozen adapter SHA256: `b09c38a5fd7d44cdd70e71d9175e22ee972ee932c7d51c39d8388888984211a0`

Required inputs are inherited from PR #19/#22: bounded teacher archive and phase6 random rows. The screen uses only calibration usage and split-independent random rows for selector/threshold fitting. Validation is measurement-only.
