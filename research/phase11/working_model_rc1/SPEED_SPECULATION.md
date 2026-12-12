# Phase 11 — speed and speculative validation

**SPEED_UNVERIFIED / SPECULATIVE_BLOCKED.**

No integrated target+draft artifact exists, so greedy equivalence, rollback, KV/GDN state, accepted tokens/step and end-to-end accepted tokens/s cannot be measured.

PR38 corrected projection is not a measurement: realistic Q8 width8 projection about 28.899ms/step requires about 2.890 accepted tokens/step; low-end MT-Bench AL2.785 projects only about 96.4 tok/s before unresolved costs. External GB300/NVFP4 acceptance is not transferable to RX570 or compressed targets.

No Tesla T4 throughput in this repository is RX570 evidence.
