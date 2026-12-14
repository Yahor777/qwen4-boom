# Agent1 Phase14 handoff

Ready baseline: real external-weight UD-IQ1_S diagnostic is runnable through OpenAI-compatible API on the CPU VM. See `READY_MANIFEST.json`, `ACTUAL_GENERATION.json`, `VISION_SMOKE.json`, `PARALLEL_BENCH.csv`, `PARALLEL_ISOLATION.json` and `MEMORY_TRACE.csv`.

Parallel10 CPU-VM functional pass: 10 active configured slots, 2048 context each, 10/10 completions, no errors, no foreign sentinel leaks. Not Windows/RX570 evidence.

Speculative decoding remains disabled by default: `SPEC_EXACTNESS.json` carries the Phase13 FAIL forward. Do not consume draft speedups as release evidence.

Compact: no complete Boom-Compact artifact. PR49/PR52/PR50 pins are in `COMPACT_MANIFEST.json`; missing semantic artifacts and quality gates are explicit.

LAMQ: inspected and rejected as immediate RX570 baseline; see `LAMQ_FEASIBILITY.json`.
