# Phase 9 — Context-Gated PLE Functional Representation: план

Цель: проверить, может ли Qwen4 PLE рассматриваться не как независимое восстановление BF16 rows, а как функция `K=WkE`, `V=WvE`, contextual gate, grouped normalization и causal convolution, и существует ли физически допустимое представление около 3 GB.

CPU-only. GPU, полный BF16 checkpoint и validation-fitting запрещены. Validation использовалась только для диагностических метрик; thresholds/selectors строились по calibration rows и split-independent random rows.

| experiment | статус | artifact |
|---|---|---|
| Exact computational decomposition | done | `PLE_OPERATOR_STRUCTURE.json` |
| Causal component ablations | done | `KEY_VALUE_GATE_ABLATIONS.csv`, `GATE_PREDICTABILITY.csv` |
| Operator spectra / projection feasibility | done | `OPERATOR_SPECTRA.npz` |
| Key/value-sensitive allocation и context-gated diagnostic | done | `KEY_VALUE_ALLOCATION.csv` |
| Scale metadata economy | done | `SCALE_METADATA_PARETO.csv`, `COMPACT_SCALE_MIXED.csv` |
| Robust adaptation | done bounded | `ROBUST_ADAPTATION.csv` |
| Deployable decoder/handoff | done candidate-only | `DEPLOYABLE_DECODER_SPEC.md`, `AGENT4_HANDOFF.md` |

Основное ограничение: bounded teacher содержит 14 chunks ×256 tokens, по два chunk от одного source на каждый из 7 domains. Это не independent multi-document validation, поэтому статистический quality PASS невозможен.
