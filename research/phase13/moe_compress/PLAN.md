# Phase 13 PLAN — структурная компрессия MoE (Agent 2)

База: PR45 `356e2fb`, ветка devin/phase13-moe. Контракт: общий budget экспертов
4 269 091 232 bytes (PVQ17 PLE 2.72GB от Agent3) ≈ 1.06bpw k256 / 2.12bpw k128.

## Статус семейств

- **B (cluster base + delta): ЗАКРЫТО measured ceiling** — residual_energy_ratio 0.983-0.984
  (эксперты на 98% уникальны), residual cosine max 0.02, rank64 capture лишь 0.30.
  Базы не несут информации — STOP по заранее заданному правилу.
  results/phase13/cluster_delta/CEILING_TEST_layer10.json
- **C (продвинутая VQ): в работе** — production-path ggml quantize_chunk с real imatrix
  из canonical calibration. Кривая IQ2_S/IQ2_XXS/IQ1_M/IQ1_S на layer 10.
  QTIP GPL-3.0 (лицензионная проблема), AQLM Apache-2.0 (GPU calibration — GPU_TASKS).
- **A (non-uniform count × bits): в работе** — расширенные prune-кривые k96-256 для слоёв
  0/10/20/39 измерены; greedy allocation solver по exact bytes.
- **Recovery: pilot NO-GO** — full-rank ridge x→delta на exact handoff data: val всегда хуже
  baseline (1.60 vs 1.41 в лучшей точке; λ small → val до 90x). Больше cal data → хуже val.
  Запоминание подтверждено независимо от capacity. Learning curves большего масштаба — GPU_TASKS.
