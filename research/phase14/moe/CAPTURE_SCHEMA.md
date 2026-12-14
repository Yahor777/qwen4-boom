# PHASE 14 — All-layer teacher capture schema (Agent2 → Agent4 contract)

Цель: data-driven selection экспертов для всех 40 слоёв (замена stride на 36 слоях) + downstream/functional валидация.

## Формат (per layer, все 40 MoE-слоёв)

Файл `capture_layer{L}.npz` (или stream shards), dtype указан:
- `x` fp16 [n_rows, 2048] — вход MoE-блока слоя L (после соответствующего norm/mix, как в phase8 canonical capture)
- `topk_ids` int16 [n_rows, 8] — original router top-8 expert ids
- `topk_probs` fp32 [n_rows, 8] — softmax-пробабилити routed experts (после нормализации top8, как в runtime)
- `router_logits` fp32 [n_rows, 256] — опционально но желательно для selection research (можно fp16)
- `moe_out` fp16 [n_rows, 2048] — точный BF16-teacher выход полной MoE-смеси слоя (reference для downstream eval)
- `row_meta` int32 [n_rows, 3] — (doc_id, chunk_id, pos_in_chunk)

## Корпус и контаминация

- Тот же canonical corpus что `data/phase8_activation_dump_full` (sha256 зафиксирован), плюс ОБЯЗАТЕЛЬНО protected rare domains: math, code/python, RU, PL, vision-text, long-context chunks (≥8k tokens позиции)
- Document/chunk-indivisible units: тот же split protocol (calibration/validation/test документы неделимы)
- Целевой объём: ≥5000 rows calibration на слой; batching по 256-512 rows

## Метаданные

- `teacher_sha256` — хэш точных весов teacher (BF16 upstream revision e45bb95)
- `capture_git` — коммит кода capture
- `layer`, `n_rows`, корпус sha256, domain labels sha256

## Приоритет для Agent4 (GPU_TASKS)

1. capture_all40 — единственный блокирующий вход для data-driven selection всех слоёв
2. downstream_kld_frontier — KLD полного downstream при замене экспертов слоя на кандидата (слои 0/10/20/39 → потом все)
3. aqlm_encode_pilot_l10 — из Phase 13, остаётся актуальным как encoding baseline сравнения
