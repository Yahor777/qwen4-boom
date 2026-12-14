# Agent1 handoff — temporal routing reuse

Классификация: MEASURED compact capture; это не deployable runtime evidence.

Основной artifact:

- `results/phase9/causal_validation/compact_capture/layer10_expert_compact_capture.npz`
- sha256 указан в `CAPTURE_MANIFEST.json`.

Что внутри:

- `ordered_routing_sequence_ids_all_positions`: полный corrected corpus-order stream фактических captured runtime top8 expert IDs, shape `(2560,8)`; recomputed IDs сохранены отдельным массивом.
- `ordered_routing_sequence_probs_normalized_f16`: normalized selected router weights.
- `positions`, `sequence_id`, `local_position`, `domain` для compact downstream subset.
- `router_stats_top1_margin_entropy_top8mass`: top1 probability, top1-top2 margin, normalized entropy, top8 mass.
- `hidden_inputs_to_routed_experts_f16` для predetermined positions.
- `native_iq3_mixture_output_f16`, `bf16_mixture_output_f16`, `actual_qmoe_residual_delta_f32`, `direct_int4_residual_delta_f32`.
- per-token KL и compact downstream logits summaries.

Важно:

1. Phase7 raw activation order был parallel-microbatch order. В capture уже применена position correction из Phase8.
2. IDs captured runtime и recomputed router IDs сохранены отдельно. Не считай recomputed router идеальным без проверки agreement.
3. Это controlled IQ3-core surrogate, не full BF16 teacher.
4. Для temporal-reuse analysis используй полный ordered stream, а не только downstream subset.
5. Tail-prediction результаты в `TAIL_PREDICTION.csv` показывают, что router margin/entropy и activation norm не дают устойчивого cross-domain tail prediction; не используй их как доказанный trigger без новой независимой проверки.

Полезные вопросы для Agent1:

- есть ли устойчивая temporal locality в ordered top8 stream по domain/document;
- какая доля экспертов повторяется на horizon 1/2/4/8/16 tokens;
- отличается ли locality на high-KL positions от random positions;
- можно ли предсказывать reuse без teacher logits и без future KL.
