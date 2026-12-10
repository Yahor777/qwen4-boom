# Phase 11 — Expert Knowledge Redistribution (EWU) для RC1

CPU-only. GPU запрещён. Main не менять. Полный BF16 checkpoint не скачивать; streaming slices допустимы.

## Научный вопрос

Phase 10 показала: fixed expert dictionary + любые per-token coefficients не восстанавливает
mixture функцию (NNLS oracle mean 0.188 при k125, 0.095 при k172 — до квантизации).
Но это не закрывает **обучаемое** перераспределение: оставшиеся эксперты могут ИЗМЕНИТЬСЯ,
чтобы поглотить функции удалённых. Decisive experiment:

> Может ли weight update оставшихся экспертов (аналитический или ограниченный градиентный)
> восстановить mixture output существенно лучше fixed-dictionary oracle при тех же k,
> и переносится ли это на heldout documents?

Baseline для сравнения при k≈120–125: fixed-dictionary restricted 0.195 / NNLS oracle 0.188 (validation mean relL2).
При k≈62–64: restricted 0.389 / NNLS 0.378.

## Pre-registered STOP/GO gates

- historical local gates: heldout mean relative L2 ≤ 0.05, p90 ≤ 0.10 (те же, для сопоставимости);
- decisive improvement test: EWU recovery должен быть substantially лучше fixed-dictionary
  control при том же k на validation (иначе гипотеза redistribution не подтверждается);
- если unquantized EWU не проходит gate, квантизованный вариант тем более не может — квантизация
  измеряется как дополнительная деградация, rate-distortion сообщается полностью;
- validation/test никогда не используются для selection, fitting, hyperparameter tuning.
  Hyperparameters (ridge lambda, шаги, lr) выбираются только по calibration-holdout внутри calibration.

## Методы (сравнение при одинаковом k и routing)

- `A_prune_only`: frequency/influence selection, renormalized routing, без recovery (control);
- `B_ridge_down`: coordinate-descent ridge least squares обновление down projection D_j
  (mixture output exact-linear в D; сходимость к joint ridge solution);
- `C_ridge_down_gu`: как B, но дополнительно аналитический refit gate/up не делается — вместо этого
  full-batch Adam по всем матрицам не используется; C = B + per-expert output bias absorption
  через augmenting down input (cheap analytic extension);
- `D_nonlinear`: после B — bounded Adam fine-tune G/U/D совместно (calibration rows only);
- `E_joint_router`: D + обучаемый router logits (softmax-over-kept, выбор top8 fixed,
  веса differentiable).

Routing варианты: `renorm` (drop + renormalize) и `refill` (top8 среди kept по исходным logits).
Основной — refill; renorm как ablation.

## Кандидаты

- A: k=120 experts/layer, целевой формат ~2.0625 bpw;
- B: k=64 experts/layer, целевой формат ~4.03125 bpw;
- C: sensitivity-aware неравномерный (если uniform кандидаты informative).

Selection: output-influence (frequency × mean routed output norm) + domain-coverage guard
(редкие math/multilingual эксперты не отбрасываются только по частоте). Сравнение с pure frequency.

## Квантизация и физический формат

После recovery: скалярный/grouped quantizer с per-output-row scales, measured physical bytes,
quantization-aware analytic refit D после квантизации G/U (cheap, exact-linear).
Реальный encoder/decoder, packed tensors, deterministic roundtrip codec test vectors.
Streaming packer по expert slices; полный прогон всех 40 слоёв возможен только для слоёв
с captured activations (0/10/20/39) — ограничение фиксируется явно.

## Progressive adaptation (bounded diagnostic)

Captures существуют только для слоёв 0/10/20/39 (не consecutive). Progressive механизм:
compress layer L → student input для следующего captured слоя приближается как x + δ,
где δ = per-position разница compressed/original MoE output, распространённая по residual stream
без attention re-mixing (first-order diagonal approximation, явно помеченная SURROGATE).
Сравнение: independent compression vs delta-aware adaptation. Exact версия — handoff Agent4.

## Deliverables

`results/phase11/expert_redistribution/`: EWU_RECOVERY.csv, MOE_PARETO.csv, PROGRESSIVE.csv,
PHYSICAL_LAYOUT.json, MOE_CANDIDATE.json, packed slices + CODEC_TEST_VECTORS.npz, DATA_AUDIT.json.
`research/phase11/expert_redistribution/`: PLAN.md, DECISION.md, REPRODUCE.md, HANDOFF.md.
Tests в `tests/test_phase11_expert_redistribution.py`.
