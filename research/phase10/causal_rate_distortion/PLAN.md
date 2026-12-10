# Phase 10 — causal rate-distortion and speculative acceptance plan

Классификация: **pre-registered research plan**. Это controlled surrogate на IQ3_XXS core + exact BF16 PLE reference; это не full-BF16 proof и не RX570 evidence.

## Непрерывность и reference integrity

- Сохраняются Phase9 fixes: stable logsumexp audit, direct paired references, no pairwise KL subtraction.
- Artificial boundary target `§` исключается только из corrected content NLL; full audit и KLD/top1 rows сохраняются.
- Основной quality stream: Phase8 balanced corpus, 7 independently reset 512-token documents, те же positions/reference для всех arms.
- Endpoint identity controls: alpha=0 соответствует Phase9 `quantized_quantized`; alpha=1 соответствует Phase9 `quantized_exact` при fixed quantized K.

## Priority 1 — value recovery oracle

Для Scalar1 PLE фиксируется quantized K. Value path заменяется oracle interpolation:

`V_alpha = Vq + alpha * (V_exact - Vq)`

Из-за линейности value projection interpolation реализуется на embedding input до `ple_value`; это математически тот же post-projection Value interpolation. Alpha не является fraction of weights/bits и не deployable format.

Pre-registered alpha values: `0, 0.25, 0.5, 0.75, 1`. Endpoints reuse Phase9 unchanged-code-path captures; новые GPU runs только `0.25/0.5/0.75`, если endpoint metadata остаётся valid.

Measurements per alpha:

- mean/max domain KL, token KL p50/p90/p99/max;
- top1 agreement;
- corrected content mean ΔNLL excluding local position 510, plus tail-biased full mean kept separately;
- downstream layer11 router top1 change, top8 overlap, expert-ID-aligned weight L1;
- actual runtime wall/VRAM.

Screening gate interpretation inherited from controlled PLE validation: mean domain KLD ≤0.03 and worst-domain mean KLD ≤0.05. Quantitative target is reported as minimum measured alpha passing gates plus interpolation clearly marked ANALYTICAL, never as exact proof.

Quadratic comparison: `key_floor + (KL0-key_floor)*(1-alpha)^2` is an analytical endpoint-conditioned model. It is compared with measured curve but not assumed true.

## Priority 2 — value direction diagnostic

Only if alpha curve leaves sufficient quota and a position-correct runtime intervention can be implemented without semantic ambiguity. Otherwise BLOCKED with exact reason. Directions must come only from calibration documents, never fitted/evaluated on same document.

## Priority 3 — DFlash2 acceptance

CPU-only compatibility audit first: upstream llama.cpp PR33695, local qwen4exp research fork divergence, draft model artifact format/size/runtime interface. No speculative acceptance GPU run unless compatibility is established before execution and integration is bounded. If not feasible, exact BLOCKED report; GPU budget remains for causal work.

## Priority 4 — new CPU candidates

Only genuinely new PR32/33/35 candidates with encoded/projected outputs, exact bytes, heldout CPU evidence, position alignment, and verified runtime semantics. PR32 is NO-GO and has no candidate. PR35 compact mixed6 is not automatically evaluated: representative validation/runtime semantic package must be sufficient. No repeated mixed6/7/10 sweep.

## Stop rules

- No full BF16 checkpoint download.
- No quota circumvention.
- No RX570 claims from Tesla T4.
- If alpha implementation fails correctness controls, stop quality interpretation and report BLOCKED.
- Do not repeat PR30 mixed-rate sweep.
- Do not treat oracle alpha as deployable compression.

## Post-registered bounded refinement amendment (before refinement GPU execution)

После завершения исходной pre-registered сетки `0/0.25/0.5/0.75/1` обнаружено, что alpha=0.75 не проходит worst-domain gate, а alpha=1 проходит. Чтобы не оставлять quantitative target только в виде широкого measured interval 75-100%, разрешается один дополнительно зарегистрированный refinement point `alpha=0.875` только для perplexity/logits stream. Это не замена исходной сетки, не повторный sweep и не model selection по validation: точка выбрана заранее как midpoint единственного незакрытого gate-crossing interval. Downstream router curve остаётся привязанной к исходной pre-registered сетке; refinement point помечается `POST_REGISTERED_REFINEMENT` и не используется для изменения gates.

После измерения `alpha=0.875` worst-domain English mean KLD равен примерно 0.0516, то есть gate crossing остаётся в interval `(0.875, 1]`. До любого дополнительного GPU execution регистрируется последняя bounded bisection point `alpha=0.9375` только для perplexity/logits stream. Дальнейшие alpha refinements в этой фазе запрещены; если точка не пройдёт gate, результат будет reported как measured interval без дополнительного подбора.

## Direction diagnostic amendment (before raw-projection GPU execution)

Первый direction batch заранее использовал norm-matched vectors, чтобы отделить direction specificity от magnitude. После успешной реализации добавляются два дополнительных control arms с raw projections без renormalization: `dominant32_raw_projection` и `remaining96_raw_projection`. Они нужны только чтобы отделить effect of direction от effect of removed magnitude; random control остаётся norm-matched, а raw arms не сравниваются между собой как equal-norm interventions. Других direction refinements в этой фазе нет.
