# Agent2 handoff — genuinely different expert representations

Классификация: MEASURED/ANALYTICAL handoff; не production design proof.

Главный causal fact Phase9:

- QMoE 0.90743 bpw остаётся плохим даже при reference-correct replacement.
- Direct paired selected-position comparison против corresponding BF16 single-layer replacement: QMoE mean KL `0.0382449`, p90 `0.1142359`, max `0.4533958`.
- Direct INT4 mean KL `0.0128389`, p90 `0.0320312`, но это high-rate diagnostic и не sub-1-bit solution.
- Native IQ3 vs BF16 replacement gap mean KL `0.0120605`; direct INT4 близок к этому reference gap на selected positions, но это не integrated validation.

Artifacts:

- `compact_capture/layer10_expert_compact_capture.npz`
- `BF16_REPLACEMENT_COMPARISON.csv`
- `BF16_REPLACEMENT_SUMMARY.json`
- `TAIL_PREDICTION.csv`

Что искать:

1. Не повторять independent matrixwise quantization без functional constraint.
2. Не повторять endpoint/STE QAT из PR17.
3. Сравнивать candidates только при одинаковых physical bytes.
4. Проверять pair-wise direct logits против BF16 replacement и native IQ3, не вычитать KL.
5. Использовать ordered routing stream и actual residuals как validation fixtures.

Tail prediction caution:

- leave-one-domain-out результаты нестабильны. Combined deployable features иногда лучше baseline, но не дают общей reliable trigger policy.
- teacher residuals/logits/future KL запрещены как deployable inputs.

Blocked:

- layers 0/20/39 compact captures отсутствуют; нет aligned tensors в рамках budget.
- individual per-expert output vectors не сохранены, только routed mixture outputs/residuals.
