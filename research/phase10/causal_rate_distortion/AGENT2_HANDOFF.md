# AGENT2 handoff — expert compression/dictionary implications

PR36 functional mixture dictionary не передан на GPU по объективной причине: non-deployable oracle ceiling уже fails.

Layer10 validation, frequency selection, per-token NNLS oracle:

- k=62: mean relL2 около `0.378`, p90 `0.703`;
- k=125: mean relL2 около `0.188`, p90 `0.557`;
- k=172: mean relL2 около `0.095`, p90 `0.330`.

Budget-feasible k при 2bpw около 123–125, а p90 остаётся catastrophic. Oracle coefficients улучшают restricted dropping только на несколько процентов, поэтому bottleneck — irreducible missing expert coverage, не router coefficients. Deployable router не может превзойти этот oracle.

## Рекомендация

Не тратить следующий CPU cycle на ещё один variant linear cross-expert recombination с теми же assumptions. Materially different hypotheses:

- nonlinear or learned merge/absorb with explicit training objective;
- cross-layer rate allocation only if layer sensitivity supports it;
- fundamentally different small-model/distillation path.

Если появляется candidate, GPU handoff допустим только после pre-quantization local oracle mean/p90 much better than current `0.188/0.557` at budget-feasible bytes.
