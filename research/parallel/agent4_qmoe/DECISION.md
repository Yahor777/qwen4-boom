# Agent 4 QMoE ternary decision

## Verdict

**NO-GO для tested small-scale activation-aware ternary GPTQ implementation.**

Это не универсальное доказательство impossibility полного QMoE pipeline из литературы: здесь нет group-wise optimization, learned clipping, exact published QMoE solver или end-to-end retraining-free refinement. Но по stop rule Agent 1 — если GPTQ-ternary output error остаётся порядка direct RTN — направление не даёт достаточного сигнала для продолжения в текущей post-hoc серии.

## Главный ответ

Activation-aware GPTQ **не даёт существенного качественного улучшения**, достаточного для цели:

- mean activation-weighted linear error улучшается лишь 0.451→0.405;
- mean nonlinear active expert output error улучшается лишь 0.752→0.696;
- в layer10 GPTQ часто хуже RTN;
- лучший layer39 medium case всё ещё имеет 60.7% output error;
- physical zlib random-access blocks занимают 1.52–1.69 bits/weight, не sub-1-bit;
- GPTQ обычно увеличивает compressed size и matrix Frobenius error.

## GO/NO-GO/INCONCLUSIVE по частям

| item | verdict |
|---|---|
| direct ternary RTN | **NO-GO**: catastrophic quality |
| simplified activation-aware GPTQ | **NO-GO**: insufficient and inconsistent improvement |
| exact published QMoE/groupwise optimized pipeline | **INCONCLUSIVE**: not implemented |
| low-frequency expert validation | **BLOCKED**: insufficient validation activations в current split |
| RX570/Vulkan feasibility | **BLOCKED**: only Tesla T4 measured |
| production runtime | **not started** |

## Следствие для проекта

Не стоит начинать full-model ternary compression или entropy-coded expert runtime на основании этих данных. Если когда-либо возвращаться к QMoE, следующий минимальный эксперимент должен использовать exact published QMoE/GPTQ formulation с group-wise scales/clipping и multi-domain activations. Текущий результат не оправдывает такой инвестиции без новой независимой причины.
