# Agent 4 decision

## Вердикты по направлениям

| direction | verdict | reason |
|---|---|---|
| Shared cross-expert basis / dictionary / cheap residual | **NO-GO tested form** | 2.5–4.2× storage reduction даёт 92–101% joint output error; residual rank8 не спасает |
| Expert replacement/merging by similar function | **NO-GO measured evidence** | weights и outputs practically orthogonal; median replacement error >1.4 |
| Routing-frequency specialization/cache | **INCONCLUSIVE** | domain concentration real, но active tail слишком широкий; нет evidence для 100+ tok/s target |
| ASIP activation-aware shared projection | **NO-GO tested form** | P2 routed error 50–74%, Stage A stop threshold exceeded >10× |
| QMoE/GPTQ-style activation-aware ternary | **INCONCLUSIVE / not tested** | выбран только один main candidate ASIP; ternary требует отдельного faithful implementation |
| RX570/Vulkan feasibility | **BLOCKED** | доступна только T4; T4 measurements нельзя переносить на Polaris |
| Original complete ≤10GB/100tok/s target | **NO-GO for current post-hoc candidate set; not universal impossibility proof** | все проверенные cheap directions failed, но не все mathematically possible families закрыты |

## Сравнение с CPU agents

- Agent 2 finding про `blk.40` подтверждён независимо: physical GGUF содержит 452.98 MB blk.40 routed expert bytes, тогда как main layers 0–39 содержат 12.109 GB. Scope должен быть явным.
- Agent 3 weight-space negative results подтверждены function-space measurements: weight cosine около нуля и outputs не interchangeable.
- Agent 3 ASIP был выбран как наиболее точный/зрелый candidate и experimentally закрыт в post-hoc projection-only form.
- Agent 1 QMoE-style ternary остаётся единственным major untested candidate. Он не выбирался вторым из-за 60-minute boundary и необходимости корректной GPTQ/activation-aware implementation, а не потому что он уже опровергнут.

## Следующий один highest-value experiment

**Small activation-aware ternary/GPTQ screen on 1–2 representative layers and experts**, с calibration/heldout/domain activations, exact physical bits и routed output error. Не full fine-tuning и не full-model compression. Если GPTQ-ternary не восстанавливает routed output на small screen, sub-1-bit expert direction следует закрыть; если восстанавливает, следующий вопрос — fused decode/memory traffic.

STOP после этого этапа. Phase 3/production runtime не начинался.
