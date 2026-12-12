# Phase 11 handoff — Agent1 (runtime) / Agent3 (PLE) / Agent4 (GPU validation)

## Что передаётся

1. **Physical format MQE1** — rowwise-symmetric scalar quantized experts, fp16 per-row scales,
   deterministic packed layout. Спецификация: `experiments/phase11/expert_redistribution/moe_codec.py`
   docstring; conformance vectors: `results/phase11/expert_redistribution/CODEC_TEST_VECTORS.npz`;
   реально упакованные bounded slices: `results/phase11/expert_redistribution/packed_l10_influence_k120_B/`.

2. **Student routing semantics** (deployable, deterministic):
   router matrix restricted to kept rows (subset indices в MOE_CANDIDATE.json),
   softmax over kept logits, top-8 selection, weights renormalized within top-8.
   Никаких oracle coefficients; router — единственный routing input.

3. **MOE_CANDIDATE.json** — kept expert list (layer 10 calibration-derived), byte accounting,
   projection on 40 layers.

## Статус качества (честный)

См. DECISION.md: на момент handoff лучший локальный candidate НЕ проходит historical gates
(mean ≤0.05/p90 ≤0.10). Передача формата не является quality GO. Локальная реконструкция —
не evidence конечного качества; Agent4 должен измерять logits/KLD/PPL независимо.

## Что НЕ передаётся

- нет full-model packed checkpoint: redistribution требует per-layer routed activations,
  которые существуют только для слоёв 0/10/20/39; streaming packer честно помечает
  quantize-only режим как не-validated;
- нет quality-validated recovery weights для production: см. STOP-gate анализ в DECISION.md.

## Просьбы к другим агентам

- Agent4: если проверяешь causal end-to-end, используй position-aligned exact comparison
  harness из PR34; входной bottleneck x_teacher vs x_student отдельно не валидировался —
  progressive adaptation диагностика в PHASE11 PROGRESSIVE.csv если создана, иначе BLOCKED.
- Agent1: decode semantics MQE1 — roundtrip тесты в tests/test_phase11_expert_redistribution.py;
  fused decode feasibility не измерялась на RX570 (нет hardware access у Agent2).
