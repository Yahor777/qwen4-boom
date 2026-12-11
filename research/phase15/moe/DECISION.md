# PHASE 15 — MoE quality-first decision (in-progress)

## 1. Точный ledger all-256 (MEASURED из GGUF metadata, не экстраполяция)

Источник: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` shard-00001 (backbone), offsets из GGUF header:

| компонент | bytes |
|---|---:|
| routed experts 40 слоёв × 256, 120 тензоров | **10 078 912 512** |
| attention/ssm/hc/indexer core | 1 216 598 528 |
| token embedding (type30/MXFP4) | 1 017 118 720 |
| output head + hc | 358 023 168 |
| shared experts + router | 217 907 200 |
| MTP nextn (blk.40) | 486 792 192 (отдельное решение) |
| **backbone target-only сумма** | **≈12 888 562 000** |

Per-layer routed bytes варьируются **174.1–346.0MB** (GSQ-RCO уже неравномерно распределяет типы по слоям:
смешение IQ2_XXS/IQ2_XS/IQ2_S/IQ3_S/IQ3_XXS/IQ1_S/IQ1_M/Q4_K). Все 256 экспертов во всех слоях, нулевого pruning —
routing semantics stock. `results/phase15/moe/MOE20_MANIFEST.json` — exact offsets/bytes/types всех 120 routed
тензоров + router/shared per layer. Старая экстраполяция 10 078 912 512 случайно совпала точно.

Budget math 20GB target-only: backbone 12.89GB + LAMQ-compressed-PLE 6.88GB = **19.77GB** + vision2.5 139.6MB =
**19.91GB** — проходит впритык, headroom ~90MB. vision4 (223MB) тоже проходит (19.99GB) почти без запаса.
PLE качественнее (IQ4_NL 11.52GB) НЕ помещается с этим backbone — joint tradeoff с Agent3.

Коррекция от Phase 14: backbone GSQ-RCO (12.89GB с embedding) и LAMQ-11.8 (12.87GB с embedding) практически
одинакового размера — выбор между ними определяется качеством/рантайм-совместимостью, а не размером.
GSQ нативно загружается llama.cpp-производным runtime (Vulkan) сегодня; LAMQ требует портирования decoder/kernels.

## 2. Исправление misleading claims (по контракту Phase 15)

- "byte-equal" сравнения Phase 14 были близкими, не строго равными байтами — помечено.
- **Доменная retention умеренного pruning**: influence k224/k192 worst-domain routing mass **0.997/0.983** —
  умеренный pruning почти не трогает домены. Потери 30-40% относятся ТОЛЬКО к экстремальным k96/128 (10GB-эра),
  что подтверждено measured per-domain eval (math 0.249→0.252 при k224). Различие quantization/pruning/routing
  теперь разведено в `results/phase14/moe/DOMAIN_EVAL_L10.json` с deployed-model rerouting (исправлено по review).
- Локальный relL2 НЕ доказывает downstream parity ни в одну сторону.

## 3. LAMQ decoder/encoder статус (MEASURED)

- Декодер валидирован cosine 0.951/0.987/0.956/0.989 против BF16; bitstream layout подтверждён kernel semantics.
  Точная conformance vs vendor runtime требует MLX/CUDA железа — отмечено как ограничение, UNVERIFIED-exact.
- **Encoder pilot (новое)**: data-free Viterbi rtr2 кодирует expert0-gate с weight relL2 **0.262** — ЛУЧШЕ
  опубликованного LAMQ rtr2 (0.310). Интерпретация: их компилятор намеренно жертвует weight-error ради
  downstream KL (rowwise importance weighting); trellis даже без LDLQ/calibration силён. rtr1: 0.514.
- Тrellis бьёт naive ggml per-bit: rtr2@2.0bpw 0.31 vs IQ2_XXS@2.06 0.354 (weight-level, imatrix);
  IQ2_S@2.56 0.258. Выигрыш trellis ≈0.3-0.5bpw-эквивалент. Для quality-first 20GB это не критично
  (бюджет не squeezed), отложено.

## 4. Conformance

`results/phase15/moe/MOE20_CONFORMANCE.npz`: reference forward (silu(gate)⊙up→down) для экспертов 0/1/127/255
слоя 10 на фиксированных входах + sha256. Назначение: независимая проверка ggml-decoder Agent1 против
phase12 toolchain. Zero-copy byte extraction слоя 10 уже verified byte-exact в Phase 12.

## Не сделано / следующие шаги

- Full sha256 всех 120 тензоров — bandwidth-bound (10GB streaming), выполняется builder'ом при упаковке.
- Решение primary backbone (GSQ native vs LAMQ port) — зависит от Agent1 runtime feasibility и Agent4 downstream KLD.
- GPU_TASKS обновлены для phase15: downstream KLD all256 GSQ vs all256 LAMQ при полном backbone — решающее
  сравнение качества в реальном бюджете, не при squeezed 4.27GB.
