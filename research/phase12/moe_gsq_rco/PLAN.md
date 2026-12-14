# Phase 12 PLAN — Quality-first MoE compression (GSQ-RCO anchored)

## Ключевой external fact (MEASURED by ISTA-DASLab, не нами)

GSQ-RCO GGUF builds of Qwen4-35B-A3B достигают 95.3-100.2% downstream task recovery при
2.75-3.5 bpw, сохраняя ВСЕ 256 экспертов (non-uniform per-tensor allocation, per-layer для
экспертов). Минимальный build IQ2_S = 13.39 GB — уже выше бюджета 10 GB. Кроме того,
n-gram embedding table (20.5B params) существует отдельно: BF16 40.96GB / Q8 21.76GB —
byte accounting всех предыдущих фаз её НЕ учитывал. Архитектура: 40 слоёв (30 Gated DeltaNet
linear attention + 10 sparse attention), 256 routed + 1 shared expert, MTP head, 1M ctx.

## Центральный вопрос фазы

Если quantization качество при 2.75-3.25bpw фактически решено (GSQ-RCO), то проблема —
закрыть разрыв 13.39GB → ≤10GB total, при учёте/исключении n-gram таблицы. Rate-distortion
вопрос переносится в joint space: (число экспертов) × (bpw из распределения RCO) × (ngram budget).

## Гипотезы

H1. Локальное функциональное качество production GSQ-RCO тензоров (извлечённых из
    опубликованного GGUF) dramatically лучше наших Phase 5-7 схем при сопоставимых bpw —
    измерить на canonical harness layer 10 vs BF16 reference. Это первый независимый
    local validation production кандидата.
H2. Expert pruning ПОВЕРХ quantized модели даёт плавную rate-distortion кривую
    256→224→192→160 с domain-aware selection; точка 160-192 при ~2.2-2.75bpw может
    уложить expert payload в 5-6.6GB.
H3. Per-layer non-uniform allocation (из анализа RCO assignments) информативна для
    non-uniform expert count между слоями.

## STOP gates

- если production GSQ-RCO локально не лучше наших прошлых схем при тех же байтах — теория
  "quantization solved" опровергнута локально, пересмотр плана;
- если pruning поверх quant разрушает качество резко хуже, чем quant-only при тех же байтах
  — 256 experts остаются обязательными, бюджетная проблема эскалируется к Agent1/3/user.

## Методология

- canonical capture layer 10 (contamination-safe splits), BF16 reference, relL2 routed mixture;
- extraction опубликованного GGUF через HTTP range requests (только нужные тензоры слоя 10,
  НЕ полный download) — обоснование: это production artifact, объект измерения;
- dequantization IQ*/Q*K типов через llama.cpp ggml kernels (CPU build) или pure-python
  reimplementation со сверкой на conformance vectors;
- никакого обучения на validation/test; selection только calibration + domain protection.

## Бюджетная рамка (для совместного учёта с Agent3)

Expert payload budget сценарии:
A. как Phase11 (3.94GB, ngram не учтён) — устарел, требует пересмотра;
B. ngram compressed ~2GB + embedding compressed: experts ~4.5-5.5GB → 1.1-1.37bpw — brutal;
C. ngram dropped/pruned heavily: experts ~6.5-7GB → 1.6-1.7bpw;
D. renegotiated total или ngram вне учёта: experts до 8.8GB → 2.2bpw — зона GSQ feasibility.
Вывод: без решения n-gram проблемы цель недостижима даже с идеальной квантизацией —
это ключевой input для Agent3/user.
