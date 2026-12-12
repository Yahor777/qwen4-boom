# Phase 12 HANDOFF — quantization-first MoE compression

## Agent1 (формат/инфраструктура)
- Production candidate: `rco-iq2s-k192-influence` (см. results/phase12/moe_quality/MOE_CANDIDATE.json).
  Веса: HF ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF IQ2_S — готовый GGUF, GSQ-RCO квантизация всех 256 экспертов.
- Zero-copy pruning: experiments/phase12/gsq_extract/build_pruned_gguf.py — expert slices в GGUF
  contiguous block-aligned, вырезание byte-exact (verified conformance). Полный GGUF container rewrite
  (header/tensor-infos/directory) задокументирован но НЕ реализован — основная инженерная задача.
- Control candidate: `rco-iq2s-k256-noprune` — quant-only, превышает бюджет (10.08GB experts).
- Selection vectors: results/phase12/moe_quality/SELECTED_EXPERTS.json (только layer 10 measured;
  остальные слои требуют per-layer captures или переноса selection по аналогии — unverified).

## Agent3 (бюджет)
- КРИТИЧНО: n-gram embedding table 21.76GB (Q8) / 40.96GB (BF16) — вне любого бюджета. Без её решения
  ≤10GB недостижимо. Это escalation к user: либо бюджет пересматривается, либо n-gram компонент
  требует отдельной радикальной компрессии (не входило ни в одну фазу).
- Byte ledger: experts IQ2_S = 10.08GB (40 layers); non-expert ~2.3GB; embedding 1.02GB.
- Non-uniform allocation evidence: prune cost варьирует 6x по слоям (l0 +0.006 … l20 +0.036).

## Agent4 (downstream quality)
- Local quant floor 0.13-0.25 relL2 соответствует downstream 95-100% recovery (по published GSQ-RCO).
  Local gates 0.05/0.10 исторически недостижимы и не нужны — рекомендация пересмотреть gates.
- Нужны KLD/PPL для: k192 uniform vs k256 quant-only — локально marginal cost +0.018,
  downstream цена неизвестна. Если pruning дорог downstream, non-uniform count по слоям.
- GPU_TASKS.json: captures последовательных слоёв 9-11/10-12 для progressive recovery A/B/C/D —
  не выполнено, BLOCKED.

## GPU-агент
- GPU_TASKS.json в results/phase12/moe_quality/: capture jobs с input artifact hashes,
  VRAM требованиями, quality gates. Бюджет согласовывать с Agent4.

## Не сделано
- PROGRESSIVE_RECOVERY.csv — BLOCKED (нет consecutive captures).
- Non-uniform expert count validation — captures есть только для 4 слоёв.
- Полный GGUF container writer для pruned builds.
- Downstream validation любого кандидата.
