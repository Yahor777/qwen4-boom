# Phase 13 HANDOFF — Agent2 → Agent1/Agent3/Agent4

## Agent1 (формат/загрузчик)
- Реальный packed кандидат: `/tmp/p13/packed_frontier` на VM Agent2 — per-layer qraw файлы
  (zero-copy из production GSQ-RCO IQ2_S GGUF, types 16/17/21/22/29 per RCO allocation).
  Побайтовая conformance проверена: pruned tensors byte-exact против независимого zero-copy prune.
  Воспроизведение: `python3 experiments/phase13/pack_frontier.py` (стримит HTTP ranges, ~70s).
  Передача файлов: размер 4.25GB — через streaming builder, не git.
- `results/phase13/moe_quality/PACKED_MANIFEST.json` — exact per-tensor byte ledger, dims, types.
- Router mapping: original router сохраняется; при pruning требуется reindex router rows
  по keep-листам (keep-листы в SELECTED_EXPERTS.json для measured layers; stride для прочих —
  детерминированы в pack_frontier.py). Совместимость variable expert count per layer с
  llama.cpp-style loader требует либо GGUF container rewrite (не реализован — основная задача),
  либо custom MQE-style container.
- Формат квантизации совместим с GGUF напрямую — tensor slices являются валидными ggml blocks.

## Agent3 (бюджет)
- Финальный expert bytes: **4 253 548 544 ≤ 4 269 091 232** — внутри бюджета с запасом 15.5MB.
- MTP blk.40 НЕ входит в экспертный бюджет (исправлено в phase13 — ранее ошибочно считался).
- k-распределение: 18 слоёв k128, 22 слоя k96.

## Agent4 (downstream quality)
- Приоритетный downstream тест (GPU_TASKS.json `downstream_kld_frontier`):
  byte-equal frontier configs на layer10 replacement: (a) k128@IQ2_XXS-naive, (b) k96@IQ2_S-naive,
  (c) k160@IQ1_M-naive, (d) production GSQ k128 prune control. Local numbers в DECISION.md.
  Ключевой вопрос: переоценивает ли local relL2 0.34-0.42 реальный downstream ущерб
  (прецедент: local 0.24 → 95-100% recovery у production GSQ).
- AQLM encoding pilot job specced — закрытие разрыва naive 0.42 vs production 0.34.

## GPU-агент
- `results/phase13/moe_quality/GPU_TASKS.json`: AQLM pilot, large-scale capture (128k-512k tokens,
  нужен для learning-curve recovery теста и captures остальных 36 слоёв), downstream frontier eval.

## Не сделано / UNVERIFIED
- Selection для 36/40 слоёв — uniform-stride UNVERIFIED (captures отсутствуют; quality претензии
  ограничены слоями 0/10/20/39).
- GGUF container rewrite для variable per-layer expert count.
- Recovery: NO-GO pilot; large-scale тест не выполнен (нужен GPU capture).
- Downstream любого кандидата: NOT_MEASURED.
