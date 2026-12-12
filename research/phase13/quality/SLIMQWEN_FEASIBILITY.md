# SlimQwen feasibility — Phase13

Классификация: **ANALYTICAL feasibility assessment**, не запуск large-scale training.

Изученный источник: arXiv:2605.08738, “SlimQwen: Exploring the Pruning and Distillation in Large MoE Model Pre-training”.

Подтверждённые положения статьи:

- structured pruning pretrained MoE лучше training-from-scratch при одинаковом training budget;
- KD + LM loss лучше KD alone;
- progressive pruning лучше one-shot при одинаковых training tokens;
- итоговый пример — Qwen3-Next-80A3B -> 23A2B;
- эксперименты recovery используют **120B и 400B high-quality tokens** continual pretraining;
- полученный SlimQwen-23A2B остаётся крупной моделью: в статье отдельно обсуждается deployment на одном GPU с **80GB memory**.

Вывод для нашей цели:

1. Это не доказательство feasibility пути к standalone модели ≤10GB на RX570-class hardware.
2. Даже успешный 23A2B student на порядки превышает целевой размер и memory budget.
3. 120B-token recovery на текущем controlled surrogate несопоставим с доступным T4 budget: observed teacher-forced forward pass даёт только порядка 160–180 tokens/s/chunk diagnostic на 35B surrogate; даже один forward-only проход над 120B tokens занял бы порядка 7–8 тысяч GPU-hours, без backward/optimizer/teacher logits storage.
4. Full 35B Adam training на T4 невозможен; selective/LoRA/CPU offload не устраняет необходимость массового teacher/student data pipeline.
5. Поэтому Phase13 не масштабирует SlimQwen-like training. Минимальный pilot recovery уже дал отрицательный validation slope на corrected handoff (`RECOVERY_LEARNING_CURVE.csv`): train fitting улучшается, validation ухудшается.

Practical consequence: progressive pruning + KD остаётся теоретически полезным направлением только при кластерном бюджете и отдельном pretrained compact architecture, но не является подтверждённым путём к целевой ≤10GB модели в текущих ресурсах.
