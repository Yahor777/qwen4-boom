# ALTERNATIVE_STUDENT_NOT_QWEN4 — feasibility note

Классификация: **ANALYTICAL feasibility only**. Не является Qwen4 compression evidence, не является release candidate и не может скрыто подменять целевую модель.

Trigger: same-architecture PLE/MoE candidates не дают feasible quality-size intersection в Phase13.

## Возможное направление

Отдельная компактная licensed pretrained multimodal architecture (например, малая Qwen-VL/Qwen3-VL-family student при подтверждённой license/artifact availability) + distillation от Qwen4 teacher. Такой student был бы **ALTERNATIVE_STUDENT_NOT_QWEN4**, а не compressed Qwen4.

## Resource estimate на доступном T4

- Controlled 35B surrogate forward diagnostic: около 166 scored tokens/s в teacher-forced perplexity режиме.
- 128k distinct teacher tokens forward-only: порядка 13 минут без сохранения logits.
- Полное vocab-logits сохранение для 128k tokens при ~248k vocab и float32: порядка 127GB, что невозможно на текущем диске; нужен online KD или top-k compressed logits.
- 2M tokens forward-only: уже порядка 3.3 GPU-hours, до backward/optimizer/teacher-student mismatch handling.
- SlimQwen-style published recovery использует 120B/400B tokens — на порядки вне текущего бюджета.

## Feasibility verdict

**CONDITIONAL_RESEARCH_ONLY / NOT_PHASE13_RELEASE_PATH.**

Такой проект может быть отдельным approved research direction, но:

1. требует явного пользовательского разрешения на замену целевой architecture;
2. требует отдельной license audit для student weights/code;
3. требует online distillation implementation и validation against original task suite;
4. не доказывает Qwen4 compression;
5. не решает RX570 runtime automatically — даже 4B-class student требует separate Vulkan/CPU/memory measurement;
6. не оправдан масштабировать сейчас, потому что corrected-handoff recovery pilot показывает negative validation slope, а positive small-scale learning curve отсутствует.

Поэтому в Phase13 GPU не тратился на silent substitution или mock distillation. Никакой alternative student не использовался в measurements.
