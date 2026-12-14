# PHASE 9 — Hardware-Constrained Execution Breakthrough

## Scope

Цель: проверить, существует ли физически правдоподобный маршрут к complete standalone Qwen4 ≤10,000,000,000 bytes и ≥100 accepted autoregressive tokens/s на Ryzen 5 5600 + RX570 8GB + 24GB RAM без скрытых model files, remote inference или замены decode throughput на prefill throughput.

Ограничения исполнения: CPU-only на Devin VM, GPU execution не запускался, checkpoint не скачивался, платные ресурсы не использовались, `main` не изменялся.

## Новая гипотеза

Принципиально новая гипотеза Phase 9 — не temporal locality сама по себе и не повторная оптимизация failed target compression, а **wide exact speculative verification с компактным параллельным DFlash2 draft**. В отличие от native MTP batch3, DFlash2 делает verification width8 и имеет внешне измеренный pooled AL 4.354/4.664. Поскольку exact speculative verification может сохранять target distribution, quantization draft влияет прежде всего на acceptance/latency, а не на математическую функцию target — но только если exact rejection sampling реализован и доказан корректно.

## Выполненные работы

1. Построен tensor-level dense ledger из measured remote GGUF allocation, включая отдельные bytes для target verification и native MTP draft rereads.
2. Сравнены uniform independent routing, aggregate-frequency independent routing, measured adjacent temporal overlap и perfect-reuse oracle.
3. Изучен фактический artifact/config/implementation DFlash2: 395,158,784 BF16 parameters, 790,326,352 bytes HF used storage, block size8, target layers `[19,23,27,31,35]`, borrowing target embedding/LM head.
4. Построены drafter/storage/latency surfaces для native MTP, BF16/INT8/INT4-projected DFlash2 и compact suffix-cache sensitivity.
5. Добавлен full-width QMoE target sensitivity без повторной оптимизации failed QMoE decoder: это feasibility frontier, не quality claim.
6. Исправлен local benchmark contract: exact ggml q4_0 18 bytes/block layout (fp16 scale followed by 16 nibble bytes), CPU-reference validation, cold/warm timing, Vulkan timestamp attempt, device/driver/memory heaps, FP32-arithmetic fallback indexer, fail-fast dependency checks.
7. Построен global feasibility optimizer с разделением optimistic physical bounds, sensitivity estimates и UNKNOWN/BLOCKED measurements.

## Не выполнялось / не утверждается

- RX570/Vulkan execution не измерен: на VM нет Vulkan device. Все RX570 числа являются ANALYTICAL/PROJECTED sensitivity, не measurements.
- Качество reduced-width target и current QMoE/PLE target не восстановлено. PR29/PR30 quality blockers остаются контрпримерами.
- INT8/INT4 DFlash bytes являются projected payload lower bounds; scales/metadata/acceptance не измерены.
- Position-aligned raw routing trace отсутствует; измерен только ранее сохранённый adjacent-overlap summary для bounded calibration trace.
