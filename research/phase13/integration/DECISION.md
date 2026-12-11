# Phase13 Agent1 DECISION

## Вердикт

**REAL GENERATION PASS / INTEGRATION NO-GO / NOT A RELEASE.**

Полностью реальная модель на CPU-only VM загружена и генерирует текст из SHA256-verified compact diagnostic weights: target-only и DFlash2 оба работают. Mock/fake weights не использовались. Однако greedy exactness baseline-vs-speculative **FAIL** на width1/2/4/8 для reasoning prompt и на длинном no-thinking ответе даже при width1. Короткий stop-controlled no-thinking ответ совпал. Контроль native MTP width1 дал **token-identical** тот же divergent output, что и DFlash2 width1, при разных draft architecture/acceptance counters; это поддерживает гипотезу общей batched-verification numerics. Дополнительный direct logits probe measured serial-vs-batch differences up to **2.22073746** absolute и **1/16 argmax flip** на near tie, хотя общий rollback bug полностью не исключён.

Это не RX570 measurement. Устройство выполнения — shared Xeon CPU VM без GPU/Vulkan. Все скорости являются diagnostic CPU evidence only.

## Что измерено

- compact diagnostic artifact: **22,415,513,376 bytes**, на **12,415,513,376 bytes** выше decimal 10GB.
- target-only server median accepted output в одном baseline run: см. `RUNTIME_PROFILE.json`.
- DFlash2 width2 в одном run: accepted output около 15.1 tok/s на CPU VM, draft acceptance около 0.679, mean len 2.333; width matrix находится в raw benchmark outputs.
- peak RSS target-only llama-cli: **11133779968 bytes**; DFlash2 CLI: **11679821824 bytes**.
- target recurrent rollback active: `n_rs_seq=1`, `rs_replay=true`; draft `n_rs_seq=0`. Поэтому отсутствие recurrent rollback support само по себе не объясняет exactness failure; MTP/DFlash control дополнительно указывает на общий verification path, а не на DFlash feature tap.

## Размерный факт

`target shard1` alone = **9,752,076,384 bytes**. Даже если PLE shard2 полностью удалить, уже почти весь 10GB budget исчерпан до draft/mmproj/runtime buffers. Routed expert payload в shard1 около **7,851,737,088 bytes**. PLE compression alone mathematically cannot reach <=10GB.

## Compact codec implementation

- PLERC1/PLENC1 diagnostic converter/loader implemented and tested; bounded conversion from real GGUF IQ4_NL PLE rows succeeded.
- Full uniform PVQ17 conversion is computationally blocked on this VM: measured pilot rate roughly 2.7k rows/s => roughly 16.7h for 160M rows before packing. Quality remains PR42 NO-GO.
- MQE1 converter implemented; real layer10 expert0/7 slices extracted from GGUF and encoded. 4-bit relative L2 vs already-quantized GGUF source is roughly 0.11–0.17 depending matrix/expert. Quality remains PR44/PR45 NO-GO.

## Что blocking release

1. Speculative greedy equivalence FAIL. Native MTP и DFlash2 diverge identically; direct serial-vs-batch logits probe measured max abs diff 2.22073746 and 1/16 argmax flip. Leading measured explanation — numerical batch sensitivity в target verification/recurrent scan, но shared rollback bug не исключён. Поэтому exactness FAIL остаётся correctness blocker, даже если механизм numerical, а не draft-quality.
2. Нет quality-approved compressed experts или PLE.
3. Нет RX570 execution: kernel execution, VRAM/PCIe bandwidth, routed expert residency/cache и end-to-end accepted tok/s остаются blocked locally.
4. Vision inference есть только synthetic smoke test (real mmproj execution, correct colors/text on simple input), не quality benchmark.
5. Нет 3 repeats/context 8K/32K complete benchmark matrix.

## Immediate next technical step

Следующий exactness control: сравнить recurrent state rollback/replay напрямую и/или реализовать batch-invariant verification kernels. Controls уже показывают: `-fa off` не исправляет width1 divergence; f32 KV удлиняет common prefix (163 chars vs 63), но не исправляет FAIL. Уже известно, что native MTP width1 и DFlash2 width1 дают token-identical divergent output, а serial-vs-batch logits flip measured, поэтому DFlash feature tap не является leading explanation. Не оптимизировать скорость до прохождения correctness control.
