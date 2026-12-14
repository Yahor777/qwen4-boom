# Devin3 bounded runtime: решение

Статус: **INCONCLUSIVE / NEEDS_WINDOWS_GUARD**. Это не release evidence и не Windows/RX570 результат.

## Что доказано на cloud Linux

1. `llama-bounded-io-runtime.patch` для pinned llama.cpp `59b716523f1ba73be12a9f0f51eb4c072b7fa523`:
   - direct/unbuffered I/O стал fail-closed при `LLAMA_BOOM_IO_FAIL_CLOSED=1`;
   - tensor-sized staging заменён fixed reusable stage;
   - добавлены logical/system/direct/buffered/alignment/fallback/stage counters;
   - `LLAMA_BOOM_IO_LEDGER` пишет machine-readable ledger.
2. C++ synthetic `qwen4exp-moe.gguf` load с `-lm dio`, stage 1 MiB:
   - logical tensor bytes `19,214,884`;
   - system read request `19,499,040`;
   - buffered bytes `0`, fallback `0`;
   - reusable file stage peak exactly `1,048,576`, allocations `1`;
   - llama memory breakdown: model `19,215,072`, context `570,368`, compute `2,597,088` bytes.
3. `test-llama-mmap`: 7/7 тестов pass в обычном режиме и 7/7 при fail-closed.
4. Tiny synthetic exactness control: mmap vs direct-I/O дали одинаковые 4 output tokens `331f589` при fixed seed/flags. Это не full-model exactness.
5. Python reference provider и bounded double-buffer prefetch: 7/7 pytest pass, включая exact roundtrip, semaphore-enforced 2-slice pipeline cap, guard failure injection.
6. Synthetic 128 MiB direct-I/O microbench на cloud Linux:
   - 1 MiB stage: sequential 584.70 MiB/s, random 572.83 MiB/s;
   - 4 MiB stage: sequential 633.69 MiB/s, random 571.08 MiB/s;
   - 16 MiB stage: sequential 798.08 MiB/s, random 663.72 MiB/s.
   Это только cloud/synthetic measurement, не целевой диск/Windows.

## KV/indexer distinct references

Не смешиваю два разных ledger:

- tensor-derived BF16 upper reference текущей архитектуры, не runtime allocation: полные attention layers `[3,7,11,15,19,23,27,31,35,39]`; `20,480` K/V + `2,560` indexer = `23,040 B/token/sequence`, то есть `2.812 GiB` at 128Ki и `22.5 GiB` at 1Mi;
- owner q4 layout warning: `7,200 B/token/sequence`, то есть `0.879 GiB` at 128Ki и `7.031 GiB` at 1Mi, recurrent state/overhead excluded.

Вывод coordinator update сохраняется: explicit compressed/offloaded KV placement обязателен для strict gates.

Coordinator ledger inputs из PR55 `33e09d8` учтены как static logical inputs, не runtime proof: dense PLE projections `40.156 MiB/token`; sparse PLE logical rows малы, но physical random-read amplification не измерен; mmproj fixed payload `614,194,528 B` нельзя считать free в strict attributable RAM.

## QSA compact indexer control

Контрольная модель подтверждает mission hypothesis и exact mapping/pooling/rollback/shift на bitwise/control tests:

- hypothesis legacy layout: `5120*T` bytes across 10 QSA layers;
- hypothesis compact layout: `2560*(T+ceil(T/4))` bytes across 10 layers;
- asymptotic indexer-only saving для этой hypothesis: 37.5%;
- at 128 Ki: hypothesis indexer `671,088,640` -> `419,430,400` bytes;
- если применять эту hypothesis только к owner q4 warning `7200 B/token/sequence`: total at 128 Ki `0.879 GiB` -> estimated `0.645 GiB`, at 1 Mi `7.031 GiB` -> `5.156 GiB`.

Эти числа не смешиваются с tensor-derived BF16 reference выше. Runtime layout llama.cpp пока **не изменён**: текущий QSA cache хранит raw|pooled double width per token. Поэтому compact indexer пока не integration candidate.

## Allocator/budget audit

`allocation_budget_proof.json` теперь содержит lifetime/peak model для file stage, async/sync loader staging, Python double-buffer slots, MoE cache banks, KV/QSA context memory, Vulkan driver buffers и unresolved file-backed page cache. Это модель attribution с measured synthetic proof, а не strict whole-system ledger.

- Vulkan allocator выделяет `VkDeviceMemory` per backend buffer и логирует allocation, но не имеет whole-device hard VRAM budget/PCIe ledger; memory-type fallback может перенести давление в host-visible/system memory.
- MoE cache имеет собственный byte budget и fixed slot banks, но это не общий hard cap процесса/устройства.
- Windows guard реализует Job Object path для process memory, polling stop thresholds и cleanup только своего child cwd; Job Object и физическая topology ещё не проверены на Windows.

## Что отсутствует до strict gate

- реальный Windows/RX570 запуск и validation Job Object;
- file-backed resident/page-cache attribution;
- physical SSD sector attribution on Windows;
- physical-core mapping на Ryzen 5 5600;
- VRAM/PCIe driver counters;
- runtime compact QSA layout и bitwise exactness против текущего layout;
- integration с future compact weight format и full-model evidence.

Machine-readable handoff: `windows_guard_runtime_handoff.json`, validation: `worker_handoff_validation.json` = valid.
