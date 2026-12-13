# DECISION: Vulkan allocator/placement ledger v1

Статус: **PASS cloud compile/smoke diagnostic, не RX570 evidence**.

Гипотеза: следующий target blocker после paced reader — не чтение, а размещение/лимиты памяти Vulkan/WDDM. Для диагностики нужен machine-readable ledger каждой Vulkan allocation с purpose, requested/effective size, memory type/heap, heap budget/usage, process RSS/commit и lifetime.

Что добавлено additive patch `llama-pr65-vk-alloc-ledger-v1.patch`:

- env `GGML_VK_ALLOC_LEDGER=<path>` включает JSONL ledger, default OFF;
- success/failure/deallocation events со schema `qwen4boom.vk-alloc-ledger.v1`;
- requested logical size и effective Vulkan `mem_req.size`/allocation size;
- memory type index/property flags/heap index/heap size/budget/usage before/after allocation;
- `VK_EXT_memory_budget` теперь реально добавляется в device extensions, если поддерживается;
- allocation id, monotonic timestamp, lifetime для deallocation;
- Windows process RSS/private commit через `PROCESS_MEMORY_COUNTERS_EX`; Linux fallback использует VmRSS/VmSize только как diagnostic;
- purpose labels: backend buffer, pinned host pool, sync staging, imported host memory, constant IQ grid, prealloc buffers.

Cloud smoke на T4/Vulkan, streamed experts, batch1:

- 42 valid JSON rows;
- 22 unique successful allocation ids, 20/20 deallocation ids matched;
- max allocation `1,073,028,352` bytes;
- max heap usage delta `1,073,086,464` bytes;
- purposes включали `backend_buffer:Vulkan0`, pinned host pool, sync staging, prealloc buffers;
- run exit code 0.

Ограничения:

- это Linux cloud T4 diagnostic, не Windows/WDDM/RX570 measurement;
- failure path compiled, но не exercised в smoke run;
- Windows private commit нельзя интерпретировать как physical RAM;
- deallocation `before` intentionally empty, `after` является post-free state;
- более granular tensor-level naming требует higher-level placement instrumentation;
- GGUF metadata pacing/coverage out of scope, coordinator v4 owns it.

Вывод: patch готов для bounded Windows/RX570 diagnostic integration поверх coordinator v2. Он ничего не оптимизирует и не меняет numerics/default behavior; он делает observable allocation blocker перед следующими placement изменениями.
