# Phase 2B: методологический аудит

## Состояние репозитории и среды

- Базовый commit Phase 2: `7b0c7e2d4e5f5138e936360b0202570fbbcd00dd`.
- Новая ветка: `devin/phase2b-functional-limits`.
- `main` не изменялся; предыдущие результаты не удалялись.
- GGUF artifacts уже существуют и не скачивались заново.
- T4 доступна: 15360 MiB VRAM; после restart драйвер работает.
- Свободно около 23.3 GB диска и около 30.8 GB available RAM на research VM.
- Это не target environment Ryzen/RX570.

## Исправление единиц

Внутренние расчёты Phase 2B используют bytes:

- 100 MB/s = 100,000,000 bytes/s;
- 1 GiB = 1,073,741,824 bytes;
- 1 MiB = 1,048,576 bytes.

Проверка пользовательского замечания подтверждена: uniform active routed traffic равен 360.875 MiB/token = **378.404864 MB/token**. Предыдущие bandwidth-only числа были немного завышены из-за смешения MB/MiB.

Пересчитанные Phase 2 reference bounds:

| policy/cache | miss MB/token | bandwidth-only max tokens/s at 100 MB/s |
|---|---:|---:|
| 1 GiB LRU, old 512-token trace | 128.32 | 0.779 |
| 1 GiB old loose oracle approximation | 70.84 | 1.412 |
| 2 GiB LRU | 73.86 | 1.354 |
| 4 GiB LRU | 32.43 | 3.084 |
| 4 GiB old loose oracle approximation | 20.21 | 4.949 |

Это всё ещё bandwidth-only upper bounds без latency/IOPS/compute/page-cache overhead.

## Исправление oracle cache

Phase 2 oracle был некорректно назван upper bound: capacity в bytes преобразовывалась в count capacity через mean object size, а затем применялся count-based Belady. Это не строгий bound для variable-size byte-weighted caching.

Phase 2B реализована fractional interval relaxation в `experiments/phase2b_cache_lp.py`:

\[
\max \sum_i s_i z_i
\]

при ограничениях:

\[
0\le z_i\le1,\qquad \sum_{i\in A(t)} s_i z_i\le C\quad \forall t.
\]

Каждая переменная соответствует интервалу между consecutive accesses одного object. Если объект сохранён на всём интервале, следующий access не требует повторного чтения его bytes. First accesses — unavoidable cold misses.

Почему это optimistic relaxation, а не строгий implementable oracle:

1. целочисленная caching policy relaxуется до fractional retention;
2. предполагается offline knowledge of future trace;
3. prefetch не имеет latency cost;
4. partial intervals допускаются;
5. не моделируются IOPS, queueing, alignment, page granularity, computation и memory-copy cost;
6. variable-size packing моделируется только через aggregate bytes.

Следовательно LP является **mathematically valid optimistic upper bound для идеализированной offline byte-cache модели**, но не является доказательством достижимой производительности. Его нельзя называть строгим пределом для полной системы; полная система медленнее.

### Small validation

`results/phase2b/cache_lp_small_validation.json`: на маленьком synthetic trace LP совпал с exhaustive integral offline interval optimum (gap 0). Это проверяет implementation consistency, но не доказывает integralness в общем случае.

`results/phase2b/cache_lp_fractional_gap_example.json`: найден контрпример с LP optimum 8 против integral offline optimum 6. Поэтому LP действительно relaxation и может завышать achievable cache hits.

### Real 32-token bounded trace

Для первых 32 captured calibration tokens (10,240 expert accesses, exact object bytes):

| capacity | LRU hit bytes | LFU hit bytes | fractional LP upper bound | LP bandwidth-only max tokens/s |
|---|---:|---:|---:|---:|
| 0.5 GiB | 0.585 | 0.570 | 0.728 | 0.970 |
| 1.0 GiB | 0.714 | 0.715 | 0.787 | 1.238 |
| 2.0 GiB | 0.783 | 0.784 | 0.787 | 1.238 |
| 4.0 GiB | 0.787 | 0.787 | 0.787 | 1.238 |

В этом коротком trace уже при 2 GiB почти весь reusable working set помещается; поэтому верхняя граница быстро упирается в cold misses. Static frequency в файле сравнивать напрямую нельзя: она evaluated only on second half, а LP/LRU на full stream.

Главное следствие не изменилось: даже idealized offline fractional bound на этом trace даёт только порядка **1.24 tokens/s** при 100 MB/s. Но sample слишком мал и является teacher-forced WikiText, поэтому это не универсальный generation result.

## Фактическая память

Нельзя считать все 2 GiB RAM + 3 GiB VRAM свободным expert cache. Нужно вычесть как минимум:

- non-expert dense weights или их streaming/staging;
- KV cache и recurrent/linear-attention states;
- activations и temporary ggml buffers;
- output head/embedding access buffers;
- allocator/workspace overhead;
- GPU staging and command buffers;
- decompressed temporary expert blocks;
- OS/file-backed page cache только если она не нарушает RAM accounting.

Phase 2 baseline на research VM показал process RSS max 17.1–23.6 GB и GPU memory около 3.0 GB. Это не strict target measurement, но демонстрирует, что текущий llama.cpp configuration далёк от RAM ≤2 GiB. Все cache capacities в trace simulation являются hypothetical expert-cache budgets, а не доказанные доступные объёмы на target machine.

## Storage budget correction

Проверка пользовательских чисел на текущем inventory:

- current core tensor bytes: 14.4606 GiB;
- routed experts main 40 layers: 11.2773 GiB;
- non-expert core: 3.1832 GiB = **3.41795 decimal GB**.

После вычитания non-expert core из 10,000,000,000 bytes:

| PLE | PLE decimal GB | remaining for routed experts | bits/original routed parameter |
|---|---:|---:|---:|
| scalar 1-bit, 18 B/row | 2.880 | 3.702 GB | 0.919 |
| scalar 2-bit, 34 B/row | 5.440 | 1.142 GB | 0.284 |

Расчёт пользователя подтверждается. Это необходимое условие, не proof of impossibility, но оно показывает требуемую экстремальность routed expert representation ещё до metadata/tokenizer/compensation overhead.
