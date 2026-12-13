# Expert cache size / I/O amplification diagnostic

## Статус

**PASS как measurement artifact; не patch и не target-hardware result.** Все прогоны deterministic greedy и stdout hash identical для cache1024/2048/3072. Данные показывают, что в production-shaped streaming режиме основная проблема после read-overlap — количество expert bytes, а не submit/encoding. Это короткий cold 32-token diagnostic на cloud T4, поэтому steady-state floor нужно измерять длинным trace.

## Методика

Модель:

```text
Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf
bytes 19,147,716,088
sha256 1eeb047f7adc29e99b0aa609996904bfe68800c837455e2fa9290c3f5c6e60e1
```

Команда в `harness/run_cache_matrix.py` и `harness/measure_cache_resources.py`: `llama-completion`, ctx512, b8/ub8, `-ngl all`, direct-I/O, `-cmoe`, `--moe-cache-cpu-share 0.0`, prompt `2+2=`, `n_predict=32`, greedy seed123, pipeline ON, parallel-read OFF. Vulkan Polaris-like disables включены. Скорость брать из uninstrumented `cache_matrix.json`; byte/hit-miss stats брать из instrumented `cache_resources.json` / `cache*.stats.json`, потому что diagnostic FNV hashing влияет на timing.

## Результаты

| cache MiB | stdout exact | unpaced tok/s | paced 800MB/s tok/s | expert stream bytes | stream MB/output approx | hit rate ubatch<=8 | misses | bytes/miss | peak T4 proc MiB |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | yes | 3.452 | 3.266 | 5,836,554,240 | 188.28 | 60.07% | 4318 | 1,351,680 | 2810 |
| 2048 | yes | 6.477 | 6.311 | 3,134,545,920 | 101.11 | 78.55% | 2319 | 1,351,680 | 3834 |
| 3072 | yes | 7.024 | 6.494 | 3,037,224,960 | 97.97 | 79.22% | 2247 | 1,351,680 | 4859 |

`stream MB/output approx` делит total stream bytes на 31 eval output tokens; prompt/cold-start включены, поэтому это short-run approximation, а не чистый asymptotic decode floor.

Observed scaling:

- cache1024 -> cache2048: misses `-46.3%`, expert stream bytes `5.837 -> 3.135 GB`, unpaced decode `3.45 -> 6.48 tok/s`.
- cache2048 -> cache3072: misses только `-3.1%`, bytes `3.135 -> 3.037 GB`, speed `6.48 -> 7.02 tok/s`.
- Mean bytes per miss exactly `1,351,680 B` in all rows. Это объясняет, почему даже десятки miss events/forward дают ~100MB/output в этом short workload.
- Paced total logical read bytes incl initialization/model/GGUF traffic: `7.905 GB` cache1024, `5.201 GB` cache2048, `5.103 GB` cache3072. Nonstream constant component около `2.066-2.068 GB`; его нельзя считать steady per-token cost.
- `system_read_request_bytes` почти совпадают с logical read bytes; это syscall request accounting, не proof of physical device sectors.
- max RSS в instrumented rows около `726 MiB`, плюс pinned stage `2 * 1,050,112 B`; cloud measurement only.

## Интерпретация

1. cache1024 runnable и значительно медленнее из-за expert miss bytes.
2. cache2048 даёт главный выигрыш для этого workload; cache3072 почти не уменьшает bytes дальше, но добавляет примерно 1 GiB GPU memory per extra cache GiB в measured T4 process memory.
3. Даже при cache3072 short-run expert stream остаётся около `98 MB/generated output`, что несовместимо с owner target `14 MB/accepted output` без уменьшения активных expert bytes/amplification или повышения reuse.
4. Поскольку QD2 parallel-read под paced cap ранее почти не помогал, следующий bottleneck — не queue depth, а hit ratio/layout/activation reuse и реальный размер читаемого payload на expert.

## Limitations

- Нет RX570/Windows/owner-PC claim.
- Короткий cold workload `2+2=`, 32 output tokens; нельзя использовать как long-run steady-state floor.
- Промпт и cold-start включены в hit/miss/bytes; prompt-only 4 tokens, но cold cache effect существенен.
- Instrumented resource rows не использовать для скорости из-за diagnostic hashing; uninstrumented rows exact same stdout и предназначены для timing.
- `cache3072` peak T4 process memory `4859 MiB` не доказывает fit на RX570; это только cloud accounting.
- Нет изменения runtime/model; artifact только measurement.

## Следующие bounded steps

1. Записать long generated trace (минимум 256-512 decode tokens) с expert activation/miss identity, чтобы отделить cold-start от steady-state.
2. Сделать tensor-by-tensor active/expert byte ledger: expert payload size, alignment padding, duplicate reads, same expert reuse within/across layers.
3. Проверить pool-aligned I/O layout или group-aware cache policy против exact same activation trace; не повторять уже rejected cache ring без новых данных.
4. Оценить cache1024 как memory-safe baseline и cache2048 как performance reference; не assume cache3072 fits target budget.
