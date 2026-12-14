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


## n128 extension, byte/hit-miss only

После первого packaging был выполнен longer instrumented probe `n_predict=128` (`harness/run_cache_n128_stats.py`). stdout hash снова identical для всех cache sizes. Timing в этой таблице instrumented и не является clean speed row; важны bytes/hit/miss. Деление использует 127 eval output tokens и всё ещё включает prompt/cold start, но cold-start dilution лучше, чем у n32.

| cache MiB | stdout exact | expert stream bytes | stream MB/output approx | hit rate ubatch<=8 | misses |
|---:|:---:|---:|---:|---:|---:|
| 1024 | yes | 18,385,551,360 | 144.77 | 67.25% | 13602 |
| 2048 | yes | 5,320,212,480 | 41.89 | 90.52% | 3936 |
| 3072 | yes | 4,168,581,120 | 32.82 | 92.57% | 3084 |

Главное изменение интерпретации: n32 short-run был сильно cold dominated. В этом longer simple-arithmetic workload cache2048/3072 достигают `41.9/32.8 MB/output`, близко к ранее обсуждавшемуся порядку десятков MB/forward, но всё ещё выше owner budget `14 MB/accepted output` примерно в `2.3-3.0x`. Это не natural-text evidence: фактический stdout — incorrect repetitive string `2+2=5`, повторённая много раз (`results/cache_trace_n128.stdout.txt`), то есть workload экстремально repetitive/cache-friendly. cache1024 остаётся намного хуже (`144.8 MB/output`).



## Natural-code n128 extension, byte/hit-miss only

Для более realistic English code-generation prompt (`Write a complete Python function...`) выполнен отдельный instrumented n128 probe (`harness/run_cache_natural_n128_stats.py`). stdout hash identical across cache sizes; output начинается обычным не-repetitive Python code (`results/cache_natural_n128_1024.stdout.txt`). Timing instrumented, важны bytes/hit/miss.

| cache MiB | stdout exact | expert stream bytes | stream MB/output approx | hit rate ubatch<=8 | misses | instrumented tok/s |
|---:|:---:|---:|---:|---:|---:|---:|
| 1024 | yes | 24,061,255,680 | 189.46 | 59.35% | 17801 | 1.874 |
| 2048 | yes | 14,986,076,160 | 118.00 | 74.68% | 11087 | 2.787 |
| 3072 | yes | 11,018,895,360 | 86.76 | 81.38% | 8152 | 3.715 |

Это резко контрастирует с repetitive simple arithmetic n128 (`32.8 MB/output` at cache3072) и согласуется с прежним oracle evidence по natural/code corpora. Даже cache3072 остаётся примерно `6.2x` выше expert-byte budget `14 MB/accepted output` до учёта dense/output-head/PLE и physical amplification. Поэтому больший GPU cache не является путём к strict target в memory-realistic конфигурации; требуется уменьшение active routed payload/reuse на уровне представления или routing.

## Same-trace cache-policy comparison

Для того же n128 trace (`results/cache_simple_n128.mct`, sha256 `eaaee92e704a74b9c15212971ccd07205a91cc32410319ad0f665ae91cdf9ad8`) выполнен offline replay текущего class-CRF runtime policy и oracle сравнения (`results/cache_simple_trace_policy_compare.json`). Runtime measurements включают prompt/cold-start; simulator/oracle используют decode-only events, поэтому небольшие расхождения ожидаемы.

| approx cache | measured runtime hit | runtime-policy sim hit / miss MB per token | plain LRU oracle replay | LFU oracle replay | Belady future-knowledge bound |
|---:|---:|---:|---:|---:|---:|
| 793 slots / 1022 MiB | 67.25% | 68.12% / 137.88 | 54.82% / 195.43 | 58.36% / 180.10 | 83.49% / 71.39 |
| 1586 slots / 2044 MiB | 90.52% | 91.42% / 37.12 | 91.51% / 36.71 | 87.35% / 54.73 | 93.32% / 28.89 |
| 2379 slots / 3067 MiB | 92.57% | 93.27% / 29.09 | 93.28% / 29.08 | 93.26% / 29.16 | 93.32% / 28.89 |

Interpretation: current class-CRF policy helps substantially over plain LRU at small cache1024 and is close to LRU/Belady at cache2048+. However even the future-knowledge Belady bound remains `28.89 MB/token` at cache2048/3072 on this extremely repetitive workload, still above the `14 MB/accepted output` expert-byte budget before dense/output-head/other traffic. Thus cache policy tuning alone does not close the target gap; reducing active payload bytes or increasing representational reuse is still required. The large Belady gap at cache1024 (`137.9 -> 71.4 MB/token` optimistic bound) shows small-cache policy headroom, but Belady is not deployable and this repetitive trace must not be generalized to natural text.

## Интерпретация

1. cache1024 runnable и значительно медленнее из-за expert miss bytes.
2. cache2048 даёт главный выигрыш для этого workload; cache3072 почти не уменьшает bytes дальше, но добавляет примерно 1 GiB GPU memory per extra cache GiB в measured T4 process memory.
3. n32 short-run при cache3072 даёт около `98 MB/generated output` из-за cold-start; longer n128 simple workload снижается до `32.8 MB/output`, но всё равно остаётся выше owner target `14 MB/accepted output` без уменьшения активных expert bytes/amplification или повышения reuse.
4. Поскольку QD2 parallel-read под paced cap ранее почти не помогал, следующий bottleneck — не queue depth, а hit ratio/layout/activation reuse и реальный размер читаемого payload на expert.

## Limitations

- Нет RX570/Windows/owner-PC claim.
- Основная матрица короткая (`n32`) и cold dominated; n128 extension лучше, но это всё ещё один simple arithmetic greedy workload, не long-run natural-text steady-state floor.
- Промпт и cold-start включены в hit/miss/bytes; prompt-only 4 tokens, но cold cache effect существенен.
- Instrumented resource rows не использовать для скорости из-за diagnostic hashing; uninstrumented rows exact same stdout и предназначены для timing.
- `cache3072` peak T4 process memory `4859 MiB` не доказывает fit на RX570; это только cloud accounting.
- Нет изменения runtime/model; artifact только measurement.

## Следующие bounded steps

1. Записать long generated trace (минимум 256-512 decode tokens) с expert activation/miss identity, чтобы отделить cold-start от steady-state.
2. Сделать tensor-by-tensor active/expert byte ledger: expert payload size, alignment padding, duplicate reads, same expert reuse within/across layers.
3. Проверить pool-aligned I/O layout или group-aware cache policy против exact same activation trace; не повторять уже rejected cache ring без новых данных.
4. Оценить cache1024 как memory-safe baseline и cache2048 как performance reference; не assume cache3072 fits target budget. Natural-code evidence делает large-cache direction ещё менее перспективным как основное решение.
