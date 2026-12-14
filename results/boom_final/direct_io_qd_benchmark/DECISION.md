# DECISION: portable direct-I/O queue-depth probe

## Статус

Artifact/tooling PASS. Linux cloud run completed; это не RX570 evidence и не inference speed claim. Owner PC не использовался.

## Что добавлено

`runtime/boom_final/tools/direct_io_qd_benchmark.cpp`: portable C++17 probe для production expert-size payload class `1351680 B` random aligned direct-I/O reads. Linux использует `O_DIRECT`, Windows `FILE_FLAG_NO_BUFFERING`; QD реализован как один synchronous reader thread и один direct file handle на queue slot. Каждый QD получает distinct deterministic random stream, чтобы не читать один и тот же блок повторно.

Exact commands and caveats: `direct_io_qd_commands.json`.

## Linux cloud validation

Source sha256 `8a46ccfd6611276d4d4464251644db7099ac1aee7adab582a4e1c0c46fe7c42d`. Repeat artifact `linux_cloud_t4_qd_repeat.json`, 3 seeds x 256 reads per QD:

| QD | MB/s values | mean | ratio to QD1 |
|---|---:|---:|---:|
| 1 | `[884.005, 1067.722, 989.954]` | `980.560` | `1.000x` |
| 2 | `[1545.419, 1637.313, 1677.304]` | `1620.012` | `1.652x` |
| 4 | `[3033.416, 2725.914, 2871.779]` | `2877.036` | `2.934x` |

Cloud result shows material QD scaling, but virtualized storage/cache behavior makes it only a hypothesis for target Lexar/NVMe. Owner target evidence already exists only for QD1 (`884.931 MB/s` expert-size random); QD2/QD4 target values remain unmeasured and must not be inferred.

## Implication

A bounded parallel-read producer is worth evaluating as a distinct opt-in diagnostic because the dominant corrected pipeline term is disk read and the portable probe shows possible QD scaling. It is not justified as a GO or default-on change: target QD scaling is unknown, memory must remain bounded, and exact byte/hit/miss equality plus the pipeline v3 sync contract must be revalidated.
