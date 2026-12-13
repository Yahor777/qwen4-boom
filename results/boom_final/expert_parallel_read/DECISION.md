# DECISION: bounded QD2 parallel-read diagnostic for streamed experts

**Статус: INCONCLUSIVE для target speed; PASS для exactness на cloud diagnostic; НЕ GO и не default.**

## Гипотеза

При direct-I/O streaming experts последовательные чтения не используют queue depth NVMe. Ограниченный QD2 producer с одним helper thread и четырьмя pinned stage buffers может сократить disk-read critical path без изменения numerics.

## Что делает patch

`LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1` вместе с `LLAMA_BOOM_EXPERT_STREAM_PIPELINE=1`:

- разворачивает streamed expert jobs в исходном fill/chunk order;
- чётные jobs читает main thread через primary `llama_file`, нечётные — один helper через отдельный direct-I/O `llama_file` clone;
- использует 4 pinned host stages вместо 2, с event sync перед reuse;
- upload/hash/publication order остаётся исходным; helper exception ждётся и fail-closed до `slot_map`;
- убирает Windows-only serialization blocking `ReadFile` под глобальным mutex после central pacing, потому что она запрещала overlap даже для independent file handles.

## Exact hashes

- patch: `b28c52f295712bdf2ac3d7dcbd7652881b20111edb53320b3825bb26bae33c18`, 25067 bytes
- preimage `src/llama-moe-cache.cpp`: `d358f04a78cd8b55bc81f822db26428a8e2d9f531a8ca151263c7e73a4f0f738`
- preimage `src/llama-mmap.cpp`: `96312ec354f0907cdd02bd15f452e0120b113b6554d0d47ee9f648bf6a1d747c`
- postimage `src/llama-moe-cache.cpp`: `601d89953f2a3ccf77da7a2cffde621696813318ee3f3495174419762614635a`
- postimage `src/llama-mmap.cpp`: `6105b2322d81b018213e061b08ea33ac86cf070324f359f616469bbeb49060b3`
- `git apply --check`, forward apply и reverse restore: PASS.

## Результаты cloud/T4 diagnostic (не RX570 evidence)

Unpaced n32, 2 repeats, stdout exact `6f8edfeac219731a294822c4d10a69ba47195bfc734845ec79180330ff5b225d` во всех rows:

| config | mean decode | mean tok/s |
|---|---:|---:|
| pipeline off | 338.43 ms/token | 2.957 |
| pipeline v3 | 292.45 ms/token | 3.420 |
| QD2 producer | 241.37 ms/token | 4.143 |

QD2/v3 mean ratio: **1.212x**; QD2/off: **1.401x**.

n12 stats exact equality: stdout, FNV1a uploaded payload `50e80d40f1408763`, logical/physical ledger bytes, syscall count, hit/miss counts совпали. Read attribution снизилась с 4.549s до 2.823s; read+event sync с 4.673s до 2.994s. Helper CPU/helper wall = 6.327%; CPU occupancy низкая, основной worker time является I/O wait.

## Важный negative/control result

При `LLAMA_BOOM_IO_MAX_BPS=800000000` QD2 и pipeline-v3 практически одинаковы: 307.69 vs 308.54 ms/token. Ledger paced/logical/system bytes exact equal. Поэтому unpaced cloud speedup нельзя использовать как target claim: если central cap уже является bottleneck, queue depth не даёт выигрыша.

## RAM/CPU accounting

- Linux alignment512: v3 pinned staging 2 x 1,050,112 B; QD2 4 x 1,050,112 B; extra 2,100,224 B.
- Windows alignment4096 estimate extra 2 x 1,060,864 B.
- Один helper thread; stack — OS-dependent virtual/reserve, не counted as proven physical RAM. Single short Linux n8 maxRSS delta был только +16 KiB, но это не worst-case proof.

## Ограничения

Нет Windows compile/run, нет RX570/owner-PC evidence, нет target PASS. Pairwise QD2 lockstep — не deep producer ring. Additional direct-I/O clone делает one-time constructor alignment probe; это initialization behavior вне per-token expert streaming, хотя exact central ledger bytes/syscalls в validation совпали.

## Рекомендация

Интегрировать только как opt-in diagnostic default OFF или не интегрировать. Для любого target вывода нужен Windows compile и bounded RX570 A/B при canonical pacer. Если target QD1 уже упирается в physical/pacer cap, следующий приоритет — уменьшение bytes/read amplification, а не более глубокий queue.
