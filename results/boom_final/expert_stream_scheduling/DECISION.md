# DECISION: production expert-stream scheduling / I/O overlap closure

Статус: **FAIL CLOSED для дополнительного exact runtime scheduling win >10% сверх уже validated canonical `pipeline+parallel-read`**. Это T4/Linux/Vulkan diagnostic only, не RX570 proof и не owner PC result. Это не отрицание пользы canonical parallel-read: при cache1024 он сам даёт >20% в данном diagnostic, но он уже является текущей owner/runtime instruction. Нового scheduling механизма сверх него не найдено; read-depth не итерировался.

## Гипотеза и формула

Гипотеза lane: если после `pipeline+parallel-read` остаётся большая сериализация direct-I/O/upload, то exact scheduling может дать дополнительный выигрыш `>10%` без изменения bytes/tokens.

Использованная декомпозиция для одного запроса/серии:

```text
T_proc = prompt_ms + predicted_ms
T_stream_counters = stream_read_ns + stream_event_sync_ns + stream_upload_submit_ns
T_residual = T_proc - T_stream_counters
effective_stream_MB/s = stream_read_bytes / stream_read_ns
```

`stream_read_ns` — main-thread direct-I/O wait (`primary` плюс ожидание parallel helper), не сумма helper wall time. `stream_event_sync_ns` — ожидание reuse pinned stage после async upload. `stream_upload_submit_ns` — submit upload, а не полное GPU compute time. Остаток содержит GPU graph execution, CPU/server scheduling, зависимости запуска kernel и неразложенные накладные расходы; это не proof одного компонента.

## Точные входы и запуск

Модель denseC integrated blk40 MTP:

```text
/home/ubuntu/models/Qwen4-Boom-denseC-splithead-integrated-mtp-q2nextn.gguf
bytes=19,200,874,912
sha256=57d6e31878e4fc82cc179612a75256804d0cf6eb5021e442dcfdb66458a23471
```

Server binary sha256 в этих runs: `16560d3c6c9376e211161a6fe004c90248840ac1d1307bd5039b0d5d561e2445`.

Shape: `nmax1/nmin1/pmin0`, `math+code`, `n48`, one repeat, `t2/b2/ub2`, strict `taskset -c 0,1`, `pipeline=1`, stats-nohash, exact Vulkan controls, `--no-warmup`, unpaced (`LLAMA_BOOM_IO_MAX_BPS` unset), default stage 1MiB. Точный script: `run_scheduling_matrix.sh`; summarizer: `summarize_scheduling_matrix.py`; JSON: `expert_stream_scheduling_summary.json`.

## Новый unpaced integrated-MTP control

| cache / arm | accepted decode tok/s | end-to-end tok/s | logical read MB/output | CPU ms/output | VmRSS bytes | VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|
| 1024 parallel OFF | 3.036511 | 2.247524 | 250.390901 | 95.416667 | 1,330,368,512 | 2623 |
| 1024 parallel ON | 3.789676 | 2.819121 | 250.390901 | 99.895833 | 1,332,543,488 | 2623 |
| 1024 ON/OFF | **1.248036x** | **1.254323x** | 1.0x | +4.479167 | +2,174,976 | 0 |
| 3584 parallel OFF | 6.605932 | 4.260517 | 114.556715 | 67.500000 | 1,334,738,944 | 5184 |
| 3584 parallel ON | 7.206933 | 4.840237 | 114.556715 | 74.375000 | 1,336,717,312 | 5184 |
| 3584 ON/OFF | **1.090979x** | **1.136068x** | 1.0x | +6.875000 | +1,978,368 | 0 |

Exactness: token arrays exactly identical in both on/off comparisons for math/code; token/content hashes also match. Logical stream bytes are exactly unchanged (`ratio=1.0`). Draft acceptance не использовалась как output inflation; counted only final accepted completion tokens.

## Counter decomposition

| cache / arm | direct-I/O main wait ms/output | event sync ms/output | upload submit ms/output | effective stream MB/s during wait | counter fraction of server processing | residual ms/output |
|---|---:|---:|---:|---:|---:|---:|
| 1024 OFF | 336.386 | 4.703 | 2.644 | 743.792 | 0.774688 | 99.972 |
| 1024 ON | 241.119 | 8.302 | 2.665 | **1037.667** | 0.713134 | 101.405 |
| 3584 OFF | 146.429 | 3.366 | 0.940 | 781.746 | 0.645582 | 82.752 |
| 3584 ON | 117.063 | 8.007 | 1.168 | **977.855** | 0.614644 | 79.146 |

Интерпретация:

1. Parallel-read увеличивает effective stream throughput до примерно `0.98-1.04 GB/s` в этом cloud diagnostic. Это unpaced, без artificial pacer. При этом direct-I/O wait остаётся потому, что половина чтений intentionally выполняется primary thread, а helper читает вторую половину; физический/virtio backend уже близок к saturated aggregate throughput.
2. Upload event sync не является большим остаточным bottleneck: `8.0-8.3 ms/output` при ON против `3.4-4.7 ms/output` при OFF. Он вырастает при ON из-за четырёх rotating stage buffers, но остаётся мал относительно direct-I/O wait.
3. Upload submit ещё меньше: `~1-2.7 ms/output`.
4. Residual `79-101 ms/output` не является evidence свободного I/O overlap. Это GPU/CPU graph execution, server scheduling и dependency serialization; counters не показывают отдельный large upload/event serialization bottleneck, который можно убрать scheduling-only.
5. `parallel_helper_wall` нельзя прибавлять к main-thread wait как serial cost: он intentionally overlapped. Helper CPU cost есть (`~4-7 ms/output` total process CPU delta), но не большой в этой disk-bound shape.

## Pacer audit против unpaced

Существующий fixed1.4GB/s cache3584 control уже измерял parallel ON: decode `6.894960`, end-to-end `4.550777`. Новый unpaced parallel ON: decode `7.206933`, end-to-end `4.840237`, exact same token/content hashes и exactly same read bytes.

| comparison | decode ratio | end-to-end ratio |
|---|---:|---:|
| unpaced / fixed1.4, parallel ON | **1.045247x** | **1.063607x** |
| unpaced / fixed1.4, parallel OFF | **1.017344x** | **1.015594x** |

Таким образом fixed1.4GB/s почти не скрывает большой дополнительный unpaced headroom. Ранее измеренный переход `0.8 -> 1.4GB/s` был rate sensitivity/byte-cost evidence, не proof того, что scheduling может превысить byte/bandwidth floor.

## Почему stage-size sweep не выполнялся

Полный sweep `1/4/8/16MiB x 800/1400MB/s` признан low-value/duplicative после audit counters:

- stage size не уменьшает logical bytes и не уменьшает miss count; он только группирует consecutive missing experts в chunk;
- default 1MiB уже даёт average read size `676.7-679.0KiB/request` при основном expert payload `450,560B` для 40 streamed `ffn_down_exps` tensors (Q3_K), то есть часть adjacent runs уже группируется;
- under fixed-rate pacing wait определяется bytes/rate, а не числом syscalls, поэтому большой stage не может дать >10% при том же byte ledger;
- unpaced parallel ON уже показывает effective stream throughput около `1GB/s`; нет counter signature syscall-bound или upload-serialization-bound residual;
- read-depth4 уже координатором re-found как exact PASS but speed fail-closed: `6.16 vs 6.50 tok/s`, event sync `+54%`, helper CPU `2.14x`; deeper/wider scheduling не итерировался.

Это не absolute impossibility claim для любого future storage backend. Если owner hardware trace покажет syscall-bound small-request regime, stage-size можно reopen как separate bounded experiment. В текущих counters такого signal нет.

## Ограничения

- T4/Linux/Vulkan only; нельзя переносить absolute tok/s или `~1GB/s` на RX570/Ryzen/NM620.
- Short math+code, n48, one repeat, no long-context/ten-concurrent validation.
- Process/disk read bytes — kernel/process diagnostic counters, не complete physical SSD proof.
- Counter decomposition lifetime-scoped к prompt+decode; decode-only decomposition была бы prompt-contaminated. Startup excluded из denominator, поэтому fractions не являются full end-to-end fractions.
- Один облачный storage backend; owner SSD random/sequential behavior может отличаться.
- Не проверялись speculative prefetch, host-tier, payload changes или read-depth iterations — они вне scope/закрыты.

## Final decision

**FAIL CLOSED для новой I/O-overlap/scheduling optimization сверх canonical parallel-read.** Exact remaining scheduling win `>10%` не обнаружен. Canonical parallel-read remains justified as an opt-in/runtime instruction: cache1024 unpaced decode `1.248x`, end-to-end `1.254x`; cache3584 unpaced decode `1.091x`, end-to-end `1.136x`, with exact tokens/bytes and small RAM/CPU cost. Но дальше residual wall time dominated by byte/bandwidth floor plus GPU/dependency execution, not by removable upload/event scheduling serialization.

**Не делать дальше в этой lane:** no stage-size sweep, no deeper read depth, no speculative prefetch, no host-tier, no owner-instruction change, no RX570 claim.
