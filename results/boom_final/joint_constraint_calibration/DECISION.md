# DECISION: calibrated joint-constraint coefficients

Статус: **CONDITIONAL NO-GO для текущего solver witness под strict gates**. Это не blanket impossibility proof: отрицательный вывод относится к проверенным arithmetic survivor/witness и текущим measured coefficients. Новая качественно-passing compact representation или доказанное major overlap/fusion может изменить вывод.

## Гипотеза и формула

Owner/coordinator solver witness воспроизводится как serial scan model:

\[
T = scan_{gpu}/(0.7 \cdot 224\,GB/s) + scan_{host}/(40\,GB/s) + other
\]

для `other=2ms`. Репродукция точная:

- 10x128Ki scan `1,082,079,076 B`, scan time `6.9010145 ms`, total `8.901015 ms`;
- 1x1Mi scan `1,247,229,796 B`, scan time `7.9542717 ms`, total `9.954272 ms`;
- grid counts `155520`, memory-primary `2986`, scan-pass `2557/155/15/0`, no 10x1Mi.

Маржа witness: `1.098985 ms` для 10x128Ki и всего `45.728 us` для 1x1Mi. Best 60% survivor margin `115.617 us`.

## Measured coefficients

Machine-readable output: `joint_constraint_calibration.json`, sha256 `ff3390ef400b596a84bfd9ffaec8382560c45442c41887c4c276d66ef9ee2085` at generation time before this DECISION file was added. Все timing ниже — Linux cloud T4 Vulkan polarislike diagnostic или cloud virtualized storage; это **не RX570 evidence**.

Ключевые коэффициенты:

- current production nonmatmul critical path: `7.993776 ms/token`; solver fixed other `2 ms`; excess `5.993776 ms/token`.
- exact validated fusion direct-category reductions: SCALE/UNARY+GDN q/k scale total около `0.508 ms/token`; optimistic total-kernel diagnostic upper около `0.788 ms/token`.
- even after direct-category fusion estimate: nonmatmul `7.486 ms/token`, excess `5.486 ms/token` over solver `2 ms`.
- replacing witness `other=2ms` by measured nonmatmul gives `14.895 ms` 10x128Ki and `15.948 ms` 1x1Mi; after fusion estimate `14.387/15.440 ms`. Оба FAIL 10ms.
- dense production effective scan rates by major op: qkv/q4 `206.0 GB/s`, ssm_out/q6 `110.7`, hc down+inject/q8 `98.1`, output head/q5 `237.5`, router/f32 `159.1` decimal GB/s on T4. Uniform `156.8 GB/s` RX570 theoretical 70% is therefore not a calibrated per-op model.
- recurrent state arithmetic: full recurrent state `62,914,560 B/seq`; read+write lower bound `125,829,120 B/token`; solver conservative SSM read+write `132,330,292 B/token`. Measured GDN `796–952 us/token`, apparent state R/W `132.1–158.0 GB/s`. SSM conv + set_rows already `~286 us/token` at short context outside the GDN scan kernel.
- current implementation context scaling at 256/3584/14080/28160 positions:
  - FLASH median `261.824/585.184/1219.808/1146.848 us`;
  - LIGHTNING `120.096/118.624/207.936/266.368 us`;
  - GET_ROWS `336.544/451.520/948.640/1201.664 us`;
  - GDN `804.704/801.600/952.256/796.320 us`.
  These fits are noisy descriptive coefficients, not asymptotic proof. Current FLASH still receives dense-shaped K/V, so it is not evidence for solver sparse q4 gather.
- streamed expert path: measured miss stream `~182.4 MB/token`, `~267.5 requests/token`, stream read `~326 ms/token`, aggregate logical read throughput `~0.559 GB/s`, upload submit `~74.6 ms/token`; these are synchronous critical-path coefficients, not intrinsic device latency.
- independent O_DIRECT cloud probe: 4KiB read avg `~0.106 ms`; 64KiB `~0.235–0.306 ms`; 1MiB `~1.0–1.18 ms`; expert-pair-sized 1,351,680B `~1.33–1.55 ms`; writes 4KiB `~0.054 ms`, 64KiB `~0.107 ms`, 1MiB `~0.882 ms`. Virtualized cloud storage, no physical write-amplification proof.
- accepted-yield rule: minimum accepted outputs per verification pass is `physical_ssd_read_bytes_per_pass / 1e6` at 100 output tok/s and 100MB/s. Examples: full routed active scan with no reuse `432.5376`, measured current streamed misses `~182.4`, corrected whole-pool pager trace `0.58496` per position but synthetic one-layer/not production proof.

## Resource/use evidence

Context32k run completed rc0 in `147.835s`; sampler peak GPU utilization `99%`, peak power `89.48W`, peak GPU memory `4372 MiB`; CPU median low because measurement mostly GPU/prefill. VM retained about `121 GiB` available RAM and `404 GiB` free disk after artifacts; reserves satisfied. No local/home heavy jobs.

## Solver extension suggestions

Implemented as machine-readable `machine_readable_solver_extension_model` in the JSON:

1. replace uniform scan/rate + fixed `other` with per-op affine coefficients and explicit launch/intercept terms;
2. carry measured effective decimal GB/s per operator/layout and hardware label;
3. model attention/indexer/getrows as padded-shape/piecewise context functions;
4. make overlap credit explicit, default zero, and only use end-to-end measured overlap;
5. use aligned physical SSD read/write union per verification pass and derive accepted yield;
6. include PCIe/upload and cache synchronous coefficients for any nonresident expert path;
7. propagate uncertainty ranges instead of single PASS/FAIL.

## Limitations

- No RX570/Windows measurement; all performance evidence is cloud T4/Linux or arithmetic.
- Context measurements use streamed experts and only final 3 decode forwards; linear fits have visible noise and are descriptive.
- Solver witness requires shared KV + raw ring and radically reduced core/bank representation; both are quality/runtime blocked. Resident-bank student remains nonintegrable after Devin2 FAIL unless a future quality PASS appears.
- Validated fusion patches are non-default diagnostics only. They are real exact bitwise candidates on T4 diagnostic runs, but too small to close the `~6ms` nonmatmul gap.
- Direct-I/O probe measures syscall/service latency on virtualized cloud storage, not physical NAND latency or write amplification.

## Exact commands

```bash
python3 /home/ubuntu/repos/qwen4-boom/runtime/boom_final/tools/build_joint_constraint_calibration.py
g++ -O2 -o /tmp/direct_io_latency_probe \
  /home/ubuntu/repos/qwen4-boom/results/boom_final/joint_constraint_calibration/direct_io_latency_probe.cpp
/tmp/direct_io_latency_probe \
  /home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf \
  /tmp/unused.json /tmp/qwen4boom_dio_write_test.bin \
  > /home/ubuntu/repos/qwen4-boom/results/boom_final/joint_constraint_calibration/direct_io_latency_probe.json
python3 /tmp/run_ctx_measure.py 32768 2800 ctx32k
python3 /tmp/parse_ctx_perf.py /tmp/ctxmeasure/ctx32k/run.err
```

## Verdict

**FAIL/NO-GO for current witness as a credible strict-gate route.** The witness equations are arithmetically exact, but their `2ms other` and uniform bandwidth assumptions are not calibrated. Even before context scaling and before RX570 penalties, replacing `other` by measured T4 production nonmatmul makes both witness scenarios exceed 10ms by ~49–59%, and validated exact fusions reduce only a small fraction of that excess. Preserve fallback; do not integrate witness/fusion defaults as speed proof.
