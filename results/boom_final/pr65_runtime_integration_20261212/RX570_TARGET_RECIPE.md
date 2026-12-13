# RX570/Windows target benchmark recipe для coordinator

## Обязательные условия

Запускать только под exclusive coordinator lease. До старта и во время прогона:

- свободная системная RAM >= 4 GiB; собственные experiment jobs остановить при <= 5 GiB available;
- свободно на `E:` >= 40 GiB; новые project data только на `E:`, не на `C:`/`D:`;
- GPU headroom >= 512 MiB;
- не более 2 physical CPU cores. Пример `--affinity 0,1,2,3 --threads 4` предполагает SMT-pairs `(0,1)` и `(2,3)`; если topology другая, скорректировать logical IDs;
- никаких параллельных inference/browser-heavy/coordinator jobs;
- `LLAMA_BOOM_IO_TEST_FAIL_AFTER_READS` и `LLAMA_BOOM_PLE_TEST_FAIL_AFTER_ROWS` не должны быть установлены; `LLAMA_BOOM_PLE_DIRECT_ROWS` не должен быть переопределён в `0` в acceptance/fail-closed configuration;
- packed QSA в текущем PR65 изначально default ON, но всё ещё НЕ является acceptance path. Pre-fix CPU packed-vs-dense full logits семантически расходились (`current_pr65_qsa/qsa_packed_validation.json`); последующий `llama-qsa-packed-attention-flash-order.patch` доказал CPU exactness только для bounded one-chunk/ubatch<=8 path (`current_pr65_qsa/qsa_flashorder_validation.json`), но target-backend/Vulkan exactness и performance не доказаны. Перед target build обязательно применить canonical PR67 full patch (`llama_cpp_full_local_diff_59b7165.patch`, sha256 `783f5c1c6b755c6f8a3ccdfeb07497c02d198091ee2f260934b8173b9f851e71`) поверх pristine llama.cpp `59b716523f1ba73be12a9f0f51eb4c072b7fa523`, затем worker patch v6 (`llama-pr67-worker-runtime-deltas-v6.patch`, sha256 `b6a3b01d056760fdc00e5adc6e81021ca414548ec03f062ff947255c2f1aac04`; включает v5 CPU_REPACK/fail-closed/QSA fixes/default-off/test harness fixes и добавляет bounded direct-I/O packed-PLE row reads plus process-exit I/O accounting emitted directly to stderr) и worker patch v8 (`llama-pr67-worker-llamafile-disable-v8.patch`, sha256 `520c47962be3039a9beb4e6479e5cd844fa8729d34ed77b66d387b0be60e6dd1`; добавляет только default-off diagnostic control `GGML_CPU_DISABLE_LLAMAFILE`) и worker patch v9 (`llama-pr67-worker-disable-repack-v9.patch`, sha256 `fde75502e7066f391840ad9d95376eefa444100376cc6eb453efc049a0ff1334`; добавляет только default-off diagnostic control `GGML_CPU_DISABLE_REPACK`). Проверенная worker compatibility: v6 apply/reverse PASS on canonical tree; v8/v9 apply/reverse PASS on isolated reconstruction. v7 force-MMID diagnostic не использовать для acceptance/performance. В fail-closed mode packed PLE rows автоматически читаются через bounded unbuffered I/O вместо mmap dereference; explicit opt-out `LLAMA_BOOM_PLE_DIRECT_ROWS=0` не является acceptance configuration. Если patch ещё не интегрирован, явно установить `LLAMA_QSA_PACKED_DISABLE=1` и записать это как temporary guard. Не устанавливать `LLAMA_QSA_PACKED_ENABLE`; experimental packed mode допустим только после отдельного target-backend exactness PASS;
- не копировать T4-only polarislike env (`GGML_VK_DISABLE_*`) в native RX570 run без необходимости: настоящий RX570 сам определяет available Vulkan features; все feature bits должны быть записаны из `vulkaninfo`/server log.

Canonical production fallback:

- model: `Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf`
- model bytes: `19147716088`
- model sha256: `1eeb047f7adc29e99b0aa609996904bfe68800c837455e2fa9290c3f5c6e60e1`

## Windows build/runtime artifact layout

Собрать отдельный Windows Vulkan build из того же source state: pristine llama.cpp `59b716523f1ba73be12a9f0f51eb4c072b7fa523` + canonical PR67 full patch sha256 `783f5c1c6b755c6f8a3ccdfeb07497c02d198091ee2f260934b8173b9f851e71` + worker runtime deltas v6 sha256 `b6a3b01d056760fdc00e5adc6e81021ca414548ec03f062ff947255c2f1aac04` + worker llamafile-disable v8 sha256 `520c47962be3039a9beb4e6479e5cd844fa8729d34ed77b66d387b0be60e6dd1` + worker disable-repack v9 sha256 `fde75502e7066f391840ad9d95376eefa444100376cc6eb453efc049a0ff1334`. Не смешивать DLL от старых builds; после rollback/interface ABI changes обязателен полный rebuild всех executables/tests. Рекомендуемая компоновка каталога `E:\boom-runtime\`:

- executables: `llama-server.exe`, `llama-completion.exe`;
- project shared libraries по фактической Windows dependency closure: ожидаемые аналоги Linux artifacts — `llama.dll`, `llama-common.dll`, `llama-server-impl.dll`, `llama-completion-impl.dll`, `mtmd.dll`, `ggml.dll`, `ggml-base.dll`, `ggml-cpu.dll`, `ggml-vulkan.dll`;
- Vulkan loader/runtime (`vulkan-1.dll` или vendor-installed loader) должен приходить из установленного driver/Vulkan runtime, не из несогласованной копии старого build;
- если server build требует дополнительные third-party DLL (например TLS/OpenSSL), их наличие и hashes должны быть записаны из фактической dependency closure, а не предполагаться по Linux build.

Перед benchmark обязательно записать:

```powershell
Get-FileHash E:\boom-runtime\*.exe -Algorithm SHA256
Get-FileHash E:\boom-runtime\*.dll -Algorithm SHA256
vulkaninfo --summary | Out-File E:\boom-bench\logs\vulkaninfo-summary.txt
```

Если доступен MSVC toolchain, проверить closure через `dumpbin /DEPENDENTS` для каждого exe/DLL; иначе использовать эквивалентный dependency walker. PASS interface требует: все project DLL из одного build, Vulkan device является RX570/gfx803, driver version записан, нет случайного подхвата DLL из `PATH` вне `E:\boom-runtime`.

Linux reference build использовал `-DGGML_VULKAN=ON` и `GGML_NATIVE=ON`; в CMake cache `GGML_AVX2` остаётся `OFF`, потому что native path сам подбирает ISA flags. Для Windows допустимы два воспроизводимых варианта: native build непосредственно на target machine (`GGML_NATIVE=ON`) или portable AVX2 build (`GGML_NATIVE=OFF`, `GGML_AVX2=ON`); нельзя смешивать artifacts этих вариантов. Coordinator должен записать точный compiler, CMake configure line, Vulkan SDK/version и все feature defines. Не включать test-only `LLAMA_BOOM_IO_TEST_FAIL_AFTER_READS` в normal benchmark environment.

## Guarded smoke

```powershell
$env:LLAMA_BOOM_STREAM_EXPERTS="1"
$env:LLAMA_BOOM_IO_FAIL_CLOSED="1"
$env:LLAMA_QSA_PACKED_DISABLE="1"  # temporary guard if default-off patch is not integrated
$env:LLAMA_BOOM_IO_LEDGER="E:\boom-bench\logs\smoke-io-ledger.json"
E:\boom-runtime\llama-completion.exe `
  -m E:\boom-models\Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf `
  -c 512 -b 8 -ub 8 -ngl all --fit off `
  --load-mode dio --lazy-mode on -cmoe --moe-cache-mib 1024 --moe-cache-cpu-share 0.0 `
  -t 4 --reasoning off -st --temp 0 --top-k 1 `
  -p "2+2=" -n 8
```

PASS smoke только если completion реально заканчивается без exception/assert; записать binary hashes, server/client output IDs, RSS/private bytes, GPU dedicated bytes и ledger. Это correctness smoke, не speed acceptance.

Fault-control harnesses должны быть собраны из `runtime/boom_final/tools/forced_logits.cpp` и `runtime/boom_final/tools/test_decode_failclosed.cpp` в том же build. Два отдельных negative control/probe запуска:

```powershell
# streamed-expert direct-I/O logical read fault после initial model reads; ожидание: first_decode_rc=-4, second_decode_rc=-4
$env:LLAMA_BOOM_IO_TEST_FAIL_AFTER_READS="770"

# packed-PLE logical row-read fault; ожидание: first_decode_rc=-4, second_decode_rc=-4
# только для изолированного fault test, никогда не для acceptance runs
$env:LLAMA_BOOM_PLE_TEST_FAIL_AFTER_ROWS="1"
```

В v6 `LLAMA_BOOM_IO_FAIL_CLOSED=1` автоматически включает bounded direct-I/O reads для packed PLE header/q2 ids/rows; production acceptance path не dereference packed-PLE mmap payload. Logical row hook остаётся test-only fault-injection control, а реальные direct-I/O errors проходят через тот же exception/fail-closed path. Это не доказывает отсутствие mmap faults в других lazy tensors и не заменяет target Windows validation.

## CPU batch-invariant reference-compatible diagnostic mode

Для CPU-only numerical diagnostics (не acceptance speed mode) использовать default-off controls только когда нужен cross-batch bitwise/reference control:

```powershell
$env:GGML_CPU_DISABLE_REPACK="1"
$env:GGML_CPU_DISABLE_TILED_MMID="1"
$env:GGML_CPU_DISABLE_TILED_MM="1"
$env:GGML_CPU_DISABLE_LLAMAFILE="1"
# additionally for ub64/rows64+ control:
$env:GGML_CPU_DISABLE_TILED_FA="1"
```

Required additional patch after v8: worker disable-repack v9 sha256 `fde75502e7066f391840ad9d95376eefa444100376cc6eb453efc049a0ff1334`. Source state therefore needs canonical PR67 full patch + worker v6 + v8 + v9 (или интегрированный эквивалент). Не использовать `GGML_CPU_USE_REF=1` alone как universal reference на CPU_REPACK build: он не достаёт до extra-buffer CPU_REPACK kernels. `GGML_CPU_REPACK_BATCH_INVARIANT` не нужен, когда repack полностью diagnostic-disabled.

Cloud/Xeon bounded evidence: reference-compatible mode bitwise equal to `USE_REF+DISABLE_REPACK` control on fixed len40 EN/code; full-vocabulary forced logits bitwise equal across physical ubatch 1/2/4/8/16/32; EN/code+RU+math ub1/ub32 bitwise PASS; long136 ub32/ub64 bitwise PASS with tiled FA disabled. AVX2-only portable build internally bitwise batch-invariant across the same ubatch set, но не bitwise equal AVX512. Это не RX570 evidence и не Vulkan evidence. Не включать эти flags в normal acceptance benchmark без отдельного решения, потому что performance/memory target не доказан; записывать их явно в run metadata.

## Vulkan batch-invariance diagnostic controls

Worker patch v11 (`llama-pr67-worker-vulkan-batchinvariance-v11.patch`; supersedes/replaces v10, do not apply both, sha256 `91feebb572011cc6624db1d2b00fd443facabcce473f4174e4ec75991a88ac36`) добавляет default-off diagnostics `GGML_VK_BATCH_INVARIANT_MM`, `GGML_VK_FORCE_MUL_MAT_VEC_ID`, `GGML_VK_DISABLE_FA_SPLIT_K`, `GGML_VK_FA_FIXED_SPLIT_K` и operator-disable controls. На T4 polarislike fixed generalized MM + `GGML_VK_FA_FIXED_SPLIT_K=4` даёт bitwise PASS полностью на GPU backend для long136 ubatch 8/16/32 и tiny ubatch 1/2/4/8/16/32; v10 пропускал dense matmul shapes с simultaneous multi-column/batched dimensions, поэтому tiny ub1-vs-ub4 оставался FAIL. Bounded multi-domain EN/code+RU+math v11 controls также bitwise PASS на T4 polarislike, но это не RX570 proof. В bounded Linux/T4 probe v11 fixed split4 дал mean TTFT/prefill 23.226s против 31.595s control (1.360x) при identical output hashes, но decode не улучшился reliable и storage-attributed decode bytes выросли на 0.437% (после trace localization это consistent with changed expert routing/cache misses, не direct per-read amplification); native RX570 performance не доказан. Поэтому v11 НЕ входит в required acceptance build и не включать в normal benchmark; использовать только для coordinator-controlled numerical diagnostics с явной записью env/patch hash. Native RX570 validation обязательна отдельно под lease.

## Single-request server benchmark

`runtime/boom_final/tools/windows_server_benchmark.py` уже считает accepted output tokens, TTFT, server timings, process RSS/private/GPU telemetry и physical-disk counters. Пример:

```powershell
$env:LLAMA_BOOM_STREAM_EXPERTS="1"
$env:LLAMA_BOOM_IO_FAIL_CLOSED="1"
$env:LLAMA_QSA_PACKED_DISABLE="1"  # temporary guard if default-off patch is not integrated
$env:LLAMA_BOOM_IO_LEDGER="E:\boom-bench\logs\server-io-ledger.json"
python runtime\boom_final\tools\windows_server_benchmark.py `
  --server-exe E:\boom-runtime\llama-server.exe `
  --model E:\boom-models\Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf `
  --output E:\boom-bench\rx570-c2048-p1-r3.json `
  --threads 4 --affinity 0,1,2,3 `
  --context 2048 --parallel 1 --max-tokens 256 --repeats 3 `
  --gpu-layers all --load-mode dio `
  --moe-cache-mib 1024 --moe-cache-cpu-share 0.0 `
  --extra-server-arg=-b --extra-server-arg=8 --extra-server-arg=-ub --extra-server-arg=8 `
  --extra-server-arg=--fit --extra-server-arg=off `
  --startup-timeout 900 --request-timeout 1800
```

Минимально требуемые derived metrics:

- `accepted_output_tokens_per_second` / `_after_ttft`, mean и min;
- physical read bytes/request и derived generated-token traffic: `physical_disk_read_bytes_delta / completion_tokens`;
- sustained physical B/s за measured decode window, отдельно от startup/prefill;
- peak RSS/private commit/GPU dedicated. RSS не считать complete attributable RAM без page-file/file-backed attribution;
- exact output text/IDs для smoke или frozen prompts; benchmark не должен считать rejected draft tokens.

## 128K memory gate

Отдельный bounded run, не смешивать с speed:

```powershell
python runtime\boom_final\tools\windows_server_benchmark.py `
  --server-exe E:\boom-runtime\llama-server.exe `
  --model E:\boom-models\Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf `
  --output E:\boom-bench\rx570-c131072-memory.json `
  --threads 4 --affinity 0,1,2,3 `
  --context 131072 --parallel 1 --max-tokens 16 --repeats 1 `
  --gpu-layers all --load-mode dio `
  --moe-cache-mib 1024 --moe-cache-cpu-share 0.0 `
  --extra-server-arg=-b --extra-server-arg=8 --extra-server-arg=-ub --extra-server-arg=8 `
  --extra-server-arg=--fit --extra-server-arg=off `
  --startup-timeout 1800 --request-timeout 1800
```

PASS memory gate требует complete attributable host RAM <= 2 GiB incl mmap/file-backed/cache и VRAM <= 3 GiB, не только RSS ниже 2 GiB.

## Ten concurrent active requests

`windows_server_benchmark.py` принимает `--parallel`, но отправляет requests последовательно; для concurrency gate использовать новый wave harness `runtime/boom_final/tools/windows_server_concurrent_benchmark.py`. Он одновременно submit 10 independent requests, измеряет overlap, wave wall, per-request accepted tokens и wave-level process/physical-disk counters; per-request I/O в overlapping window нельзя считать independent exact attribution.

```powershell
$env:LLAMA_BOOM_STREAM_EXPERTS="1"
$env:LLAMA_BOOM_IO_FAIL_CLOSED="1"
$env:LLAMA_QSA_PACKED_DISABLE="1"  # temporary guard if default-off patch is not integrated
python runtime\boom_final\tools\windows_server_concurrent_benchmark.py `
  --server-exe E:\boom-runtime\llama-server.exe `
  --model E:\boom-models\Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf `
  --output E:\boom-bench\rx570-c4096-p10-wave.json `
  --threads 4 --affinity 0,1,2,3 `
  --context 4096 --parallel 10 --max-tokens 64 --repeats 1 `
  --gpu-layers all --load-mode dio `
  --moe-cache-mib 1024 --moe-cache-cpu-share 0.0 `
  --extra-server-arg=-b --extra-server-arg=16 --extra-server-arg=-ub --extra-server-arg=8 `
  --extra-server-arg=--fit --extra-server-arg=off `
  --startup-timeout 900 --request-timeout 1800
```

Canonical PR67+v5 constraint: при `--parallel 10` нельзя использовать logical `-b 8`; small-batch probe воспроизводимо aborts в `output_reserve` (`n_outputs_max <= cparams.n_outputs_max`) при `n_batch=8,n_seq=10`, а `n_batch=16,n_ubatch=8` проходит. Поэтому concurrency recipe использует logical batch 16, но physical microbatch остаётся `-ub 8` для streamed-expert/QSA path. Single-request recipe с одним slot может оставаться `-b 8`.

Minimum concurrency evidence: `overlap.max_observed_overlap == 10`, nonzero `full_parallel_overlap_seconds`, all 10 completions valid, plus aggregate and per-request accepted output tok/s. Это не заменяет stricter quality/latency criteria.

Cloud/Linux/T4 canonical smoke уже выполнен только как non-target control: tiny `-c2048`, 8 completion tokens/request, все 10 завершились, но aggregate был `0.247 accepted tok/s`, peak RSS `2,911,174,656 B`, process reads `98,003,371,520 B`, sampled process VRAM `3474 MiB`. Поэтому даже successful completion на RX570 не будет acceptance PASS без одновременного прохождения resource/speed gates.


## Experimental resident-bank q4.5 microkernel validation (не acceptance)

Этот блок только для coordinator-controlled feasibility validation после Devin2 quality PASS или как отдельный hardware probe. Он не является model runtime acceptance и не доказывает trained-student quality. Не запускать на owner PC без exclusive lease и тех же RAM/GPU/disk guards.

Artifacts в worker branch:

- `results/boom_final/gpu_resident_bank_q45/bench_q45_gemv_vulkan.cpp` sha256 `3f147e038165e0a50364aef387dbb7bc01988976a20e81f6575bd581c8a76c42`
- `q45_gemv.comp` sha256 `701ba7e5ad9d27082bb2f4757b6bcd9e851716ca83a77858f8a2fb3c422887c6`
- `q45_gemv_h2.comp` sha256 `802d990c698a8f601092e495c67b24a78efa00290d3284e96c342c29acc86847`
- `q45_gemv_rowfast.comp` sha256 `6a20ec2cc570c70d2bfcb61cf0ac70bd4b8a31aed067b463746acb854be7d605`
- reference SPIR-V binaries также сохранены, но для native validation лучше пересобрать shader локально через `glslc` и записать exact tool/driver hashes.

Interface requirements:

1. Собрать single self-contained benchmark executable из `bench_q45_gemv_vulkan.cpp` с system Vulkan loader/SDK на Windows или Linux target. Не использовать DLL/artifacts cloud T4 build.
2. Записать `vulkaninfo --summary`, exact GPU name (`RX570/gfx803`), `shaderFloat16` support, driver version, executable/shader hashes.
3. fp32 correctness control обязателен до timing interpretation:

```powershell
bench_q45_vulkan.exe 2048 512 1 128 30 q45_gemv_fp32.spv
bench_q45_vulkan.exe 512 2048 1 128 30 q45_gemv_fp32.spv
```

PASS bounded correctness требует `spot_max_abs_err` порядка `<=2e-7` на synthetic row-major control и nonzero effective bandwidth. Затем обязательный row-fast fp32 layout probe (preferred current candidate):

```powershell
glslc -O -DLOCAL_SIZE=256 -DMAX_XS=2048 q45_gemv_rowfast.comp -o q45_gemv_rowfast256_b1.spv
bench_q45_vulkan.exe 2048 512 1 128 30 q45_gemv_rowfast256_b1.spv f32 256 rowfast
bench_q45_vulkan.exe 512 2048 1 128 30 q45_gemv_rowfast256_b1.spv f32 256 rowfast
```

Bounded row-fast correctness на T4 была `spot_max_abs_err <=1.39e-6` и `spot_max_rel_err <=7.69e-7`; использовать эти пороги как initial diagnostic, не как production tolerance. fp16xfp16 probe только если `shaderFloat16` поддерживается:

```powershell
bench_q45_vulkan.exe 2048 512 1 128 30 q45_gemv_h2.spv h2
bench_q45_vulkan.exe 512 2048 1 128 30 q45_gemv_h2.spv h2
```

Derived expert-only upper bound formula: `1e6 / (40*4*(2*up_us + down_us))`. Это только routed-expert slot GEMV scan (`283,115,520 B/token` for bank16 q4.5), без dense backbone/output head/state/router/sampling и без acceptance. Не считать batch>1 accepted tokens; batch rows означают shared verification scan cost only.

Cloud/T4 reference non-target values для сравнения: row-major fp32 up/down `39.58/22.48 us` -> `61.49 tok/s` expert-only; row-fast fp32 `5.433/3.631 us` -> `431.12 tok/s` expert-only in 128-matrix control and `5.392/4.848 us` -> `399.82 tok/s` in sustained 1024-matrix x1000 control; fp16xfp16 row-major `12.39/8.02 us` -> `190.57 tok/s` expert-only. RX570 может отличаться по shaderFloat16 support, memory bandwidth, workgroup/shared-memory limits, subgroup behavior и driver scheduling; не экстраполировать без native run.


## Production streaming/hostcache bottleneck validation (diagnostic, не acceptance)

Цель: отделить expert-miss source cost от GPU kernel cost на native RX570 и проверить, воспроизводится ли cloud/T4 decomposition. Эти запуски не являются acceptance и не изменяют canonical defaults.

1. Bounded streaming acceptance-like diagnostic:

```powershell
$env:LLAMA_BOOM_STREAM_EXPERTS="1"
$env:LLAMA_BOOM_IO_FAIL_CLOSED="1"
$env:LLAMA_MOE_CACHE_STATS_JSON="E:\boom-bench\logs\moe-stream-stats.json"
# запустить тот же llama-completion/server command, что в single-request benchmark, с fixed prompt и -n 32
```

Обязательно записать stdout/stderr, wall-clock `eval time`, RSS breakdown (anon vs file-backed), GPU dedicated memory, physical disk read/write delta и parseable `LLAMA_MOE_CACHE_STATS_JSON`. В cloud/T4 reference non-target run streaming дал `read_requests=8559`, `logical_read_bytes=5,836,554,240`, hits/misses `6495/4318`, decode `~2.2-2.5 tok/s`; direct expert read time был `10.439s` внутри cache lookup callbacks за 35-token run. Это reference decomposition only, не RX570 expectation.

2. Hostcache lower-interference control только как diagnostic, даже если он нарушает memory gate:

```powershell
# без LLAMA_BOOM_STREAM_EXPERTS; остальные model/cache flags те же
$env:LLAMA_MOE_CACHE_STATS_JSON="E:\boom-bench\logs\moe-hostcache-stats.json"
```

Hostcache controllably попадает в file-backed expert RSS порядка полного expert tensor size (~14 GiB на cloud control), поэтому обязательно измерять file-backed/mapped attribution, не только private RSS. Если хост не удовлетворяет memory guards, пропустить этот control и записать omission. В cloud/T4 reference hostcache дал `11.9-13.6 tok/s` при тех же hits/misses, то есть source cost miss объясняет большую часть streaming slowdown.

3. Vulkan per-op perf logger только для diagnostic build. На текущем research tree stock perf logger упирался в pre-graph context assert; worker использовал temporary diagnostic relaxation, не canonical patch. Поэтому native RX570 perf-logging run допустим только после coordinator approval, с exact source/executable hashes, `GGML_VK_PERF_LOGGER=1`, коротким `-n 32` prompt и сохранением stderr. Не использовать этот mode для acceptance throughput.

4. Не включать experimental `LLAMA_BOOM_STREAM_STAGE_RING`; cloud measurement negative (`2.00 tok/s` vs `2.21 tok/s` paired perf control) и fragment сохранён только как negative evidence.

5. PASS interpretation boundary: hostcache speed не является target PASS из-за RAM; streaming speed не является target PASS из-за disk critical path. Полезный RX570 result должен сравнить именно эти two failure modes и показать, меняет ли Polaris/Windows соотношение GPU kernel time, direct-read time и cache-management overhead.

## Интерпретация

- Любой результат на T4/cloud является только portability/correctness evidence, не RX570.
- `logical read bytes` не равны physical disk bytes; использовать physical-disk counters как whole-device upper-bound signal.
- Не делать release claim из отдельных smoke/parity/benchmark runs. Strict PASS требует все gates одновременно на одном target configuration.
