# DECISION: denseC-splithead joint vs production fallback, cache3072 nospec critical path

Статус: **BASELINE-MISMATCHED / NON-OWNER-CONTROL**. Этот результат valid only as denseC-vs-`release-20261212-a` finalcandidate, **not** denseC-vs-immutable-owner-fallback. Owner fallback corrected by coordinator is `boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf` sha256 `1eeb047f7adc29e99b0aa609996904bfe68800c837455e2fa9290c3f5c6e60e1`; corrected measurement is reported separately. Ниже сохранён diagnostic-only результат denseC-vs-finalcandidate, не RX570 proof и не quality proof.

## Гипотеза и вопрос

Проверялась узкая гипотеза coordinator: actual candidate `denseC-splithead-integrated-mtp-q2nextn` мог уже убрать часть measured output-head/HC/kernel time относительно production q3d6 fallback и снизить kernel floor. Сравнение только resource/latency. Exactness/content equivalence между разными весами не ожидалась и не утверждается.

Формула сравнения: для matched owner-like streaming controls считались accepted-output-only `predicted_per_second`, process `read_bytes/output`, VmHWM, sampler process VRAM, direct-I/O decomposition; отдельно `GGML_VK_PERF_LOGGER` decode-like ms/output по grouped Vulkan graph stages. Speculation отключена (`--baseline-only`, nospec).

## Inputs и exact hashes

- Fallback model: `/home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf`, `18,795,708,096 B`, sha256 `803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2`.
- denseC joint model: `/home/ubuntu/models/Qwen4-Boom-denseC-splithead-integrated-mtp-q2nextn.gguf`, `19,200,874,912 B`, sha256 `57d6e31878e4fc82cc179612a75256804d0cf6eb5021e442dcfdb66458a23471`.
- denseC artifact был reconstructed из 13 public release parts `boom-densec-joint-20261213`; concatenation exact sha256 совпал, partial reconstruction не использовался.
- Runtime binaries:
  - `llama-server` sha256 `16560d3c6c9376e211161a6fe004c90248840ac1d1307bd5039b0d5d561e2445`
  - `libllama.so.1.1.0` sha256 `a28d6ba035728b7f97cc17c259f27aeb4a9a0776be0a150f453014a9838c6be8`
  - `libggml-vulkan.so.1.1.1` sha256 `ee546a4a65a6d76cd6d700477dd2f9de969abbeecc7bdc05f22e2a438163e2b5`
- Runtime был минимально patched для `output_hi/output_lo`; fallback regression control после patch exact: math/code token hashes и per-case process read bytes совпали с prior critical-path matrix (`1a0744fd...`, `b034e2ef...`).

## Exact execution controls

Harness: `results/boom_final/mtp_reconstruction_accepted_token_lane/run_streaming_external_mtp_probe.py --baseline-only`, production streaming mode:

```text
LLAMA_BOOM_STREAM_EXPERTS=1
LLAMA_BOOM_IO_FAIL_CLOSED=1
LLAMA_BOOM_EXPERT_STREAM_PIPELINE=1
LLAMA_SERVER_SPEC_ADAPTIVE=0
LLAMA_BOOM_SPEC_DIAG=1
LLAMA_BOOM_SPEC_DISABLE_DRAFT_EXPERT_STREAM=1
GGML_VK_BATCH_INVARIANT_MM=1
GGML_VK_FORCE_MUL_MAT_VEC_ID=1
GGML_VK_FA_FIXED_SPLIT_K=4
GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1
GGML_VK_DISABLE_COOPMAT=1
GGML_VK_DISABLE_COOPMAT2=1
GGML_VK_DISABLE_BFLOAT16=1
GGML_VK_DISABLE_F16=1
```

Main matched run: `LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1 LLAMA_BOOM_EXPERT_STREAM_STATS_NO_HASH=1 taskset -c 0,1`, cache3072, `-c 1024 -b 2 -ub 2 -ngl all -t 2 --load-mode dio -cmoe --moe-cache-mib 3072 --moe-cache-cpu-share 0.0 --parallel 1 --no-warmup`, prompts math+code, 48 accepted outputs per case. Profile runs: math only, 32 outputs, `GGML_VK_PERF_LOGGER=1`, parallel-read and separate no-parallel default controls.

## Main resource/latency result, cache3072 parallel-read

| metric | fallback | denseC joint | denseC/fallback |
|---|---:|---:|---:|
| accepted decode tok/s, server-weighted | 6.850956 | 6.598361 | 0.963130x |
| accepted end-to-end tok/s | 4.893769 | 4.749334 | 0.970486x |
| process read MiB/output | 111.090549 | 115.247280 | 1.037418x |
| direct-I/O read wait ms/output | 121.076866 | 119.470646 | 0.986734x |
| process CPU ms/output | 69.895833 | 74.895833 | 1.071535x |
| max process VRAM, MiB | 4862 | 4621 | -241 MiB |
| final VmHWM | 900,194,304 B | 1,055,924,224 B | +155,729,920 B |

Fallback case decode tok/s: math `6.600185`, code `6.819867` by row timing fields; denseC: math `6.297011`, code `6.633538`. Aggregate harness-weighted values are those in the table. Content/token hashes are not equal in math; code hashes coincidentally matched, but this is not quality/equality evidence.

The byte and latency differences are not a controlled same-expert-workload comparison because denseC produces different activations/outputs. The latency delta is within the previously observed cache3072 repeat variance, while the byte delta is exact for these runs but not causal proof of architecture-level traffic.

## Vulkan decode-like kernel/stage result

Important correction: the earlier `62.382 ms/output` figure was cache1024, not cache3072. In this matched cache3072 parallel-read control, fallback decode-like floor is already `43.881 ms/output` under the same perturbed profiler. denseC does **not** lower it.

Parallel-read profile, math n32:

| grouped stage | fallback ms/output | denseC ms/output | denseC/fallback |
|---|---:|---:|---:|
| decode-like total | 43.881480 | 51.422948 | 1.171860x |
| output head incl split concat | 2.568544 | 3.062183 | 1.192186x |
| HC path | 5.183622 | 5.458588 | 1.053045x |
| routed expert matmul | 9.264625 | 11.881594 | 1.282469x |
| attention/QKV/flash | 5.693560 | 6.950809 | 1.220820x |
| elementwise/copy/runtime | 11.393553 | 12.749258 | 1.118989x |

No-parallel default profile control, math n32, reversed execution order:

| grouped stage | fallback ms/output | denseC ms/output | denseC/fallback |
|---|---:|---:|---:|
| decode-like total | 52.174420 | 57.001134 | 1.092511x |
| output head incl split concat | 3.297750 | 3.460601 | 1.049382x |
| HC path | 6.311646 | 6.042622 | 0.957377x |
| routed expert matmul | 11.532563 | 13.410594 | 1.162846x |
| attention/QKV/flash | 7.009398 | 7.829814 | 1.117045x |
| elementwise/copy/runtime | 12.640653 | 13.712194 | 1.084769x |

Selected exact mechanism rows:

- Output weight bytes really shrink: fallback `output.weight` Q5_K `349,634,560 B`; denseC `output_hi` Q5_K `92,274,688 B` + `output_lo` Q4_K `210,567,168 B`, tensor-data reduction `46,792,704 B`.
- Despite that byte reduction, measured output-head time does not shrink: parallel `+0.493639 ms/output` (`1.192186x`), default `+0.162851 ms/output` (`1.049382x`). The q4_K suffix plus `CONCAT` overhead cancels the resident-byte advantage on this diagnostic path.
- HC down inject really changes Q8_0 `2,263,040 B` per layer0 tensor to Q4_K `1,198,080 B` and is faster in both profiles: parallel `2.576975 -> 2.216925 ms/output` (`-0.360050`), default `3.157219 -> 2.432378 ms/output` (`-0.724841`).
- Net HC path is not a robust win because unchanged-shape/type HC up is slower in these profiles: parallel HC path `+0.274967 ms/output`, default `-0.269024 ms/output`.
- Routed expert matmul is q3_K in both artifacts but measured slower for denseC (`+1.878` to `+2.617 ms/output`). Because trajectories/cache-miss locality differ and profiler timing is streaming-interference-sensitive, this is not proof of an intrinsic q3 kernel regression; it is proof that the actual candidate run does not exhibit the hoped-for total kernel-floor reduction.

## Interpretation

1. denseC joint is a real package/VRAM reduction lever in this diagnostic: max process VRAM fell by `241 MiB`.
2. It is **not** a demonstrated nospec critical-path speed lever: matched accepted decode was `0.963x`, process bytes/output were `1.037x`, CPU/output `1.072x`, and perturbed Vulkan decode-like floor was worse in both parallel (`1.172x`) and default (`1.093x`) controls.
3. Split-head output byte reduction is real, but measured output-head kernel time is not reduced on this T4/Vulkan path. Therefore the output-head part of the previous kernel-floor hypothesis is **FAIL closed** for this runtime/candidate combination.
4. HC down q4 is a genuine localized kernel-time reduction, but net HC impact is mixed/inconclusive because other same-shape dense ops and system interference dominate.
5. The `62.4 ms/output` number should not be quoted as the cache3072 floor. The matched cache3072 fallback measurement here is `43.881 ms/output` parallel and `52.174 ms/output` default under profiler perturbation; both are diagnostic, not pure unperturbed kernel time.

## Limitations

- Tesla T4/Linux/Vulkan diagnostic only; no RX570 inference.
- denseC and fallback weights differ, so quality/exactness equivalence is impossible to infer here. Math output hashes differ; code hashes coincidentally match.
- Integrated `blk.40` MTP tensors are unused in nospec runtime and appear as unused-tensor warnings. This measurement is not a stripped-noNextn artifact measurement.
- Vulkan perf logger is perturbed and serializing; parallel I/O, cold-start, cache locality, and different expert trajectories can inflate stage timings. Parallel/default disagreement is itself evidence that these are not pure isolated shader costs.
- Profile n32 has significant cold-start expert traffic; main n48x2 is the better resource/latency control.
- `max process VRAM` is sampler process attribution, not full device/driver attribution. VmHWM is not strict inclusive mmap/cache RAM accounting.

## Decision

**FAIL as a nospec critical-path speed optimization**: denseC-splithead joint reduces process VRAM but does not reduce measured accepted-output latency or kernel floor and slightly increases process read bytes/output in this matched diagnostic. **INCONCLUSIVE** for stripped-noNextn or future kernel variants; this artifact does not evaluate them. **PASS only for the narrow resource fact** that process VRAM is lower by `241 MiB` under cache3072 diagnostic controls.
