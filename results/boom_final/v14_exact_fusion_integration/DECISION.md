# DECISION: v14 exact HC/GDN fusion integration

Статус: **EXACT PASS / BUILD PASS / SPEED NOT PROVEN — EXPERIMENTAL ONLY, NOT A PRODUCTION SPEED LEVER**.

Linux/cloud T4 Vulkan diagnostic only; это не RX570 evidence и не owner-hardware proof. Замеры unpaced; owner bandwidth cap не применялся. Контекст короткий (`c1024`), math+code, `n_predict=48`, greedy `temp0/top_k1`, nospec, denseC/noNextn.

## Что сделано

1. Исходный v13 tree не изменялся. В отдельной копии `/home/ubuntu/llama-v14-fusion` применены два уже validated patch inputs:
   - `llama-vulkan-hc-scale-unary-fusion.patch` sha256 `8c7d2a650cd4d32b4829163e237f55d767161fb1536e0627009b7fd6a67059db`
   - `llama-vulkan-gdn-qk-scale-fusion.patch` sha256 `27c2f29477aa7108fcc56418664cc1c08b98afa8dfdf9de6628b6d819bb01b8a`
2. Combined rollup artifact `llama-v14-hc-gdn-fusion-rollup.patch` sha256 `79cefe90f9b02614d326122286e2b03f482cdeaccc20b790b6cc8f04228357e6`. `patch -p1 --dry-run` против immutable v13 tree проходит cleanly.
3. Vulkan build v14 завершился clean: `100% Built target llama-server`.
4. Локально отсутствовавший denseC/noNextn GGUF восстановлен существующим `strip_nextn_gguf.py`; результат точно совпал с coordinator artifact: bytes `18,895,140,416`, sha256 `2ca8a3056541c30efaf3bc8089b895c48b25a59f90cd842f761c71e8ce9d01ed`.
5. v14 smoke PASS: generation completed, no server error, `SCALE_SILU` fusion visible in Vulkan timings.

Binary hashes:

- v14 `llama-server` sha256 `68971b5ad444456dcb26d20d63705e96204da13c83b8623117d0a6f5249a041f`
- v13 `llama-server` sha256 `16560d3c6c9376e211161a6fe004c90248840ac1d1307bd5039b0d5d561e2445`
- v14 `libggml-vulkan.so.1.1.1` sha256 `146afef8e4d554282e7379492b1428e7583c4dc2ce2c09934f2175cfc604cac7`
- v13 `libggml-vulkan.so.1.1.1` sha256 `ee546a4a65a6d76cd6d700477dd2f9de969abbeecc7bdc05f22e2a438163e2b5`

## Exactness, bytes, memory

PASS in every paired row, including cache3072 ABAB controls:

- token hash equality: true for all paired math/code rows;
- content hash equality: true for all paired math/code rows;
- process-read bytes per accepted output: exactly unchanged row-by-row, ratio `1.0` in every comparison;
- process VRAM unchanged: cache3072 `4621MiB` both arms, cache4096 `5644MiB` both arms;
- RSS/VmHWM effectively unchanged: cache4096 v13 `1,173,377,024B` vs v14 `1,173,336,064B` (`-40,960B`); RssAnon/RssFile stay about `537MB/636MB`.

Scope caveat: this is greedy token/content equality for short math+code only, not bit-logit proof, sampling-distribution proof, long-context/multilingual/vision proof, or concurrency proof.

## Speed result: initial cache3072 win is an order/cache-warming artifact

Primary sequential order was v13 then v14. It produced an apparently large cache3072 win:

| comparison | decode result |
|---|---:|
| cache3072 initial v13 -> v14 | `6.162 -> 7.338 tok/s`, ratio `1.1908` |
| cache3072 paired row mean ratio | `1.1914`, all six rows `1.1715..1.2113` |
| cache3072 end-to-end ratio | `1.1721` |

That result is **not valid as a kernel-speed claim**. Added ABAB reverse controls show:

| control | decode ratio |
|---|---:|
| v13 reverse / v13 initial | `1.0474` |
| v14 reverse / v14 initial | `0.8717` |
| v14 initial / v13 reverse | `1.1369` |
| **v14 reverse / v13 reverse** | **`0.9910`** |

The adjacent reverse pair is neutral (`6.454` vs `6.396 tok/s`). Thus the first `+19%` cache3072 effect is dominated by arm order/cache warming/system state, not by the fusion patches. No strong cache3072 production win is claimed.

cache4096 was neutral even in primary order:

- decode `7.2865 -> 7.3369 tok/s`, ratio `1.0069`;
- paired row mean ratio `1.00666`, stdev `0.01419`;
- end-to-end ratio `1.00188`;
- CPU `70.104 -> 68.299 ms/output` in primary order, but the adjacent cache3072 reverse pair shows no CPU win (`72.569` vs `72.986 ms/output`).

## Profiler evidence

Fusion activation is real:

- v14 has `SCALE_SILU SCALE` fused operations; v13 has none.
- v14 has `HC_POST_GATE SCALE` operations; v13 has none in this denseC/noNextn shape.
- GDN q/k scale behavior is consistent with fusion: cache4096 `SCALE(128,16,1)` mean time falls `7.163us -> 1.086us` while `GATED_DELTA_NET` mean time rises `50.553us -> 55.930us`, indicating work moved into the scan kernel. Perf logger still logs node entries, so counts alone are not proof of execution.

Instance-count reduction is substantial but does not become reliable wall-clock gain:

| op family, cache4096 total entries | v13 | v14 |
|---|---:|---:|
| `SCALE` | 76,913 | 34,340 |
| `SIGMOID` | 63,384 | 37,277 |
| `SILU` | 27,058 | 10,261 |
| fused replacements `HC_POST_GATE_SCALE + SCALE_SILU` | 0 | 42,904 |

Vulkan total kernel time is not a reliable upside here:

- cache3072 initial v13 `56.234 ms/output` vs v14 `46.801 ms/output`, but this inherits the same order artifact;
- cache3072 reverse-adjacent v13 `53.848 ms/output` vs v14 `55.229 ms/output`;
- cache4096 v13 `48.661 ms/output` vs v14 `49.528 ms/output`.

Therefore profiler evidence proves mechanism activation, not production speedup.

## Decision

**Do not canonicalize v14 as a proven speed optimization.** The integration is compile-clean, exact within the bounded greedy controls, byte-neutral, memory-neutral, and mechanically real, but the controlled measurements do not demonstrate a production wall-clock or CPU upside beyond noise/order effects. Expected direct upside remains sub-ms/token and cannot justify risk as a canonical default speed lever.

Acceptable use: keep `llama-v14-hc-gdn-fusion-rollup.patch` as a separate experimental opt-in artifact. HC split requires `LLAMA_Q4EXP_SPLIT_HC_SCALE=1`; GDN fusion is default-on in the patch unless `LLAMA_VK_DISABLE_GDN_QK_SCALE_FUSION=1` is set. If canonical integration is ever considered, first use randomized/interleaved row-level controls or in-process fusion toggles, plus broader exactness validation.

## Reproduction

```bash
cd /home/ubuntu/repos/qwen4-boom
results/boom_final/v14_exact_fusion_integration/run_v14_fusion_ab.sh
python3 results/boom_final/v14_exact_fusion_integration/summarize_v14_fusion_ab.py
```

The primary script reproduces the initial cache3072/cache4096 arms. The two `cache3072_*_reverse` controls were run with the same probe shape after the primary matrix to test order confounding; their raw artifacts are included under `raw/`.

## Limitations

- Linux/cloud T4 Vulkan only; no RX570 or Windows claim.
- Unpaced diagnostic; owner bandwidth cap and owner SSD behavior not represented.
- Separate processes are vulnerable to cache/order/thermal state; ABAB controls bound but do not eliminate this.
- Short math+code greedy rows only; no sampling distribution, long context, multilingual, vision, or concurrency validation.
- Process read bytes are request-lifetime process counters, not physical-sector proof.
- No scheduling/speculation/MTP reopening and no matmul-scan implementation were performed.
