# Measured decision tree — Qwen4-Boom sprint, 2026-12-14

Status: working integration artifact, **not strict RELEASE_GO**. Cloud Linux/T4/Vulkan numbers are mechanism diagnostics only, never RX570/Windows evidence. Accepted output means final completion tokens only; rejected draft tokens never count.

## Hard constraints being optimized jointly

- complete text+vision package <= `20,000,000,000` bytes
- one independent request >= `100` accepted output tokens/s
- model VRAM <= `6 GiB`; attributable physical RAM <= `2 GiB`; 2 physical CPU cores
- physical SSD <= `14,000,000` bytes per accepted output token
- true 128K-1M context, 10 independent concurrent requests, BF16-like quality, offline

## Measured candidate tree

| candidate | complete/package economics | measured speed/traffic | quality | decision |
|---|---|---|---|---|
| immutable fallback q3d6-noNextn | model `19,147,716,088B`, sha256 `1eeb047f7adc29e99b0aa609996904bfe68800c837455e2fa9290c3f5c6e60e1` | owner-shape class remains streaming and single-digit tok/s | bounded practical usability equivalent to denseC | preserve immutable; not strict |
| denseC-splithead-noNextn nospec | model `18,895,140,416B` + q8 mmproj = `19,509,334,944B` complete | paced cache4096 mean `6.999458` accepted decode tok/s; `80.387MB` process-read/accepted output | best quality-validated practical diagnostic, but not BF16-noninferior | primary usable artifact if no REAP128 recovery |
| denseC + Sagittarius DFlash2 width4 | adds only `221,253,280B`; package still under cap | exact bounded controls; one T4 control `7.90` vs `6.73` tok/s (+17.4%) but traffic worsened about `90.8` -> `110.6MB`/output; RU neutral/negative | target quality unchanged by exact verification | optional domain-specific diagnostic, not universal default |
| TableFree unpruned | base `15,521,959,520B` plus mmproj | memory-pressure traffic about `2680MB`/accepted output in quality-lane control | PPL `2.5151`, close to fallback `2.5198` on screen | quality passes screen but traffic economics reject it for owner speed |
| TableFree-REAP66 prune-only | `5,737,056,448B`; smallest vision-capable package class | cold `4.151 tok/s` at `1.514MB`/accepted; warm `3.828 tok/s` at `0.0MB` in owner-shape memory-pressure control; resident T4 grouped nospec about `28 tok/s` | PPL `4.8213` vs target `2.5151`; generation degenerate | traffic breakthrough, quality rejection |
| REAP66 + fitted rank8 recovery adapter | adapter f16 `324,423,136B`, sha256 `c480323b11148e0b914becc320783c8eac28d347cff76d6fe633fea26cbcfed9` | no final speed integration because quality fails | best PPL `4.3646` at end-to-end scale `0.25`; generation still repetition-degenerate | negative but informative; not a candidate |
| REAP66 + official reduced-vocab MTP width2 | draft `510,283,552B`, sha256 `83845ca1760d14ee8e32fa7e12fabc40d99d6168b5281351c595b255382137d1` | resident grouped exact `8/8`; warm `37.70` vs `27.79` accepted tok/s (+35.7%), warm process reads `0`, VRAM `5509MiB`, VmHWM `1.864GB` | target still degenerate REAP66 | best measured single-stream speculative diagnostic; integration blocked only by target quality |
| REAP66 + Sagittarius DFlash2 width4 | draft `221,253,280B` | resident grouped exact `8/8`; warm `36.96` vs `28.54` (+29.5%), warm reads `0` | target still degenerate REAP66 | close second single-stream; fails true concurrency mechanistically |
| public CUDA/HIP host-RAM systems (NInfer/QEngine/PolyStrata/BasinKV/Betelgeuse claims) | often tens of GiB host RAM plus fast NVMe/PCIe; usually NVIDIA CUDA/HIP | public claims range roughly `37-190+` tok/s on RTX-class systems | sometimes plausible | not RX570/Vulkan/<=2GiB evidence; no direct strict integration |
| k2quant / FWHT / indexer compression | research implementations, not owner-runtime artifacts | no accepted-output owner measurement | incomplete | not sprint-integrable; FWHT is future context-memory work |

## Decision rules

1. **Strict gate is closed negative for this sprint unless a quality-valid resident artifact appears.** Even compact REAP66 at actual ctx131072 used `8183MiB` process VRAM nospec and `8445MiB` width4 on T4, before concurrency. Ten-way ctx2048 used about `5.8-6.2GiB` process VRAM and `3.4-4.0GB` VmHWM. Speed is also far below `100` accepted tok/s.
2. **If native/foreign REAP128 quality passes bounded generation/PPL:** measure its resident/cache traffic nospec, then exactly one official-MTP width2 grouped control. If traffic stays low and generation is coherent, it becomes the new best practical artifact even if strict remains NOT_GO.
3. **If REAP128 quality fails:** do not spend more time on speculative drafts. Keep denseC-noNextn nospec as the owner-usable artifact and publish REAP66+MTP width2 only as a clearly labeled research diagnostic.
4. **Do not re-open width3+ MTP, width7 DFlash2, BF16 draft, OceanZ, or ponzles.** They are measured closed for this sprint.
5. **Do not use DFlash2 as a concurrency solution.** Exactness is preserved by target verification, but acceptance collapses under true multi-sequence continuous batching; MTP remains mechanically correct there yet is speed-negative because verification adds work to an already compute-bound batch.

## Exact speculative diagnostic artifacts

- Official reduced-vocab MTP draft release asset: `qwen4-mtp-rv64europlus-q2k-outiq1-embq2k-draft.gguf`, `510,283,552B`, sha256 `83845ca1760d14ee8e32fa7e12fabc40d99d6168b5281351c595b255382137d1`, derived from `Qwen/Qwen4-35B-A3B` revision `c93e56b88723044caa5fb44d752795e41f7a0cc8` (`Update MTP weights (1207)`), Apache-2.0.
- Manifest asset: `qwen4-mtp-width2-diagnostic-manifest.json`, sha256 `aa80554f6bf930a742114c1fac8489a7026d6ddac510c23c7355ec120bced72d`.
- Owner download script: `download_mtp.ps1`, sha256 `fbf8281a805f371a2b8ab5856b054856d0c493fdc233d558c760df9dea49d498`.
- Speed-lane machine audit: `results/boom_final/resident_speculative_final/RESIDENT_DFLASH2_AUDIT.json`, sha256 `b63be58c6da990fe16e99a00889fbc1258c458007f44524cad8038d8438fbe38`.
