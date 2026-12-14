# Measured decision tree — Qwen4-Boom sprint, final 2026-12-14

Status: final measured integration artifact, **not strict RELEASE_GO**. Cloud Linux/T4/Vulkan numbers are mechanism diagnostics only, never RX570/Windows evidence. Accepted output means final completion tokens only; rejected draft tokens never count.

## Hard constraints being optimized jointly

- complete text+vision package <= `20,000,000,000` bytes
- one independent request >= `100` accepted output tokens/s
- model VRAM <= `6 GiB`; attributable physical RAM <= `2 GiB`; 2 physical CPU cores
- physical SSD <= `14,000,000` bytes per accepted output token
- true 128K-1M context, 10 independent concurrent requests, BF16-like quality, offline

## Measured candidate tree

| candidate | package economics | measured speed/traffic | quality | final decision |
|---|---|---|---|---|
| immutable fallback q3d6-noNextn | model `19,147,716,088B`, sha256 `1eeb047f7adc29e99b0aa609996904bfe68800c837455e2fa9290c3f5c6e60e1` | owner-shape class remains streaming and single-digit tok/s | bounded practical usability equivalent to denseC | preserve immutable; not strict |
| denseC-splithead-noNextn nospec | model `18,895,140,416B` + q8 mmproj = `19,509,334,944B` complete | paced cache4096 mean `6.999458` accepted decode tok/s; `80.387MB` process-read/accepted output | best quality-validated practical diagnostic, but BF16-noninferiority unproven | **primary owner-usable artifact** |
| denseC + Sagittarius DFlash2 width4 | adds `221,253,280B` | exact bounded controls; one T4 control `7.90` vs `6.73` tok/s (+17.4%) but traffic worsened about `90.8` -> `110.6MB`/output; RU neutral/negative | target quality unchanged by exact verification | optional domain-specific diagnostic only |
| TableFree unpruned | base `15,521,959,520B` plus mmproj | memory-pressure traffic about `2526-2680MB`/accepted output in quality-lane controls | PPL `2.5151`, close to fallback `2.5198` on screen | quality passes screen but traffic economics reject it |
| TableFree-REAP66 prune-only | `5,737,056,448B` | cold `4.151tok/s` at `1.514MB`/accepted; warm `3.828tok/s` at `0.0MB`; resident T4 grouped nospec about `28tok/s` | PPL `4.8213` vs target `2.5151`; generation degenerate | traffic breakthrough, quality rejection |
| REAP66 + fitted rank8 recovery adapter | adapter f16 `324,423,136B` | no speed integration because quality fails | best PPL `4.3646` at scale `0.25`; generation still repetition-degenerate; only ~23% layerwise error reduction | negative; small adapters insufficient |
| REAP66 + official reduced-vocab MTP width2 | draft `510,283,552B` | resident grouped exact `8/8`; warm `37.70` vs `27.79` accepted tok/s (+35.7%), warm reads `0`, VRAM `5509MiB`, VmHWM `1.737GiB` | target still degenerate REAP66 | best measured single-stream speculative diagnostic, not usable model |
| REAP66 + Sagittarius DFlash2 width4 | draft `221,253,280B` | resident grouped exact `8/8`; warm `36.96` vs `28.54` (+29.5%), warm reads `0` | target still degenerate REAP66 | close second single-stream; fails true concurrency mechanistically |
| TableFree-REAP128 foreign selection | `8,801,749,184B`, sha256 `17b26a7b9fa62d7ca475e8c95fd14db9532849801f3eda1173537a2ce2440e19` | cold `79.6MB`/accepted; warm `33.3` then `22.6MB`/accepted; decode up to `13.76tok/s` | PPL `3.7598`; coherent math/code/json but multilingual/factual damaged; tiny vision smoke mostly intact | experimental fallback only, not final quality |
| REAP128 + official MTP width2 | same +510MB draft | exact `8/8`; warm `13.52` vs `14.33` accepted tok/s nospec (-5.6%); traffic worsens `30.60` vs `24.71MB`/accepted warm | unchanged | **rejected**: speculation increases expert-union traffic when cache incomplete |
| native rank-based REAP128 | would be same class | not built | expanded 16,384-token/layer capture still unstable: Spearman mean `0.662`, top128 overlap `75.3%` | **closed structural negative**; expert importance is highly diffuse/context-dependent |
| REAP128 Q2_K requant | `7,275,770,048B`, sha256 `4a819057f3284e1832c5557af9933f28acb2bda5e08c176109d91d6988c9cb21` | traffic not worth measuring because quality/size dominated | PPL `5.2795` vs REAP128-Q3 `3.7598`, REAP66-Q3 `4.8213`; pessimistic Q3->Q2 lower bound | **strictly dominated**; worse quality than REAP66 at larger bytes |
| public CUDA/HIP host-RAM systems | often tens of GiB host RAM plus fast NVMe/PCIe | public claims roughly `37-190+` tok/s on RTX-class systems | sometimes plausible | not RX570/Vulkan/<=2GiB evidence; no direct strict integration |
| FWHT/indexer compression | research-only | no accepted-output owner measurement | fwht4 approximately neutral at ctx4096; indexer q8 ~1% class cost | future context-memory work, not sprint integration |

## Final decision rules

1. **Strict gate is closed negative for this sprint.** Actual ctx131072 compact REAP66 used `8183MiB` process VRAM nospec and `8903MiB` with MTP width2. Ten-way ctx2048 used exact process VRAM `5798-6229MiB` across measured arms. VmHWM is workload-history dependent: the dedicated composition probe measured `2.105GB` decimal nospec (`1.960GiB`) and `2.573GB` decimal MTP width2 (`2.397GiB`), while prior realistic harnesses reached `3.443-3.96GB` decimal. Speed is far below `100` accepted tok/s.
2. **denseC-noNextn nospec remains the owner-usable practical artifact** because it is the best quality-validated complete package, even though it fails speed and SSD gates.
3. **Foreign REAP128 is only an experimental fallback.** It is coherent but multilingual/factual-damaged and traffic-failing. Do not attach MTP or DFlash2 to it.
4. **Native REAP128 is not built.** The expanded capture proves the ranking instability is data-scale-invariant under the predeclared guard; this is not fixed by more of the same capture data.
5. **Do not reopen width3+ MTP, width7 DFlash2, BF16 draft, OceanZ, ponzles, Q2_K requantization, adapter transfer, cache-incomplete speculation, or DFlash2 concurrency.** They are measured closed for this sprint.
6. **Future compression must change axis.** Plausible directions are recovery training at scale or structured higher-bit expert-output compression with custom kernels, not rank-based expert removal or stock 2-bit requantization.

## Exact speculative diagnostic artifacts

- Official reduced-vocab MTP draft release asset: `qwen4-mtp-rv64europlus-q2k-outiq1-embq2k-draft.gguf`, `510,283,552B`, sha256 `83845ca1760d14ee8e32fa7e12fabc40d99d6168b5281351c595b255382137d1`, derived from `Qwen/Qwen4-35B-A3B` revision `c93e56b88723044caa5fb44d752795e41f7a0cc8` (`Update MTP weights (1207)`), Apache-2.0.
- Corrected manifest asset r2: `qwen4-mtp-width2-diagnostic-manifest-r2.json`, sha256 `796ca90f820b6685f2a561bbc85aad0d8583179be031d0ecc5a48bbea7fb7cd8`.
- Owner download script: `download_mtp.ps1`, sha256 `fbf8281a805f371a2b8ab5856b054856d0c493fdc233d558c760df9dea49d498`.
- Speed-lane machine audit: `results/boom_final/resident_speculative_final/RESIDENT_DFLASH2_AUDIT.json`, sha256 `5fcda965ad6f0ef075dd6020c10104cd825222ed10e4c60a5a1b6854d5bfd6d1`.
- REAP128 release manifest: `manifest-reap128.json`, sha256 `23d6770cc72d0b25f709b3e2e1f1d343ee17d54da78ef536f4f039cbc9cc4a09`.
- REAP128 downloader: `download_reap128.ps1`, sha256 `8784a8c42a90d1dc19d32424f48b2b79fe49904a78986234264b5b5a1b843d0e` at this checkpoint.
