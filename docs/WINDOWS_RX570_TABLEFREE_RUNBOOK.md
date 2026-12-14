# Qwen4-Boom TableFree — Windows / Ryzen 5 5600 / Radeon RX 570 8GB runbook (DRAFT, cloud-validated only)

Status: diagnostic candidate, NOT strict release. Commands below are the intended owner-shape; they were validated on Linux/Vulkan-T4 cloud, NOT on the owner machine. Treat as executable instructions requiring owner-side verification.

## 0. Files (exact, verify hashes)

- `wolle-one-checkpoint-Q3_K_XL.gguf` — 15,521,959,520 B, sha256 `840186e806863f2d87a79c09ab6dba44976e35d8f3bc1677cb15e3a72d4b3be6`
  Source: https://huggingface.co/wolledotai/Qwen4-35B-A3B-TableFree-GGUF rev eb9b58ebcd470dff29609f9ceb03e8318c58e40d (apache-2.0)
- `mmproj-BF16.gguf` — 902,822,112 B, sha256 `fe319402da98329567669f17b6dc097055f31ead969c7f66b284faba17e0d71f`
- Runtime: stock llama.cpp OR exact v13 chain build (commit 59b716523f1ba73be12a9f0f51eb4c072b7fa523 + canonical patch sha256 783f5c1c... + rollup-v13 sha256 3d990dee...) — Vulkan backend. Windows Vulkan requires AMD Adrenalin driver with Vulkan support.

## 1. Memory reality check (strict gates)

Model file 15.52 GB exceeds 6 GiB VRAM — full GPU offload impossible. Partial offload + CPU hybrid is the only owner-shape. Combined RAM+VRAM attributable budget 8 GiB is EXCEEDED by model residency alone: strict simultaneous gates FAIL regardless of tuning. What follows is the best practical diagnostic configuration.

## 2. Practical launch (best-effort diagnostic)

```
llama-server.exe -m wolle-one-checkpoint-Q3_K_XL.gguf ^
  --mmproj mmproj-BF16.gguf ^
  --port 8080 -c 32768 -t 2 ^
  -ngl 20 --cache-type-k q8_0 --cache-type-v q8_0 ^
  --no-mmap=false
```

- `-t 2`: two physical cores as specified.
- `-ngl N`: raise until VRAM ~5.5 GiB used (watch `rocm-smi`/driver overlay or GPU-Z). On RX 570 expect ~15-25 of 41 blocks before hitting 6 GiB with KV.
- Context: native 1,048,576 supported by model; practical KV cache cost at 128K q8_0 ~ several GiB — large contexts trade against offload depth.
- Vision: `--mmproj` as above; server accepts image_url content parts.

## 3. Expected performance (honest estimate, not measurement)

- 3B active params/token at Q3 on 2 Zen3 physical cores: dense-attention+expert matmul traffic dominated by expert bytes streaming from RAM/SSD. Expect single-digit to low-tens of tok/s. **100 accepted tok/s strict gate is unreachable on this hardware with this package** — confirmed by byte economics: 15.5e9 resident / no streaming allowance.
- VRAM ≤6 GiB: achievable with partial offload. RAM ≤2 GiB attributable: NOT achievable — mmap-resident model pages count.

## 4. Verification steps owner-side

1. sha256 both files before first run.
2. Load smoke: server `/health` ok, then `/v1/chat/completions` with a one-word factual question.
3. Vision smoke: POST image_url case (red square) — expect "red".
4. Throughput: measure `tokens_per_second` from server response timings on a 128-token greedy generation; record alongside RAM/VRAM/SSD counters for the truthful gate matrix.

## 5. Truthful gate matrix (pre-filled, owner measurements pending)

| gate | target | expected/known |
|---|---|---|
| package ≤20e9 B | PASS (16.42e9 incl vision) | verified byte-exact |
| ≥100 accepted tok/s single request | FAIL (hardware-architecture bound) | expect <15 |
| model VRAM ≤6 GiB | PASS with partial offload | not yet owner-measured |
| RAM ≤2 GiB attributable | FAIL (residency) | structural |
| SSD ≤14MB/accepted token | PASS if resident | requires full RAM residency contradicting RAM gate |
| 128K-1M context | model-capable PASS, memory-cost caveat | KV q8 measured in cloud |
| 10 concurrent | FAIL expected | memory+bandwidth |
| BF16-like quality | PARTIAL — PPL screen equal to fallback, trivia easy-facts intact, long-tail regression expected | evidence in DEC14_TABLEFREE_REPRODUCTION_VERDICT.json |
| offline | PASS | gguf local |


## 6. Experimental low-memory variant: TableFree-REAP66-noNextn (quality-lossy diagnostic)

- File: `TableFree-REAP66-noNextn.gguf` — 5,737,056,448 B, sha256 `661a855598b4135bd009ae67f482b12ae9105bea92efd048e02dd6170ef602e2` (local build artifact, reproducible: prune script sha256 7283fa87... + selections json + verified TableFree base; not yet published)
- Cloud-measured owner-shape economics (cgroup 4GiB, T4 Vulkan): cold decode 4.15 tok/s at 1.5MB/accepted-token streaming (passes 14MB SSD budget), warm steady-state ZERO streaming, VmHWM 4.5GB, VRAM 2.8GB partial offload. This is the only artifact class that can satisfy memory+SSD gates simultaneously.
- WARNING: quality currently fails — PPL 4.82 vs 2.52 unpruned, degenerate repetition without a trained recovery adapter. The anik-jha adapter does NOT transfer zero-shot. Do not ship to owner as working model; diagnostic only.


## 6. Experimental: TableFree-REAP128-noNextn (quality-coherent, traffic-failing, NOT release)

Status 2026-12-14: experimental diagnostic only. Download from release `boom-reap66-experimental-20261214` (6 parts, join with copy /b on Windows or cat on Linux; verify full sha256 `17b26a7b9fa62d7ca475e8c95fd14db9532849801f3eda1173537a2ce2440e19`, size 8,801,749,184 B).

Measured on cloud T4 (NOT RX570 evidence), owner-shape simulation cgroup memory.max=4G, `-cmoe --moe-cache-mib 3328 -ngl 99`:
- PPL val_screen seed42: 3.7598 (vs unpruned TableFree 2.5151; vs REAP66 4.8213)
- generation: coherent non-degenerate, math/json/code correct; multilingual/factual damaged (pl -> wrong language, ru factual failures)
- vision with mmproj-BF16: 4/5 pass
- traffic: cold 79.6 MB/accepted token; warm 33.3 then 22.6 MB/token falling; decode 7.8-13.8 tok/s
- SSD budget 14 MB/token: FAIL even warm. RAM-resident full cache impossible because 128x40=5120 experts do not fit 3328 MiB cache.
- MTP width2 speculative: REJECTED by speed lane (warm speed -5.6%, traffic worsens ~30.6 vs 24.7 MB/accepted).

Windows run (after joining parts):
```
llama-server.exe -m TableFree-REAP128-noNextn.gguf --mmproj mmproj-BF16.gguf -c 4096 -ngl 99 -cmoe --moe-cache-mib 3328 -b 2 -ub 2 --port 8080
```
Expect: RX570 8GB VRAM pressure near limit (measured 5899 MiB cloud), streaming-heavy decode. This artifact demonstrates the prune-quality frontier, not a shippable model.
