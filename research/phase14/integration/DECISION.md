# Phase14 integration decision

## Verdict

CONTINUE with Boom-Ready as an external-weight diagnostic baseline. It is runnable on the CPU VM through a real OpenAI-compatible API, but it is **not** final Boom-10G, not quality/parity approved, not RX570/Windows validated, and its complete weight footprint is 22,415,513,376 bytes.

## Measured now on this VM

- Text API smoke: PASS for stream text plus non-stream code/RU/PL completions on real SHA-verified external GGUF weights.
- Vision API smoke: PASS on synthetic image with real BF16 mmproj execution; this is not a vision quality benchmark.
- Parallel API: PASS for 1/2/4/8/10 simultaneous clients, one server/model load, `--parallel N`, 2048 context per slot, 16 completion tokens each, no errors and no foreign sentinel leakage.
- Parallel10 measured end-to-end aggregate accepted-output throughput: 8.871 tok/s; per-request avg 0.893 tok/s; p95 completion latency 18.032s; peak RSS 13,543,477,248 bytes. This is a shared-Xeon CPU VM measurement, not RX570 evidence.
- Speculative decoding is disabled by default because Phase13 strict greedy exactness remains FAIL for DFlash2/native MTP. The ngram repetition exact PASS is narrow and does not repair DFlash2.

## LAMQ decision

LookAtMyQuant was inspected at commit `42cd33945fe88e9908b16f2dfe5f41d025f16cb0` (pyproject 0.7.0, MIT). It is not selected for the immediate Windows/RX570 Ready profile because the actual runtime is MLX/Swift/NVIDIA CUDA, no RX570 Vulkan backend was found, and the CUDA server serializes generation behind a lock rather than providing 10 active continuous-batching slots. Publisher scores/speeds remain unreproduced.

## Compact decision

Boom-Compact-ALPHA is not released. PR49/PR52 inputs are pinned, but the complete semantic packed artifact, router/expert GGUF integration, downstream quality evidence and speed evidence are absent. The projected PR52 hybrid whole size 9,889,378,744 bytes is arithmetic only and cannot be called runnable or quality-passing.

## Required user-local validation

Run the commands in `LOCAL_TEST.md` on the Ryzen 5600 + RX570 Windows machine. Treat `PARALLEL10_PASS` here as CPU-VM functional evidence only; Windows/RX570 remains `LOCAL_VALIDATION_REQUIRED`.
