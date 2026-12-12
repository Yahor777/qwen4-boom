# Compact QSA ggml memory integration decision

Status: PASS_CPU_GGML_COMPACT_QSA_CONTROL_NOT_FINAL_RUNTIME; decision NEEDS_RUNTIME.

Implemented in the pinned llama.cpp tree: raw indexer rows and pooled indexer rows are separate ggml tensors. Raw rows stay addressed by global cache cell. Pooled rows use stable compact row IDs assigned from the tuple of raw member cells. Fixed-shape scatter padding writes dedicated scratch rows after the live pooled arena, not live rows.

Measured on the tiny synthetic qwen4exp CPU checkpoint: baseline and compact builds produced the same 16 accepted output tokens for prompt `hello`, seed 1. Real ggml context rollback/shared/replay tests passed 3/3. Allocator unit tests cover non-contiguous member cells, stable IDs, order-mode shift invariance, rollback/free-row reuse, multi-sequence sharing and fail-closed malformed/capacity inputs.

This is not final runtime proof: no CUDA/Vulkan/Windows/RX570 execution, no full model, no 128K-1M allocation, no speed measurement, no state-serialization compatibility proof, and no claim about eager/streamed logits parity or backend fault injection owned by Devin4.
