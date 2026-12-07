# References

All external claims used in the Phase 1 reports are limited to these inspectable sources.  No benchmark or compression result is attributed to a paper unless independently marked as such.

## Model and checkpoint sources

1. Qwen4-35B-A3B Hugging Face checkpoint: https://huggingface.co/Qwen/Qwen4-35B-A3B
   - inspected revision: `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`
2. Qwen4-35B-A3B-FP8 Hugging Face checkpoint: https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8
   - inspected revision: `aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c`
3. Qwen4 upstream repository: https://github.com/QwenLM/Qwen4
4. Unsloth GGUF repository: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
   - inspected revision: `400b9113d44de8dfb8541a690aebbeaf8f597d3b`

## Compression research

5. Zhang, Hariri, Zhong, Chaudhary, Sui. “70% Size, 100% Accuracy: Lossless LLM Compression for Efficient GPU Inference via Dynamic-Length Float (DFloat11).” arXiv:2504.11651. https://arxiv.org/abs/2504.11651
   - used only as motivation for BF16 entropy/dynamic-length coding;
   - Phase 1 measurements are independent tensor-level measurements.

## Software/format documentation

6. Safetensors format/specification: https://github.com/huggingface/safetensors
7. Hugging Face Hub API and resolve endpoint behavior: https://huggingface.co/docs/hub/api
8. Zstandard format/library: https://github.com/facebook/zstd
9. NumPy: https://numpy.org/
10. scikit-learn randomized SVD and clustering implementations: https://scikit-learn.org/

## Hardware references used only for first-order modeling

11. NVIDIA Tesla T4 product specifications: https://www.nvidia.com/en-us/data-center/tesla-t4/
12. AMD Radeon RX 570 public specifications: https://www.amd.com/en/products/graphics/radeon-rx-570

The RX 570/T4 numerical values in `src/qwen4boom/performance_model.py` are modeling assumptions, not measurements.  Phase 1 did not measure either target GPU.
