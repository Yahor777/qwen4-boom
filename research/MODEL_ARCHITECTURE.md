# Qwen4-35B-A3B architecture and checkpoint inventory

## Verified sources

Primary checkpoint metadata were read directly from Hugging Face rather than inferred from the model name.

- BF16 checkpoint: `Qwen/Qwen4-35B-A3B`
- inspected checkpoint revision: `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`
- FP8 checkpoint: `Qwen/Qwen4-35B-A3B-FP8`
- inspected FP8 revision: `aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c`
- GGUF reference: `unsloth/Qwen4-35B-A3B-GGUF`, revision `400b9113d44de8dfb8541a690aebbeaf8f597d3b`
- upstream code/readme: `https://github.com/QwenLM/Qwen4`

Raw per-tensor output: `results/tensor_inventory.csv` and `results/model_inventory.json`.

## High-level architecture

The official config declares `Qwen4MoeForConditionalGeneration` / `qwen4_moe` and `language_model_only: false`.

Text configuration highlights:

- hidden size: 2048
- layers: 40
- layer layout: repeating `3 × linear_attention` then `1 × full_attention` (10 full-attention layers and 30 linear-attention layers)
- maximum position embeddings: 1,048,576
- attention heads in full attention: 16
- key/value heads: 2
- head dimension: 256
- sparse attention indexer: 4 heads, head dimension 128, 1 KV head, compression ratio 4, budget 2048
- Gated DeltaNet/linear attention: 32 value heads, 16 key heads, head dimension 128, convolution kernel 4
- experts per MoE layer: 256
- active routed experts per token: 8, plus one shared expert
- expert intermediate size: 512
- shared expert intermediate size: 512
- vocabulary size: 248,320 padded
- n-gram size: 3
- n-gram base vocabulary scale: 10,000,000 per head-class, divided/stored through 16 head vocabularies and 128 row shards
- n-gram embedding position: PLE at layer id 2 in zero-based config notation; tensors are under `layers.1.ple`
- MTP: hybrid, one hidden layer, full attention, dedicated embeddings disabled

Vision configuration highlights:

- 27 visual transformer blocks
- hidden size 1152
- intermediate size 4304
- patch size 16, temporal patch size 2
- output hidden size 2048

## Exact tensor inventory

The BF16 safetensors index reports `total_size = 113,646,523,896` bytes.  Summing all shard tensor extents independently gives the same byte count.  The inventory contains:

- tensors: 1,466
- scalar parameter elements: 56,823,261,843
- payload: 105.842 GiB
- dominant dtype: BF16; small n-gram metadata tensors are I64

| category | tensors | parameters | payload | share |
|---|---:|---:|---:|---:|
| routed experts (main LM) | 80 | 32.212B | 60.000 GiB | 56.69% |
| n-gram embeddings/PLE | 137 | 20.501B | 38.187 GiB | 36.08% |
| Gated DeltaNet linear attention | 270 | 1.012B | 1.884 GiB | 1.78% |
| MTP subsystem | 31 | 0.859B | 1.599 GiB | 1.51% |
| output head | 1 | 0.509B | 0.947 GiB | 0.89% |
| token embeddings | 1 | 0.509B | 0.947 GiB | 0.89% |
| vision | 333 | 0.447B | 0.832 GiB | 0.79% |
| hyper-connections | 323 | 0.343B | 0.639 GiB | 0.60% |
| full attention | 90 | 0.286B | 0.532 GiB | 0.50% |
| shared experts | 160 | 0.126B | 0.235 GiB | 0.22% |
| routers | 40 | 0.021B | 0.039 GiB | 0.04% |

Reconciliation of parameter-count wording:

- main non-n-gram language-model tensor elements, excluding vision and dedicated MTP tensors: about **35.016B**, matching the official “35B” label;
- n-gram embedding/PLE tensor elements: **20.501B**, matching the official “plus 20B n-gram embedding” statement closely;
- dedicated tensors whose names begin with `mtp.`: **0.859B**.  The official README says “plus 2B MTP”; that larger count is not directly equal to the dedicated `mtp.*` tensor inventory and may include associated/shared parameters or different accounting.  This discrepancy should be resolved before implementation work depending on MTP size.

## Important tensor shapes

Main routed experts:

- 40 × `model.language_model.layers.N.mlp.experts.gate_up_proj`: `[256, 1024, 2048]` BF16, 1 GiB each
- 40 × `model.language_model.layers.N.mlp.experts.down_proj`: `[256, 2048, 512]` BF16, 0.5 GiB each

Shared expert per layer:

- `shared_expert.gate_proj.weight`: `[512, 2048]`
- `shared_expert.up_proj.weight`: `[512, 2048]`
- `shared_expert.down_proj.weight`: `[2048, 512]`
- `shared_expert_gate.weight`: `[1, 2048]`

Router per layer:

- `mlp.gate.weight`: `[256, 2048]`

Full attention layer tensors:

- `q_proj.weight`: `[8192, 2048]`
- `k_proj.weight`: `[512, 2048]`
- `v_proj.weight`: `[512, 2048]`
- `o_proj.weight`: `[2048, 4096]`
- indexer `index_qk_proj.weight`: `[640, 2048]`
- small q/k normalization tensors

Linear attention layer tensors:

- `in_proj_qkv.weight`: `[8192, 2048]`
- `in_proj_z.weight`: `[4096, 2048]`
- `in_proj_a.weight`: `[32, 2048]`
- `in_proj_b.weight`: `[32, 2048]`
- `out_proj.weight`: `[2048, 4096]`
- `conv1d.weight`: `[8192, 1, 4]`
- small `A_log`, `dt_bias`, norm tensors

Token embeddings/output:

- `model.language_model.embed_tokens.weight`: `[248320, 2048]`
- `lm_head.weight`: `[248320, 2048]`
- embeddings are not tied (`tie_word_embeddings: false`)

N-gram embedding/PLE:

- 128 shards named `ngram_embedding.shard_S.weight`
- each shard shape: `[1250028, 128]` BF16, 305.176 MiB
- total shard rows: 160,003,584
- measured 16 head vocab sizes: 10,000,019 through 10,000,339; cumulative offsets sum consistently to about 160M rows
- `key_proj.weight`: `[8192, 2048]`; `value_proj.weight`: `[2048, 2048]`; convolution `[8192,1,4]`

MTP:

- one hybrid MTP layer, including its own full attention, MoE expert tensors, shared expert, router and hyper-connection tensors
- MTP routed expert tensor shapes match the main expert shapes
- dedicated `mtp.fc_embedding.weight` and `mtp.fc_hidden.weight` are `[2048,2048]`

Vision:

- 27 blocks with attention `qkv` `[3456,1152]`, projection `[1152,1152]`, MLP `[4304,1152]` and `[1152,4304]`
- merger and patch embedding tensors; total vision payload 0.832 GiB

## FP8 checkpoint observations

The official FP8 checkpoint index total is **60,156,564,986 bytes (56.023 GiB)**, versus 113.647 GB/105.842 GiB for BF16.  Its quantization config uses blockwise dynamic FP8 (`weight_block_size: [128,128]`).  Many modules are explicitly not converted, including embeddings, output head, hyper-connections, linear attention, shared experts, routers, vision, and most MTP non-expert modules.  Routed experts are converted and stored with per-block `weight_scale_inv` tensors.  The n-gram embedding modules themselves are not listed among the exclusions.  Direct shard-header inspection confirmed `ngram_embedding.shard_0.weight` is stored as `F8_E4M3` with a separate `weight_scale` tensor, confirming that the large n-gram table is FP8-quantized in that checkpoint.

This official approximate checkpoint is still more than 5× above the 10 GB decimal target.

## GGUF reference observations

HTTP HEAD measurements are stored in `results/external_gguf_sizes.json`:

| GGUF variant | total size |
|---|---:|
| UD-IQ1_S | 19.811 GiB |
| UD-IQ1_M | 20.811 GiB |
| UD-IQ2_XXS | 21.790 GiB |
| Q8_0 | 55.873 GiB |

The second shard of `UD-IQ1_M`, `UD-IQ1_S`, and `UD-IQ2_XXS` has the same ETag and exact length (10.729 GiB), indicating byte-identical reused content across those variants.  This is consistent with the architectural inventory: the n-gram side is huge and does not automatically shrink merely because the dense/expert matrices are aggressively quantized.

## Architectural implications for compression

1. Routed experts and n-gram embeddings are the only categories large enough to matter for a 10 GB target.
2. Compression of attention, norms, routers, hyper-connections, vision, or shared experts cannot by itself approach the target.
3. A complete standalone text model must address both:
   - 60 GiB of main routed experts; and
   - 38.187 GiB of n-gram embeddings/PLE.
4. Removing vision saves only 0.832 GiB and is therefore not sufficient, though it may be appropriate for a text-only target.
5. Removing MTP saves at most 1.599 GiB of dedicated tensors and changes speculative-decoding capability; it is optional but not a primary solution.
6. Preserving exact bytes for the complete model at even an optimistic 0.70 encoded-byte ratio would leave about 74 GiB, far above 10 GB.  Thus exact lossless compression alone cannot satisfy the target.
