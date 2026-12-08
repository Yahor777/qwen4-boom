# Agent 4: checkpoint inventory

## Фактически доступная модель

Используется уже существующий GGUF:

`/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`

Размер первого shard: **15,537,914,144 bytes**. Второй shard является symlink на BF16 PLE GGUF около 39 GB. Это не original BF16 checkpoint.

Metadata GGUF:

- architecture: `qwen4exp`;
- context length metadata: 1,048,576;
- embedding length: 2048;
- routed experts per MoE layer: 256;
- experts used per token: 8;
- expert FFN width: 512;
- shared expert FFN width: 512;
- attention heads: 16, KV heads: 2;
- full attention interval: 4;
- PLE: 1 layer, ngram size 3, heads per ngram 8;
- hyper connection count: 4.

## Payload accounting

Всего tensor payload в core GGUF: **15.527 GB decimal**, 911 tensors.

| category | bytes decimal | comment |
|---|---:|---|
| routed experts, physical file | 12,561,940,480 | включая blk.40 |
| routed experts, blk.0–39 | 12,108,955,648 | основные 40 layers |
| routed experts, blk.40 only | 452,984,832 | auxiliary/unused в текущем runtime warnings |
| token embeddings | 1,017,118,720 | BF16 |
| attention | 671,373,312 | основные attention tensors |
| output head | 417,177,600 | Q6_K |
| MTP/hyper-connection aux | 373,895,168 | nextn/hc tensors |
| shared experts, blk.0–39 | 133,693,440 | plus 1.77 MB blk.40 |
| routers, blk.0–39 | 84,213,760 | plus 2.11 MB blk.40 |
| PLE runtime projections | 42,106,880 | не сам BF16 ngram embedding shard |
| attention indexer | 28,847,104 | indexer tensors |
| other SSM/hyper tensors | 184,229,376 | mostly `ssm_*` and related |

Важное наблюдение: файл физически содержит expert/router/shared tensors для `blk.40`, но логи текущего llama.cpp runtime ранее сообщали `model has unused tensor blk.40... -- ignoring`. Поэтому physical checkpoint bytes не равны active main-model bytes. Это надо проверять отдельно перед любым storage claim; нельзя автоматически считать blk.40 свободно удаляемым без end-to-end validation.

Полный per-tensor inventory: `results/parallel/agent4/gguf_tensor_inventory.csv`; aggregate JSON: `results/parallel/agent4/checkpoint_inventory.json`.
