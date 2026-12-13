# Next executable step — final overnight state

Немедленный executable next step для владельца:

1. На Windows/RX570 пересобрать runtime через `.\build.ps1`, затем запустить fallback через `.\start.ps1`. Скрипт теперь использует `-ctk q8_0 -ctv f16` по умолчанию. Это лучший проверенный fallback diagnostic, **не RELEASE_GO**.
2. Если нужна только практическая локальная модель, использовать release `boom-final-20261212-c` и не ждать strict-gate PASS: measured quality/speed/SSD/context gaps подтверждены.
3. Если продолжать research после overnight, не повторять закрытые lanes: representation-only expert compression, static frequency-pruned experts/PLE, zero-training depth truncation, posthoc lowrank/affine stitching, packed-QSA-as-memory-solution, simple dense replacement MoE.
4. Исследовательский frontier теперь точнее: сочетание dynamic temporal expert locality + radically retrained top1/small-expert architecture и sparse/pooled/cold-KV attention. См. `RESEARCH_FRONTIER_JOINT_LEDGER.json`: optimistic byte/memory scale для 128K может приблизиться к strict envelope, но только при несуществующих пока качественном top1 student, custom pool-aligned cold-KV pager, raw-indexer ring и compressed/hierarchical indexer. Это не candidate.
5. Следующий honest model experiment — end-to-end teacher-logit distillation small multi-layer student с student-state inputs, а не teacher-forced single-layer operator fit; параллельно нужен systems proof-of-concept cold pooled KV/indexer, потому что naive 4KiB random-read amplification убивает traffic budget; compressed/hierarchical indexer является только systems enabler, поскольку exact indexer сам захватывает лишь ~50.7% oracle attention mass.
6. Не использовать metadata `indexer.top_k=64` или lower-topk cold-KV как fallback improvement: moderate-context needle positive, но mixed-domain KLD уже material, gate-context sparsity в 8–128x экстремальнее tested, а runtime memory implementation отсутствует.
7. Любой следующий кандидат обязан начинаться с joint ledger на одной конфигурации: accepted tokens only, physical SSD counters, attributable RAM/VRAM incl file-backed/cache/driver, prefill/decode separately, 1x128K and 10x128K state, vision bytes.

Не тратьте время на масштабирование static width256/top8 subset-MoE или width128/width256 full-coverage reduced experts: все measured closed/negative.
