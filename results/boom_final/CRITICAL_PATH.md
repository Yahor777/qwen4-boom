# Qwen4-Boom critical path — active coordinator revision

Статус: **NO_RELEASE_GO**. Это не отказ от цели, а бюджетное доказательство того, какая архитектура обязана появиться для совместного прохождения всех strict gates.

## Жёсткая арифметика

При `>=100 accepted output tokens/s` и `<=100 MB/s` физического SSD бюджет steady-state равен **1 MB на accepted token** суммарно для всех чтений/записей. Текущий лучший fallback имеет около **2.21 GB logical active weight bytes/token**, то есть выше бюджета примерно в **2210x** ещё до physical read amplification, KV/state, page cache, PCIe и runtime scratch.

Следствия:

1. Streaming полного 35B MoE не может быть final route. Даже clairvoyant block/cache oracle и exact MTP не дают требуемых порядков.
2. Инференс-критичные веса должны быть преимущественно resident внутри `<=3 GiB VRAM + <=2 GiB RAM`; иначе они снова попадут в SSD traffic.
3. RX570 имеет конечную bandwidth/вычислительную мощность. Если scanning весов составляет около 3 GB на trunk token, теоретический потолок уже близок к 100 tok/s даже без overhead. Поэтому необходимы одновременно compact resident core и exact multi-token acceptance/amortization.
4. Exact BF16 attention state на 1M/10x128K сам по себе занимает десятки GiB в measured/projected ledgers. Long-context route обязан быть compressed/recurrent/retrieval state, а не точным dense KV cache; это должно проверяться как отдельное quality approximation.
5. Vision и 10 active concurrent requests добавляют memory/compute, поэтому они не могут быть “бесплатным” дополнением поверх text-only модели.

## Что уже falsified или недостаточно

- topK reduction, cache tuning, broad width reduction, correction/re-encoding, cross-expert sharing, low-rank/shared expert bases и simple PTQ allocation не закрывают active-byte/quality wall.
- Devin2 H18/H19: локальные vector improvements не превратились в downstream win; H18 downstream KLD `.02371 -> .02390` против random `.02401`.
- Собственный nonlinear posthoc screen b65086: cheap calibration объясняет почти весь небольшой PLE vector gain; nonlinear low-rank correction практически нулевая на PLE и ухудшает heldout MoE diagnostic.
- Multi-token expert coalescing реально существует, но недостаточно: measured K=8 routed expert union остаётся порядка `0.49-0.52` от K=1, т.е. только около 2x на фоне требуемых порядков.
- Compact QSA уменьшает allocator overhead и duplicate pooled arena, но exact attention/indexer memory всё равно несовместим с final memory gates на 1M/10x128K.

## Единственное правдоподобное направление

Нужна **архитектурно-новая производная**, а не ещё один posthoc patch к 35B:

1. **Compact resident core**: примерно `<=2-3 GiB` весов, реально сканируемых на trunk pass; вероятно q3/q4 small dense или radically compressed recurrent/attention hybrid.
2. **Teacher-cold semantic memory**: большой compressed Qwen4 package может оставаться на SSD как knowledge/weight memory, но обращения к нему должны быть rare/amortized, в среднем заметно ниже `1 MB/accepted token`.
3. **Exact multi-token verification**: не для ускорения полного 35B trunk, а для amortization compact core; accepted draft tokens считаются только после verifier acceptance.
4. **Compressed long-context state**: recurrent/indexed/retrieval memory с measured quality vs BF16 teacher, not exact-KV relabelling.
5. **Small vision pathway**: mmproj/vision encoder должен входить в тот же memory/compute/SSD ledger.

Это направление не доказано. Оно является единственным классом решений, который не закрыт текущей арифметикой. Качество `3-8B`-scale student против `35B-A3B BF16` — главный открытый риск.

## Ближайшие measurable проверки

1. Использовать validated capture/injection harness для aligned teacher/student datasets: hidden states, compressed logits, token targets, domain manifests, heldout split.
2. Получить/сгенерировать compact teacher captures без повторных huge downloads, координируясь с Devin2; если это невозможно, отдельно обосновать одиночный teacher acquisition.
3. Проверить distillation feasibility на small proxy student: agreement/KLD/PPL per domain и marginal value of cold teacher retrieval, а не только vector-space error.
4. Замерять actual CUDA/CPU hybrid runtime fallback на этой VM как diagnostic, never as RX570 proof.
5. Интегрировать H20 только после downstream validation и runtime interface review.
