# Phase 2: пересмотр Phase 1

## Проверенное состояние репозитория

Phase 2 начата от commit `fa07a158712f37252c4b2ab08fc3bd1d996710bb` (`fa07a15`) в отдельной ветке `devin/phase2-functional-compression`. `main` не изменялся. Предупреждение о неудачном pull из прошлой сессии, по проверенному состоянию remote, согласуется с тем, что ветка первоначально ещё не имела upstream/remote history; разрушительных действий не выполнялось.

## Что Phase 1 установил корректно

1. Полный BF16 checkpoint содержит 1,466 tensors и 56.823B parameters; payload 105.842 GiB.
2. Routed experts занимают 60.000 GiB (56.69%), PLE/ngram embeddings — 38.187 GiB (36.08%).
3. Exact entropy coding BF16 далеко не достигает 10×: zero-order uint16 Huffman дал ratios около 0.675–0.688; zstd/bitplane результаты ещё хуже.
4. Весовой уровень expert redundancy слабый: mean prediction relative error около 0.936; independent weight-space SVD давал большие ошибки.
5. Прямой Naive NumPy LUT execution медленный, но это не доказывает фундаментальную медленность LUT.

## Что Phase 1 не доказал

1. Не было полноценного model inference baseline.
2. Не было реальных активаций и routing traces.
3. Tensor-level Frobenius error не является достаточным критерием функционального сохранения.
4. Не было доказательства ни возможности, ни невозможности aggressive approximate compression.
5. Не было корректного сравнения методов при одинаковых byte budgets.

## Как Phase 2 исправляет методологию

1. Построен полноценный llama.cpp GGUF baseline на T4 с BF16 PLE shard.
2. Созданы calibration/validation/heldout splits с запретом fitting на heldout.
3. Реализована точная статическая трассировка PLE row ids.
4. Реальные routing ids и входные активации expert matmul собраны через локально модифицированный `llama-imatrix`.
5. Качество custom low-bit PLE compression проверяется end-to-end через surrogate replacement: численно квантованные строки временно записываются в BF16 таблицу, затем исходные байты восстанавливаются.
6. Decode/indexing speed проверяется отдельным C/AVX2 microbenchmark, а не NumPy advanced indexing.

## Сохранённые ограничения Phase 1

1. Exact compression остаётся недостаточной для цели ≤10 GB.
2. Expert weight-space low-rank/co-clustering без activation awareness выглядит слабо.
3. Нельзя заявлять сохранение всех способностей только по WikiText perplexity.
