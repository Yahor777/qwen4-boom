# Phase13 Agent1 DECISION

## Вердикт

**REAL GENERATION PASS / INTEGRATION NO-GO / NOT A RELEASE.**

Полностью реальная модель на CPU-only VM загружена и генерирует текст из SHA256-verified compact diagnostic weights: target-only и DFlash2 оба работают. Mock/fake weights не использовались. Однако greedy exactness baseline-vs-speculative **FAIL** на width1/2/4/8 для reasoning prompt и на длинном no-thinking ответе даже при width1. Короткий stop-controlled no-thinking ответ совпал. Контроль native MTP width1 дал **token-identical** тот же divergent output, что и DFlash2 width1, при разных draft architecture/acceptance counters; это поддерживает гипотезу общей batched-verification numerics. Direct logits probe measured serial-vs-batch differences up to **2.22073746** absolute и **1/16 argmax flip** на near tie. Новый serialized memory probe показывает bitwise-identical state у двух independent serial controls, но batch-dependent state после identical 8-token batch. Region-decoded analysis: prompt positions bitwise identical, первые continuation positions отличаются только tiny F16 amounts, затем ошибка amplified; attention K max abs **0.538879**, recurrent R max abs **1.532921**, recurrent S max abs **0.100851**, indexer K max abs **0.260254**. Это сильное evidence batch-dependent numerical/state evolution. Inspected patched CPU GATED_DELTA_NET loops recurrent tokens serially within each sequence/head, поэтому widening divergence consistent with tiny batch-dependent numerical seeds amplified by nonlinear recurrence; direct no-rollback probe nevertheless не включает speculative rollback/replay и не различает nonassociative arithmetic vs state defect.

Rollback-layout probe теперь учитывает representation semantics: width2 batch keeps pending inputs/state until rollback/commit, поэтому raw unflushed serial-vs-batch comparison was invalid as committed-state evidence. После forced single-token flush committed conv window differs max abs **1.412654**, recurrent S max abs **0.052937**; stale pending tail max abs **25.291845** excluded from logical committed-state interpretation. Это поддерживает numerical drift в actual replay layout, но не является test actual rejection rollback path. Наконец, repetition ngram-simple control с реальным acceptance (**10 drafts, 36/40 draft tokens accepted**) дал exact PASS и 21.59 vs 14.19 tok/s на CPU VM. Значит verification framework не обречён всегда diverge, но DFlash2 exactness остаётся FAIL; numerical sensitivity остаётся leading explanation, а recurrent-state bug не исключён.

Это не RX570 measurement. Устройство выполнения — shared Xeon CPU VM без GPU/Vulkan. Все скорости являются diagnostic CPU evidence only.

## Что измерено

- compact diagnostic artifact: **22,415,513,376 bytes**, на **12,415,513,376 bytes** выше decimal 10GB.
- target-only server median accepted output в одном baseline run: см. `RUNTIME_PROFILE.json`.
- DFlash2 width2 в одном первом run: accepted output около 15.1 tok/s на CPU VM, draft acceptance около 0.679, mean len 2.333. Independent 3-repeat width2 controls дали: context2K baseline **15.612 tok/s** vs speculative **14.131 tok/s**, context8K baseline **14.105 tok/s** vs speculative **15.830 tok/s**, context32K baseline **13.768 tok/s** vs speculative **14.519 tok/s**. CPU VM measurements therefore noise/context-sensitive and cannot validate a speculative benefit; ни один result не является RX570 evidence. Width matrix находится в raw benchmark outputs.
- peak RSS target-only llama-cli: **11133779968 bytes**; DFlash2 CLI: **11679821824 bytes**.
- target recurrent rollback active: `n_rs_seq=1`, `rs_replay=true`; draft `n_rs_seq=0`. Поэтому отсутствие recurrent rollback support само по себе не объясняет exactness failure; MTP/DFlash control дополнительно указывает на общий verification path, а не на DFlash feature tap.

## Размерный факт

`target shard1` alone = **9,752,076,384 bytes**. Даже если PLE shard2 полностью удалить, уже почти весь 10GB budget исчерпан до draft/mmproj/runtime buffers. Routed expert payload в shard1 около **7,851,737,088 bytes**. PLE compression alone mathematically cannot reach <=10GB.

Coordinated PR49/PR50 evidence strengthens the negative result. Agent2 real packed expert frontier is **4,253,548,544 bytes** inside its byte budget, but downstream quality is unmeasured and integration requires variable-expert/router GGUF reindexing. Agent3/Agent4 measured controlled downstream PLE quality: quality-passing IQ4_NL table is **11,520,258,048 bytes** alone, while compact PVQ17 is catastrophic (**mean-domain KLD 0.376086**, worst **1.191137**). The theoretical same-architecture minimum using core+MTP-excluded ledger, packed experts, PVQ17, vision, Q4 draft and metadata is **9,983,320,160 bytes** — arithmetically below 10GB by only **16,679,840 bytes** before runtime overhead — but its measured quality intersection is empty. Therefore PLE-family compaction plus expert pruning in the current architecture is a measured dead end, not merely an integration gap.

## Compact codec implementation

- PLERC1/PLENC1 diagnostic converter/loader implemented and tested; bounded conversion from real GGUF IQ4_NL PLE rows succeeded.
- Full uniform PVQ17 conversion remains computationally expensive on this VM (measured pilot rate roughly 2.7k rows/s => roughly 16.7h for 160M rows before packing), but completing it is no longer a priority: PR50 measured downstream catastrophic quality, so the format is diagnostic-only.
- MQE1 converter implemented; real layer10 expert0/7 slices extracted from GGUF and encoded. 4-bit relative L2 vs already-quantized GGUF source is roughly 0.11–0.17 depending matrix/expert. Quality remains PR44/PR45 NO-GO.

## Что blocking release

1. Speculative greedy equivalence FAIL. Native MTP и DFlash2 diverge identically; direct probes measured serial-vs-batch logits max abs diff 2.22073746, 1/16 argmax flip, and batch-dependent serialized memory state. Repetition ngram control with real acceptance is exact, so exact speculative generation is possible in favorable high-margin cases, but DFlash2 exactness remains unresolved. Leading measured explanation — numerical batch sensitivity в target verification/recurrent scan, но shared rollback/state defect не исключён.
2. Coordinated PR49/PR50 evidence shows no quality-approved compressed experts or PLE; the only size-arithmetic <=10GB recipe uses PVQ17, which is measured catastrophic downstream.
3. Нет RX570 execution: kernel execution, VRAM/PCIe bandwidth, routed expert residency/cache и end-to-end accepted tok/s остаются blocked locally.
4. Vision inference есть только synthetic smoke test (real mmproj execution, correct colors/text on simple input), не quality benchmark.
5. Нет uniform 3-repeat matrix across all widths и diverse prompt set; width2 measurements exist at 2K/8K/32K, but they are CPU VM diagnostics only.

## Immediate next technical step

Следующий exactness control: direct actual-rejection rollback/replay test и/или batch-invariant verification kernels. Serialized layout уже разобран и numerical magnitudes measured; rollback-aware flush probe отделяет committed window от stale pending tail. Controls уже показывают: `-fa off` не исправляет width1 divergence; f32 KV удлиняет common prefix (163 chars vs 63), но не исправляет FAIL; ngram-simple с high-margin repetitive text и real acceptance exact PASS. Уже известно, что native MTP width1 и DFlash2 width1 дают token-identical divergent output, а serial-vs-batch logits/state differences measured, поэтому DFlash feature tap не является leading explanation. Не оптимизировать скорость до прохождения correctness control.
