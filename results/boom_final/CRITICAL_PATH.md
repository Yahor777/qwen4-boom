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
- Devin2 overnight proof: даже идеальное entropy-perfect `1 bit/weight` кодирование всех 320 expert reads/token даёт **125.83 MB/token**, то есть **125.83x** strict SSD budget. Следовательно, ни один quantizer/codebook/weight representation не закрывает streaming-traffic gap; проблема в количестве читаемых параметров, а не только в их precision.
- Devin3 packed QSA joint ledger: persistent KV/indexer state одинаков для packed и dense; packed экономит transient compute memory, но не persistent state. Derived projection даёт порядка **1.76 GB** при `1x128K`, **17.6 GB** при `10x128K`, **14.1 GB** при `1M` только на state, до весов и vision.
- Собственный depth screen b65086: zero-training depth truncation catastrophically fails (`prefix32` PPL около 11973 против full fallback 3.9487; `prefix8` 105908; endblocks/depthspread хуже). Final affine/lowrank stitching overfits и не обобщается на heldout; shuffled control почти повторяет teacher-fit channel calibration.
- Devin4 block-sparse expert pilot: даже optimistic oracle оставляет 4.7-4.8 MB/output при impossible-perfect batch16 и разрушает local function на strict-relevant retention.
- Devin2 PLE redesign screen: frequency-pruned PLE falsified; train-hot rows покрывают только 46% validation ngrams, а paired damage приближается к полной ablation для natural language. Нельзя просто удалить 99.97% редких PLE rows и сохранить качество.
- Devin3 cache quantization audit: q8_0 K-only rollback-safe в synthetic probes и уменьшает measured populated memory, но deterministic production full-trunk control показывает material nonzero distribution change; это memory/quality tradeoff, а не near-lossless production lever, и strict memory wall он не закрывает.
- Координаторский small-MoE audit: pre-correction subset checkpoints недействительны из-за wrong shared-expert SwiGLU subtraction; correct reconstruction relL2 0.00665. Даже после correction operator distillation остаётся weak/overfit на layer10 (best validation relL2 около 0.62), поэтому это не quality-preserving route.
- Downstream sensitivity control: layer10 почти insensitive — полная ablation routed MoE меняет calibration PPL только 3.9487→4.1123, поэтому layer10 нельзя использовать как downstream validation fidelity. Более sensitive layers: 0/30/39/20.
- Cross-layer expert weights почти orthogonal (nearest cosine mean ~0.013 между слоями 10/20/30); zero-training universal shared expert bank не поддержан весовой структурой.
- Координаторский layer30 subset-MoE decisive screen: даже oracle exact-width256 subset с исходными expert weights имеет validation relL2 **0.771**; validation slot coverage train-frequency top64 всего **53.7%**; top64 overlap между distant training quarters падает до **28-43/64**. Student patches downstream хуже norm-matched teacher-direction scaling controls, поэтому static width256/top8 subset-MoE закрыт как quality-preserving route, а не просто недообучен.
- Dynamic expert locality — первый strict-scale traffic signal, но не решение: LRU64 width256/q4 top1 oracle projection даёт **0.777-0.814 MB/token** expert traffic, однако metadata-only top1 текущей модели catastrophic (PPL 2248 против 4.243), direct layer30 distilled top1 width256 остаётся на zero-output scale relL2 **1.003-1.012**, а cap64 cache занимает 2.013GB до nonexpert/context/vision и не решает 10 concurrent.
- Full-coverage reduced-width expert distillation тоже negative: width128 стартует с validation relL2 **0.701**, train падает до `0.459`, validation растёт до `0.765`; width256 стартует с validation relL2 **0.539**, после 100 steps train `0.485`, validation ухудшается до `0.645` и run остановлен как decisive negative. Это capacity/generalization limit, а не только missing expert coverage.
- Новый attention lead measured, но не candidate: production attention oracle действительно concentrated; metadata-only `indexer.top_k 2048->64` сохраняет hard needle retrieval при ctx8K/16K/32K, а `top_k=4` catastrophic control доказывает чувствительность теста к indexer path. При ctx32K top64 mean answer digit NLL **0.000427** против baseline **0.000701**, но оба значения saturated. Однако paired mixed-domain KLD top64 уже **0.126 mean** и top1 agreement только **89.2%**; dose response top128/256/512 снижает KLD лишь до **0.0796/0.0536/0.0385** при росте worst-case cold q8 attention traffic до **1.43/2.83/5.60 MB/token**. Поэтому это не quality-preserving fallback и не evidence на gate context.
- Exact QSA indexer scaling теперь quantified точнее: compact pooled scan при `1x128K` читает около **83.9 MiB f16 / 44.6 MiB q8 incl scales на output token** across 10 full-attention layers (`8.39/4.46 GB/s` при 100 tok/s) и требует около **33.6 GFLOP/s** даже без attention KV/experts/PLE. При 1M это `671 MiB f16` или `356.5 MiB q8 incl scales` на token (`67/35.7 GB/s`) и около `268 GFLOP/s`; flat exact indexer scan не закрывает strict 1M.
- Devin3 raw-indexer audit: completed-pool raw indexer rows не нужны append-only forward exactness; exact pooled-only ring opportunity может сократить indexer persistent state примерно `335 -> 87 MiB` на 128K, но это moderate multi-day refactor, edit/session-restore paths fail-closed/degraded, а dominant attention KV и expert/PLE traffic остаются.
- Top16 attention hard-negative dose point: hard needle digit NLL `0.192` против `0.000573` baseline; между top16 и top64 есть резкий measured quality cliff, поэтому снижение cold attention traffic намного ниже top64 выглядит дорогим по качеству ещё до gate-context scaling.
- Exact-indexer-vs-oracle alignment: exact flat indexer top16 pools+tail захватывает `50.7%` exact attention softmax mass против `71.9%` у per-head oracle top64, но корректный deployable shared-pool oracle64 даёт только `54.5%`; output cosine exact indexer `0.945` против shared oracle `0.9545`. Следовательно, indexer scoring уже близок к shared-selection ceiling, а главная потеря — структурная необходимость использовать одни и те же позиции для всех attention heads. Pure systems optimization не сделает top64 quality-preserving без architecture/retraining.
- Compressed indexer operator screens: q8 indexer keys почти lossless для retrieval (`0.995` exact-flat recall); one-level IVF имеет положительный recall/scan frontier (`0.961` recall при `0.178` scan, `0.981` при `0.215`), но two-level и multi-representative variants не улучшают его. PQ/PCA compression direct recall insufficient; PCA32 top64 candidate upper bound `95%`, требует exact/q8 rescore и downstream validation.
- Local-window hybrid operator control negative: последние 128 positions несут `38.7%` mean attention mass, но indexer top64+local64 хуже retrieval-only indexer top128 на comparable byte scale (`55.5%`/cosine `0.9617` vs `61.6%`/`0.9693`); naive local window не repair. Frontier sensitivity: top128 q4 logical attention traffic `754,560 B/token` близко к top64 q8 `728,960`, но top128 сохраняет больше mass/quality; q4 broad quality и cold-page layout остаются unproven.
- Low-rank post-RoPE KV negative: PCA rank128 even with train-only early-position basis gives late-position output relL2 `0.410` and attention KL `0.457`; rank64/32 worse. Simple linear low-rank KV compression is closed; q4/q8 quantization или retrained nonlinear/vector-coded compression remain the only plausible cache-compression forms.
- Cache compression audit correction: deterministic same-binary f16 control is exactly zero, so production cache KLD at ctx2048 is real measurement on that corpus, not stochastic noise. Paired 3-chunk followup strengthens the absolute effect: q8K/f16V mean KLD `0.02788`, q8KV `0.02836`, q5KV `0.03276`, all nonzero in every chunk. Cache-type ordering remains unproven, but q5 is not a validated improvement despite smaller bytes. Robust conclusion: cache quantization has material quality cost. Attention/indexer K precision is tied to one runtime `type_k`, and F32 recurrent state floor is ~`62.8 MiB`/sequence before weights/runtime.

## Единственное правдоподобное направление

Нужна **архитектурно-новая производная**, а не ещё один posthoc patch к 35B:

1. **Compact resident core**: примерно `<=2-3 GiB` весов, реально сканируемых на trunk pass; вероятно q3/q4 small dense или radically compressed recurrent/attention hybrid.
2. **Teacher-cold semantic memory**: большой compressed Qwen4 package может оставаться на SSD как knowledge/weight memory, но обращения к нему должны быть rare/amortized, в среднем заметно ниже `1 MB/accepted token`.
3. **Exact multi-token verification**: не для ускорения полного 35B trunk, а для amortization compact core; accepted draft tokens считаются только после verifier acceptance.
4. **Compressed long-context state**: recurrent/indexed/retrieval memory с measured quality vs BF16 teacher, not exact-KV relabelling.
5. **Small vision pathway**: mmproj/vision encoder должен входить в тот же memory/compute/SSD ledger.

Это направление не доказано. Оно является единственным классом решений, который не закрыт текущей арифметикой. Качество `3-8B`-scale student против `35B-A3B BF16` — главный открытый риск.

## Ближайшие measurable проверки

1. Не повторять representation-only compression, depth truncation, posthoc stitching, width-only pruning, block-sparse deletion или packed-QSA-as-memory-solution: для них уже есть measured/proof-grade negative evidence.
2. Собрать joint ledger одного fallback candidate на одной конфигурации, с раздельными prefill/decode, logical/physical bytes, RAM/VRAM/context/vision и accepted tokens only.
3. Использовать BF16 teacher controls Devin2 для честной quality matrix production fallback; reduced-forward caveat исправлен — текущий integration runtime исполняет trunk indexer/QSA/hc, absent/unexecuted только blk.40/MTP в fallback.
4. Замерять actual CUDA/CPU hybrid runtime fallback на этой VM как diagnostic, never as RX570 proof.
5. Если продолжать research после overnight, начинать только с compressed recurrent/retrieval state + compact resident functional core и teacher-logit distillation small blocks; это пока unvalidated, а не fallback.
