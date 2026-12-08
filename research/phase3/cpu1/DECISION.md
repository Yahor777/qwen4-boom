# Phase 3 / CPU1 — Decision

## Итоговое решение

**NO-GO для текущего post-hoc compression пути к 10 GB.**

**INCONCLUSIVE, но крайне узкая conditional possibility:** storage-only budget arithmetically сходится только если одновременно выполнены все условия:

1. main routed experts сжаты примерно до **1.0–1.12 bit/param** с сохранением качества;
2. PLE reduced примерно до **1 bit/dim** или заменён/удалён без catastrophic quality loss;
3. MTP исключён или тоже агрессивно сжат;
4. vision не входит в scope либо отдельно квантуется/переобучается;
5. container/scales/codebooks/alignment удержаны в пределах нескольких сотен MB;
6. text-only non-expert core остаётся не хуже текущего compressed размера.

Это не positive result: ни expert quality на 1 bit, ни PLE quality на 1 bit/dim, ни zero-PLE качество не доказаны.

## Главные числа

| сценарий | total | verdict |
|---|---:|---|
| original full BF16 checkpoint | 113.647 GB | 11.36× target |
| current IQ3_XXS + scalar2 PLE incl MTP | 20.978 GB | 2.10× target |
| current IQ3_XXS + scalar2 PLE excl MTP | 20.491 GB | 2.05× target |
| current IQ3_XXS + VQ4D4 PLE excl MTP | 17.611 GB | 1.76× target |
| route-conditioned GPTQ 1.747 bit + VQ PLE | 12.537 GB | storage не проходит и quality NO-GO |
| hypothetical 0.742 bit QMoE-like screen + VQ PLE | 8.490 GB | только arithmetic, quality unknown |
| perfect 1-bit experts + VQ PLE | 9.529 GB | barely fits, оба quality assumptions unproven |
| perfect 1-bit experts + scalar2 PLE | 12.409 GB | не проходит |
| current experts + zero PLE | 15.051 GB | не проходит даже если PLE бесплатен |
| perfect 1-bit experts + zero PLE | 6.969 GB | counterfactual architecture change |

## Почему предыдущие подходы не содержали спасительной arithmetic ошибки

1. Исходный safetensors overhead всего 198,656 bytes; container не является скрытым резервом.
2. GGUF overhead 11,006,752 bytes учитывается, но не меняет масштаб gap.
3. MTP inconsistency реальна, но MTP всего 486.8 MB compressed; это не решает 7–11 GB gap.
4. Vision exclusion реальна для full checkpoint и делает прежние text-only budgets optimistic, а не pessimistic.
5. Ни одна correction не отменяет central constraint: experts + PLE = 92.73% original payload.

## Что нового установлено Phase 3 CPU1

- lossless BF16 byte compression на samples ограничена примерно 1.45× даже optimistic split-byte-plane lzma; для 10 GB бесполезна;
- joint tensor coding даёт только около 0.4–1.35% additional saving;
- PLE rows не имеют duplicate/low-rank structure: 0 exact duplicates, rank90 covariance 109/128;
- PLE usage сильно long-tail, но rare rows domain-shifted и collectively significant;
- direct cross-layer row sharing unsupported: cosine около нуля, replacement error 1.39–1.50;
- embedding/lm_head tying unsupported: cosine 0.0117, scaled replacement error около 1.0;
- sparse residual arithmetic не сходится с target из-за bitmap/index/value overhead.

## Решение по экспериментам

### Не повторять без новой trained objective

- scalar quantization variants;
- cheap cross-expert/cross-layer weight sharing;
- permutation/reciprocal duplication search;
- matrix dictionary/centroid clustering;
- post-hoc ASIP/shared input projection;
- simplified route-conditioned GPTQ variants;
- generic lossless/joint entropy compression как главный путь.

### Разрешить как next high-value experiment

**PLE zero/frequency-tiered ablation** на broad-domain quality suite. Это дешёвый experiment с самым большим untested storage lever.

### Разрешить как expert-side last exact replication

**Exact published QMoE minimal experiment** по forensic protocol, если доступен GPU/activation budget. Он должен быть маленьким gate experiment, не full compression.

## Ответы на финальные вопросы

**Какой наиболее перспективный метод мы ещё НЕ проверяли?**

Usage-aware PLE surgery: frequency/domain-selective retention, zero-PLE ablation и compositional replacement rare ngram rows. Это не generic compression, а использование usage/importance heterogeneity самого PLE subsystem.

**Какой эксперимент имеет наибольшую вероятность приблизить нас к 10 GB?**

Zero-PLE / frequency-tiered PLE ablation с broad-domain quality measurement. Он проверяет возможность освободить 2.56–5.44 GB. Но для достижения 10 GB он недостаточен без expert side: exact QMoE или training-aware restructuring всё равно обязаны довести main experts примерно до 1 bit/param.

## Final gate

- **Production/original target:** NO-GO.
- **Storage-only research continuation:** conditional GO только для PLE ablation и маленького exact-QMoE gate.
- **Full compression run:** NO-GO до positive quality evidence в обоих компонентах.
