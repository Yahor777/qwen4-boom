# Phase 2: cooperative expert compression и routing

## Routing frequency из imatrix

Standard imatrix counts покрывают все 2048 calibration tokens. Для каждого token выбираются 8 experts per layer, поэтому 16,384 routed slots на layer.

Aggregate across 40 layers:

| metric | значение |
|---|---:|
| normalized entropy mean | 0.7733 |
| normalized entropy range | 0.6183–0.8769 |
| unused experts in bounded sample, mean | 49.2 / 256 |
| top-32 expert coverage mean | 66.9% |
| top-64 expert coverage mean | 84.7% |

Counts для gate/up/down в каждом layer identical, как и ожидалось: один routing decision управляет всеми projection weights expert`а.

Пример layer 0:

- entropy 0.8769;
- unused 26/256;
- top-8 coverage 17.7%;
- top-32 coverage 46.3%;
- top-64 coverage 70.5%;
- top-128 coverage 92.5%.

Routing skew есть, но хвост substantial. Простое удаление редких experts на таком малом corpus нельзя считать сохранением качества: 2048 tokens недостаточно, чтобы доказать, что expert globally useless.

## Adjacent-token reuse

В captured first 512-token chunk mean same-layer overlap между соседними token positions составил 45.96% из 8 active slots. Это значит, что temporal locality существует и expert caching обязательно нужно моделировать; naive assumption “все experts каждый раз cold” слишком пессимистична.

## Trace-driven expert object cache

`experiments/expert_cache_simulation.py` рассматривает object `(layer, expert)` со всеми gate/up/down projection bytes. Exact compressed sizes взяты из IQ3_XXS GGUF. Mean object size 1.128 MiB, range 0.695–1.289 MiB; total routed objects 11.277 GiB.

Byte-weighted hit rates на первых 512 calibration tokens:

| cache capacity | LRU hit bytes | static frequency hit bytes | oracle loose upper bound |
|---|---:|---:|---:|
| 0.5 GiB | 0.478 | 0.340 | 0.698 |
| 1.0 GiB | 0.661 | 0.479 | 0.813 |
| 2.0 GiB | 0.805 | 0.661 | 0.899 |
| 4.0 GiB | 0.914 | 0.836 | 0.947 |

Oracle здесь является optimistic upper bound, не implementable algorithm; для variable-size objects использована average-size approximation, поэтому это именно loose bound.

## Следствие для cooperative compression

Cooperative compression/pruning должна решать две разные проблемы:

1. уменьшить total bytes routed experts;
2. уменьшить cold-miss bytes/token при ограниченной cache memory.

Frequency skew и temporal locality реальны, но недостаточны сами по себе. Даже optimistic oracle при 1 GiB оставляет около 19% compressed routed bytes misses. При average active routed traffic около 8/256 от 11.28–11.70 GiB это десятки MiB на token, что несовместимо со SSD 100 MB/s при 100 tokens/s.

## Неподтверждённые гипотезы

1. Низкоранговое cooperative factorization не подтверждено activation-aware experiments.
2. Простое merging по весовой близости не подтверждено Phase 1.
3. Pairwise co-routing lifts в 512-token sample statistically noisy; не используются как доказательство redundancy.
4. Frequency-only pruning не принимается без end-to-end quality evaluation.

## Вывод

Cooperative expert compression остаётся главным unresolved blocker. Именно routed experts, а не PLE, определяют невозможность/возможность ≤10 GB и 100 tokens/s. Дальнейшие исследования должны быть направлены на quality-aware expert quantization/pruning/merging, но cheap evidence пока не даёт подтверждённого пути к многократному уменьшению routed experts без риска качества.
