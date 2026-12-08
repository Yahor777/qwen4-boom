# Quality comparison: output-aware g² weighting

## Основная таблица

`Mean mixture` — mean relative L2 error после одновременной замены всех eligible experts. `Max p99` — худший p99 среди layers 10/39. `Expert error` — mean relative L2 error individual active expert output. Physical bits включают packed payload, scales/zeros и metadata research container.

| Config | Mean mixture | Max p99 | Expert error | Bits/param |
|---|---:|---:|---:|---:|
| `rtn_ternary_g128` | 83.42% | 122.66% | 118.57% | 1.320–1.542 |
| `rtn_ternary_g64` | 79.26% | 114.64% | 112.17% | 1.731–1.909 |
| `rtn_2bit_g128` | 60.01% | 90.51% | 86.11% | 1.885–2.076 |
| `rtn_2bit_g64` | 52.84% | 81.31% | 75.93% | 2.284–2.390 |
| `qmoe_unweighted_ternary_g128` | 74.55% | 132.59% | 109.37% | 1.381–1.542 |
| `qmoe_unweighted_ternary_g64` | 68.19% | 122.58% | 99.72% | 1.775–1.893 |
| `qmoe_unweighted_2bit_g128` | 49.54% | 86.09% | 72.44% | 1.926–2.069 |
| `qmoe_unweighted_2bit_g64` | 43.56% | 76.22% | 63.60% | 2.311–2.391 |
| `g2_weighted_ternary_g128` | **73.10%** | **131.00%** | **107.38%** | **1.377–1.541** |
| `g2_weighted_ternary_g64` | **66.85%** | **120.16%** | **97.99%** | **1.773–1.893** |
| `g2_weighted_2bit_g128` | **48.90%** | **84.60%** | **71.66%** | **1.925–2.068** |
| `g2_weighted_2bit_g64` | **42.96%** | **74.89%** | **62.93%** | **2.310–2.391** |

Все конфигурации катастрофически не проходят gate `mean ≤5% и p99 ≤10%`. Даже лучший результат — mean **42.96%**, p99 **74.89%**.

## Эффект g² weighting при том же размере

Парное сравнение `g2_weighted` против `qmoe_unweighted` на одних и тех же 191 eligible experts:

| Bits / group | Mean mixture relative improvement | Max p99 relative improvement | Mean expert-error relative improvement | Experts improved |
|---|---:|---:|---:|---:|
| ternary / 128 | 1.94% | 1.19% | 1.82% | 81.7% |
| ternary / 64 | 1.96% | 1.97% | 1.74% | 86.4% |
| 2-bit / 128 | 1.29% | 1.72% | 1.08% | 70.2% |
| 2-bit / 64 | 1.37% | 1.75% | 1.05% | 79.1% |

Интерпретация: эффект статистически устойчив по expert-level pairing, но мал по величине. Это не то существенное улучшение, которое могло бы приблизить кандидат к quality gate. При почти одинаковом physical size g² weighting немного помогает, но не меняет NO-GO решение.

## Влияние bit width и group size

- 2-bit предсказуемо лучше ternary, но занимает около 1.93–2.39 bits/param вместо 1.38–1.89.
- Group size 64 лучше group size 128 по качеству, но дороже из-за большего числа scales/zeros.
- Даже лучший 2-bit/group64 кандидат не приближается к 5%/10% gate.

## Damping sensitivity

Limited sensitivity на шести representative experts, ternary/group128:

| Method | Mean expert error, damping 0.1 | Mean expert error, damping 0.01 |
|---|---:|---:|
| `qmoe_unweighted` | 109.48% | 162.16% |
| `g2_weighted` | 107.69% | 156.58% |

Damping 0.01 был хуже damping 0.1 для всех шести проверенных experts. Поэтому основной результат нельзя объяснить слишком большим damping; official default 0.1 здесь лучше.

## Domain breakdown лучшего кандидата

`g2_weighted_2bit_g64`, mean mixture error по доменам:

| Layer | English | Russian | Python | Math | JSON/tool |
|---:|---:|---:|---:|---:|---:|
| 10 | 50.6% | 47.0% | 50.8% | 54.2% | 31.9% |
| 39 | 47.3% | 38.7% | 40.3% | 41.2% | 21.2% |

Деградация широкая и не ограничена одним доменом.

## Teacher KL / NLL / downstream heldout

Не измерялись. Причина не в скрытии результата: кандидат уже провалил обязательный function-space gate на порядок величины. Честный teacher KL/NLL требует end-to-end integration quantized experts в runtime; создание такого integration после STOP было бы неоправданным усложнением и вышло бы за bounded pilot.

## Storage и decode overhead

Research container включал:

- 2-bit packed integer payload;
- fp16 scale и zero per row/group;
- independent zlib compressed 4-row blocks;
- 12 bytes block-table entry per block;
- 128 bytes container metadata per matrix.

Средний Python zlib decode time без bit unpacking и kernel execution:

- ternary: около **7.6–7.9 ms per expert**;
- 2-bit: около **8.2–8.4 ms per expert**.

Это не production decode cost и не RX570/Vulkan evidence.

## Итог качества

Output-aware g² weighting даёт небольшое consistent improvement при практически том же physical size, но абсолютное качество остаётся катастрофически плохим. Ответ на главный вопрос: **нет, в tested form output-aware quantization не даёт существенного улучшения качества, достаточного для продолжения compression direction**.
