# Phase 13 DECISION — структурная компрессия MoE (Agent 2)

Статус: MEASURED на canonical captures слоёв 0/10/20/39 + exact handoff fp32 layer10,
CPU-only, document/chunk-safe splits. validation не использовался для selection/tuning,
test-only строки помечены. Отчёт после исправлений ревью.

## Главный measured результат фазы: byte-equal frontier квантизация × pruning

Бюджет экспертов 4 269 091 232 bytes ≈ 106.7MB/слой ≈ 1.06bpw при k256.
**Pruning с лучшей доступной квантизацией доминирует глубокую квантизацию при равных байтах**
(layer 10, validation relL2, MEASURED):

| config | effective bpw | bytes/слой | val relL2 |
|---|---:|---:|---:|
| production GSQ k256 (вне бюджета) | 2.75 | 270MB | 0.247 |
| production GSQ k128 prune | 1.38 | 135MB | **0.342** |
| naive-imatrix IQ2_S k128 | 1.28 | 129MB | 0.4215 |
| naive-imatrix IQ2_S k96 | 0.96 | 97MB | 0.4846 |
| naive-imatrix IQ2_XXS k128 | 1.03 | 104MB | 0.5199 |
| naive-imatrix IQ1_M k192 | 1.31 | 132MB | 0.5966 |
| naive-imatrix IQ1_M k160 | 1.09 | 110MB | 0.6148 |
| naive-imatrix IQ1_S k256 | 1.56 | 158MB | 0.6422 |

Выводы frontier:
1. Ни один config внутри бюджета не достигает даже local 0.34 — downstream деградация
   неизбежна; величина требует Agent4 KLD/PPL. Локальный quant-only floor production 0.247.
2. Квантизация ниже ~2.5bpw стоит качества больше, чем pruning половины экспертов:
   падение 2.56→2.06bpw при k256 стоит +0.12 ошибки; pruning 256→128 при том же типе +0.09
   за половину байтов.
3. Разрыв naive-imatrix vs production GSQ (0.42 vs 0.34 при k128) — цена оптимизации
   кодирования. AQLM/imatrix-aware encoding (GPU job specced) — единственный оставшийся
   рычаг сжатия frontier без новой структурной идеи.

## Семейство B (cluster base + delta): ЗАКРЫТО measured ceiling

experts на 98.3-98.4% уникальны во всех трёх проекциях (residual energy ratio 0.983-0.984);
inter-expert residual cosine max 0.02; rank-64 delta покрывает лишь 30% остатка.
Общей структуры нет — кластеризация бессмысленна независимо от метода. Шестое независимое
подтверждение функциональной нередундантности экспертов Qwen4 (после фаз 5/8/9/10/11).

## Non-uniform allocation: measured преимущество

Greedy marginal solver по exact byte ledger (после исправления исключения MTP blk.40,
который ошибочно потреблял 453MB бюджета): при 4.269GB неравномерная аллокация даёт
proxy-error 4.53 против uniform k96 5.70 (-20%). Per-layer k: смесь 96/128,
чувствительные слои (proxy по RCO bpw) получают 128. Ограничение: кривые измерены
только для 4/40 слоёв, остальные — PROJECTED по ближайшему RCO-proxy.

## Recovery: NO-GO подтверждён независимо и сильнее

Full-rank ridge x→delta на exact PR47 handoff fp32 (3584 rows): validation всегда хуже
no-recovery baseline (norm-ratio: лучшее 1.31 против 1.18; слабая регуляризация → до 90x
хуже). Больше calibration данных → сильнее запоминание, не перенос. Согласуется с
PR44 (EWU) и PR47 (rank16 adapters). Recovery при доступном масштабе данных закрыт;
learning-curve тест на 128k-2M токенов — GPU_TASKS, но пилот даёт adverse slope.

## Frontier robustness: layer 20 (MEASURED)

Наиболее prune-чувствительный слой 20 подтверждает ordering слоя 10:
naive IQ2_S k128 (0.443) < IQ2_S k96 (0.494) < IQ2_XXS k128 (0.556) —
тип квантизации важнее числа экспертов и здесь. Разрыв naive vs production GSQ
layer-dependent: layer20 quant-only 0.367 naive против 0.174 production
(больше, чем на layer10) — цена optimized encoding недооценивается по одному слою.

## Per-projection sensitivity (MEASURED, layer 10)

down@IQ2_XXS+gate/up@IQ2_S: 0.393; обратный mix: 0.395 — sensitivity почти симметрична
между проекциями при naive quantization. Предпочтение RCO отдавать down больше бит
функционально не подтверждается на этом слое при naive encoding; optimized encoding
может менять картину.

## Лицензии семейства C

QTIP — GPL-3.0: интеграция в распространяемый пакет модели проблематична, не использовать
без решения пользователя. AQLM — Apache-2.0: пригоден, требует GPU calibration (specced).
ggml production-path quantization с real activation imatrix воспроизведена локально —
encoder/decoder в experiments/phase13/quant_lowbit.

## Физические артефакты

- Полный 40-слойный packed frontier кандидат: /tmp/p13/packed_frontier (~4.25GB experts),
  zero-copy из production GSQ-RCO IQ2_S, per-layer k по LAYER_ALLOCATION.
  Selection: measured influence для слоёв 0/10/20/39; uniform-stride UNVERIFIED для
  остальных 36 (нужны captures — в GPU_TASKS). Packer воспроизводим:
  experiments/phase13/pack_frontier.py. Не коммичено в git (бинарный размер).
- Byte ledger exact: PACKED_MANIFEST.json per-tensor.

## Честный итог для цели ≤10GB

Лучший реально упакованный кандидат внутри бюджета несёт local error 0.34-0.42 против
floor 0.25 — интеллект оригинала в пределах 10GB НЕ сохраняется ни одним из проверенных
семейств. Оставшиеся незакрытые рычаги: (1) AQLM-class optimized encoding (закрывает
часть разрыва 0.42→0.34, GPU job); (2) downstream измерение реальной цены pruning —
возможно local metric переоценивает ущерб (сюрприз как с GSQ 0.24→95-100% recovery);
(3) неравномерная аллокация по captures всех 40 слоёв.

## Domain retention при pruning (MEASURED, layer 10, influence selection)

| k | worst-domain routing mass | mean |
|---:|---|---:|
| 224 | math 0.997 | 0.998 |
| 192 | polish 0.983 | 0.986 |
| 160 | math 0.957 | 0.964 |
| 128 | math 0.907 | 0.920 |
| 96 | python 0.803 | 0.838 |

k128 сохраняет >90% routing mass даже худших доменов (math/python/russian); k96 теряет
16-20% — дополнительный аргумент за k128-heavy аллокацию в чувствительных слоях.
Частота-only pruning удалял бы редких экспертов сильнее — influence selection защищает
домены лучше, хотя явная domain-aware защита (phase12) при k160+ дополнительного выигрыша
не давала.

## Capture-free selection proxy validation (MEASURED)

Проверены capture-free прокси для selection на 36 слоях без captures. Overlap с measured
influence selection (слои 0/10/20/39): weight-norm proxy 0.34-0.55, uniform-stride 0.31-0.54
(k96/k128). **Ни один capture-free прокси неадекватен** — captures всех 40 слоёв объективно
необходимы для качественного pruning (в GPU_TASKS). Текущий packed кандидат использует
stride для unmeasured слоёв как детерминированный placeholder: физически валиден,
качественные претензии ограничены слоями 0/10/20/39.
