# Phase 9 — Shared Activation Subspaces and Nonlinear Expert Reconstruction: DECISION

## Вердикт

**NO-GO для shared input-subspace архитектуры экспертов; Experiment 2 остановлен по заранее зафиксированному STOP-gate; GPU handoff не обоснован.**

Измеренное новое свойство Qwen4: нелинейные функции routed experts критически зависят от высокоразмерного «хвоста» входных активаций. Ковариация входов имеет низкий effective rank (5–38), но 90% энергии требует rank 492–848, а 99% — rank 1408–1729 из 2048. Главное: даже oracle-проекция на rank, максимально допустимый бюджетом (r=1488, возможен только при 1-bit/1-bit весах), даёт validation mean relative L2 **0.327** и p90 **0.445** для high-frequency/multilingual experts — в 6.5 раз выше порога 0.05/0.10, **до всякой квантизации**. На рангах, совместимых с 2-bit весами (r≤306–578 conservative), ошибка 0.61–0.74.

## Точный rate budget (conservative, с FP32 row scales, до прочей metadata)

| b_gate/up | b_down | max rank conservative |
|---:|---:|---:|
| 2 | 2 | 306 |
| 2 | 1 | 788 |
| 1 | 2 | 578 |
| 1 | 1 | 1488 |
| 3 | 1 | 535 |

3-bit down matrix одна превышает бюджет при любом rank (max=0). Полная таблица: `results/phase9/expert_subspaces/ASYMMETRIC_RATE_BUDGET.csv`.

## Ключевые измерения (canonical run, 768 slots cap, contamination-safe splits)

Unquantized joint gate/up projection oracle, raw PCA basis, relative L2 (mean/p90), high+multilingual experts:

| rank | calibration | validation | test |
|---:|---:|---:|---:|
| 352 | 0.549/0.694 | 0.697/0.847 | 0.698/0.851 |
| 578 | 0.425/0.544 | 0.612/0.771 | 0.612/0.772 |
| 833 | 0.322/0.413 | 0.531/0.686 | 0.529/0.686 |
| 1024 | 0.260/0.335 | 0.473/0.623 | 0.471/0.621 |
| 1488 | 0.142/0.184 | 0.327/0.445 | 0.327/0.446 |
| 1536 | 0.132/0.170 | 0.310/0.424 | 0.311/0.427 |

1. **Generalization gap calibration→validation 2.3x** (0.142→0.327 на r1488): fixed shared basis подогнан под ковариацию calibration, и даже in-distribution heldout документы переносятся плохо. Validation≈test, то есть val→test перенос стабилен, но сам fixed subspace не переносится между документами.
2. **Rowwise input reconstruction test loss**: 55.4% при r352, 26.7% при r1488 — несмотря на ~2% глобальной tail energy ковариации. PCA-энергия скрывает per-row/per-document распределение информации: глобально малая энергия хвоста не означает малую функциональную ошибку.
3. **Сравнение базисов на r1488 validation**: raw PCA 0.355, router-weighted PCA 0.355 (контроль подтвердил алгебраическое тождество — renormalized top8 weights суммируются в 1), functional-weighted 0.352, random orthogonal 0.630. PCA — оптимальный линейный выбор; проигрыш не в выборе базиса, а в самой линейной низкоранговой модели.
4. **Локализация ошибки**: gate linear error 0.216, up 0.253, sign flips только 6.6%, но nonlinear intermediate error 0.346 — ошибка амплифицируется произведением SiLU(g)⊙u, а не знаками. Ошибка внесена именно удалением входной информации, а не поздней квантизацией (квантизации здесь нет вообще).
5. **Routed mixture**: full-top8 exact probe (layer 10, 8 rows/split, 51 unique expert — tiny probe): чистая cancellation measure ||Σp·rₑ||/Σp·||rₑ|| = 0.40–0.44 на validation/test. Ошибки частично гасятся при агрегации, но не сильнее независимых случайных направлений (1/√8≈0.35 для 8 равных независимых ошибок) — систематической компенсации нет, а остающийся mixture error 0.32–0.39 всё равно catastrophic. Старая нормализованная ratio 0.93–1.03 была confounded разными reference norms и заменена после review.
6. **Residual structure**: rank90 остатков ~73–80 output dims — умеренная концентрация, но остатки **не предсказуемы из сохранённого runtime input**: shared mean bias даёт 0.3545→0.3540 (0.1%), а low-rank linear corrections из x ухудшают heldout до 0.357–0.419. Это согласуется с тем, что остаток — функция отброшенных входных направлений, которых нет в z=Bx.
7. **Optimized low-bit controls standalone** (без input bottleneck, только квантизация весов, activation-weighted, calibration-only fitting): лучший — shared4 Lloyd codebooks — validation mean **0.570** при ~2.0 bpw; все 1-bit sign варианты 0.84–0.85. Даже идеальное входное представление не спасает ≤2 bpw weight coding.

## Решающее математическое ограничение

Экспертные нелинейные функции используют высокоразмерную входную информацию, которая (а) не является low-rank в линейном смысле при сколь-нибудь приемлемой точности, (б) смещается от документа к документу (generalization gap fixed basis), и (в) непредсказуемо влияет на выход через отброшенные компоненты. Любой input bottleneck z=Bx бюджетно-допустимого rank удаляет функционально критическую информацию до квантизации. Независимо, сама по себе квантизация весов при 1–2 bpw катастрофична (0.57+), а бюджет 0.91 bpw требует ещё меньше. Два ограничения компаундируются: единственный rank, совместимый с 1-bit/1-bit (r1488), уже даёт 0.327 без квантизации, а 1-bit квантизация добавляет ~0.84 standalone ошибки.

Experiment 2 (Hessian-weighted TriS-style refit) не запускался по STOP-gate PLAN.md: unquantized shared representation уже разрушает функции при всех физически допустимых ranks; уточнение метрики не может исправить информационную потерю входа.

## Что не сделано / ограничения evidence

- Activations — surrogate capture локальной GGUF research-модели, не full-BF16 teacher (наследуется от Phase 8). Positive certification в любом случае была бы BLOCKED.
- Подмножество 15–16 experts из 4 слоёв; full-MoE coverage BLOCKED. Low/medium experts имеют малые validation sample counts (1–39 rows) — их показатели не использовались для вердикта.
- Full-top8 mixture probe — exact на 8 rows/split, но не репрезентативен по покрытию; shared expert не включён.
- Строгая независимость samples ограничена: rows внутри chunk каузально зависимы; splits индивидуально назначены по целым chunks и документам, но positive certification остаётся BLOCKED.
- Shared4 Lloyd codebooks unweighted (не activation-weighted Lloyd) — описано как upper bound для shared-codebook семейства.
- RTAQ-style selective upgrade: при бюджете возможно обновление только 0.076% экспертов до 4bpw — безgeneration evidence не применимо; измерено аналитически и подтверждает арифметику координатора (251.6 MB за 2%).

## Следующая materially different гипотеза

Провал линейного fixed subspace при сохранении функциональной важности хвоста указывает направление: **input-dependent nonlinear/sparse coding активаций вместо fixed linear subspace**. Если важные входные направления меняются от токена к токену (что согласуется с document-shift gap и непредсказуемостью остатков из z), то per-token sparse representation в фиксированном словаре может сохранять хвостовые компоненты при малом среднем бюджете. Phase 10 должен измерить: (1) sparse reconstruction error активаций при k активных коэффициентах, бюджетно эквивалентных r·2048; (2) oracle quality gated экспертов на sparse-recovered input; (3) является ли activation sparsity реальным свойством Qwen4 hidden states, или вход действительно dense high-rank — тогда весь класс input-compression архитектур закрыт, и остаётся только cross-expert/cross-layer структурная редукция или дистилляция.

## Воспроизведение

См. `research/phase9/expert_subspaces/REPRODUCE.md`. Canonical audit: `results/phase9/expert_subspaces/DATA_AUDIT.json` (runtime ~199 с, peak RSS 3.12 GB, CPU-only, GPU не использовался, полный checkpoint не скачивался).
