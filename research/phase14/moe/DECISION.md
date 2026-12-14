# PHASE 14 — MoE compression decision (in-progress, MEASURED where marked)

## 1. LAMQ decode: формат взломан и валидирован (MEASURED)

LookAtMyQuant 0.7.0 (MIT) — эксперты кодируются row-trellis restricted codes (rtr2/rtr3, QTIP-класс):
12-битные состояния bitshift-решётки, fp16 scales на строку, randomized Hadamard rotation входа
(Sylvester × diag(signs), n=2048/512 — степени двойки, Paley-фактор не нужен).

Реализован CPU-декодер `experiments/phase14/lamq_decode/decode.py` (~150 строк numpy).
Валидация против оригинальных BF16 весов upstream (слой 10): cosine **0.951/0.987** (rtr2/rtr3 gate),
**0.956/0.989** (down). Конвенции установлены эмпирически: fused gu = [gate;up] по строкам,
dn signs bitpacked little-endian, бит 1 = +1.

Раскладка слоя 10 в 11.8GB tier: **192 эксперта rtr2 + 64 rtr3**, все 256 сохранены, per-expert
смешанная точность по KL-бюджету компилятора. Точные байты экспертов слоя 10: **228 083 712**
(vs GSQ-RCO IQ2_S k256 ~270MB).

## 2. Byte-equal функциональное сравнение, слой 10 (MEASURED, canonical capture, contamination-safe splits)

| build | bytes/слой | val relL2 | test relL2 |
|---|---:|---:|---:|
| LAMQ rtr2/3 all-256 | 228.1MB | **0.2829** | 0.2735 |
| GSQ-RCO IQ2_S k224 prune | 236.7MB | 0.2532 | 0.2534 |
| GSQ-RCO IQ2_S k192 prune | 202.9MB | 0.2662 | 0.2648 |
| GSQ-RCO IQ2_S k256 | ~270MB | 0.247 | — |

Вывод по локальной метрике: при равных байтах GSQ+prune точнее LAMQ по mixture relL2 на слое 10.
НО: (а) LAMQ сохраняет все 256 экспертов — routing coverage и редкие домены не тронуты, pruning
их необратимо удаляет (Phase 12: math/python теряют 30-40% routing mass при k224-192);
(б) incoherence-rotation делает ошибку псевдослучайной — downstream она частично гасится
(прецедент GSQ: local 0.247 ≈ downstream near-perfect; publisher macro для LAMQ 11.8GB 83.50%
vs 85.28% BF16 — UNREPRODUCED). Локальный relL2 НЕ является корректной метрикой сравнения
семейств кодирования; нужен downstream KLD (GPU_TASKS, Agent4).

## 3. Стратегический вывод для компакт-трека

LAMQ — единственная известная реализация, дающая near-parity при ~11.8GB total backbone.
Её rtr-кодирование экспертов воспроизводимо на CPU (декодер готов; encoder — Viterbi + Lloyd/EMA
trellis fit + RHT, в компиляторе MIT). Даже если ≤10GB с полной PLE-таблицей недостижимо,
rtr-кодирование — сильнейший известный encoding для экспертов, и публичные веса LAMQ —
сильнейший готовый baseline для Track R. Лицензия компилятора MIT; веса — производные Qwen
(Apache-2.0 upstream license модели — проверить карточку).

## 4. Handoff статус кандидата Phase 13

`results/phase14/moe/MOE_READY_MANIFEST.json` — полный sha256 всех 120 packed тензоров
(4 253 548 544 bytes, 40 слоёв, non-uniform k96/k128, byte-exact zero-copy из production GGUF),
routing semantics, builder provenance. Selection stride на 36 слоях остаётся UNVERIFIED —
замена требует captures всех слоёв (CAPTURE_SCHEMA.md передан Agent4).

## Не сделано (честно)

- Downstream KLD сравнение LAMQ vs GSQ+prune — BLOCKED на GPU/Agent4.
- Data-driven selection всех 40 слоёв — BLOCKED на captures.
- Энкодер rtr на CPU не портирован (только декодер); encoder требует trellis fit tables (в репо luts готовые).
- Остальные слои LAMQ не декодированы (слой 10 — репрезентативный pilot).
