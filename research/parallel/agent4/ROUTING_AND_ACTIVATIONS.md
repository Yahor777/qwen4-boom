# Agent 4: routing и activation samples

## Собранные данные

Существовавшие activation dumps не скачивались заново:

- `/home/ubuntu/data/qwen4_activation_dump`: 512 rows per tensor, английский WikiText-style corpus;
- `/home/ubuntu/data/qwen4_activation_dump_2048`: 2048 rows per tensor, английский WikiText-style corpus.

Новый diverse routing run:

- corpus: `results/parallel/agent4/data/diverse_routing_corpus.txt`;
- total tokens without special tokens: **7,779**;
- processed routing rows: **7,680 per layer**; final partial 99-token chunk не обработан `llama-imatrix`;
- domains: English, Russian, Python code, math, JSON/tool-like text;
- per domain: calibration около 1024 tokens + heldout около 512 tokens;
- markers найдены точно в token stream; positional domain mapping exact для marker positions, но boundary/reset effects внутри 512-token chunks остаются;
- это teacher-forced routing traces, не autoregressive generation.

Raw metrics: `results/parallel/agent4/routing_analysis.json`.

## Основные routing observations

### Layer 0

- normalized entropy по domain/split: примерно **0.805–0.929** от максимума uniform-over-256.
- active experts за небольшие samples: около **167–239** из 256.
- top-32 coverage: **0.348–0.610**.
- JSON/tool routing более концентрирован: experts 114/179/194/196; top32 coverage calibration 0.575.
- Math routing шире: entropy около 0.90–0.919, top32 coverage только 0.386–0.427.
- Python calibration имеет своё concentration profile (35/100/146), но Python heldout на позднем слое частично использует experts, похожие на math profile.

### Layer 10

- entropy ниже: примерно **0.755–0.845**.
- top32 coverage выше: обычно **0.57–0.72**.
- JSON/tool особенно концентрирован: experts 12/109/34/58, calibration top32 coverage 0.700.
- Math calibration концентрируется на 84/234/26/63; heldout ещё сильнее концентрирован (top32 0.723).
- Это самый promising слой для domain-conditioned expert grouping среди протестированных 0/10/39, но только по routing frequency, не по function equivalence.

### Layer 39

- entropy примерно **0.796–0.906**.
- top32 coverage **0.397–0.648**.
- Code/Russian calibration используют 175/61/52/255, а math — 11/143/254/243.
- JSON/tool концентрируется на 45/124/138/204.
- Layer 39 показывает заметную domain separation в frequencies, но это ещё не evidence of reusable shared functions.

## Cross-domain implication

Routing **не uniform random**. Часто 12.5% experts (32/256) покрывают 50–70% выборов в domain-specific samples. Однако даже в лучших случаях это далеко от small static expert cache: остаток распределён по десяткам experts, а active set сильно зависит от domain и layer.

## Activation limitations

1. Real activation vectors с input hidden states есть только для English WikiText-style corpus, до 2048 rows per tensor.
2. Instrumentation сохраняет только slot `idx == 0`, то есть первый routed input vector на token, а не все 8 expert slots.
3. Diverse run намеренно собрал routing IDs без больших activation dumps (`QWEN_ACT_MAX_PER_TENSOR=0`), чтобы уложиться в disk/budget.
4. Поэтому cross-expert functional analysis ниже — real activation evidence, но **English-only**, а не multi-domain functional evidence.
5. Corpora взяты из уже существующих local phase2/phase2b datasets; новые большие datasets не скачивались.
