# Phase 3 CPU-4 decision: embedding compression prior art

## Gate

**INCONCLUSIVE для достижения 10 GB через embedding compression.**
**GO только для трёх малых controlled experiments.**
**NO-GO для полной компрессии/production build сейчас.**

Причина: найдены действительно непроверенные в проекте принципы — compositional/dictionary coding, frequency-aware rare-row reconstruction, deterministic shared-table representations. Но ни один первичный источник не доказывает near-lossless сжатие frozen LLM-scale ngram embedding table до ≤1.19 bit/dim. Все projections ниже этого порога являются arithmetic scenarios, не validated compression.

## Hard blockers, которые нельзя игнорировать

1. **Embedding alone insufficient.** Current compressed experts + nonexpert = **15.0401152 GB** before PLE. Даже zero-byte PLE не достигает 10 GB.
2. **Strict PLE budget exists only under unproven expert assumption.** При perfect 1-bit experts budget = **19.014 B/row**. Perfect 1-bit expert quality само по себе не доказано.
3. **Scalar1 is the real baseline.** 18 B/row already fits arithmetic, но measured heldout PPL +3.64%. Новый метод должен быть лучше scalar1 при равных/меньших bytes, а не просто меньше BF16.
4. **RAM target favors compositional/shared storage.** Даже 2.56–2.88 GB compressed PLE не помещается в RAM ≤2 GiB вместе с runtime. Просто уменьшенные row encodings остаются streaming format; shared dictionaries potentially cacheable.
5. **Metadata matters.** Huffman/CCE-style methods могут проиграть из-за row-to-code/cluster mapping. Их headline compression нельзя считать файловым результатом без physical accounting.

## TOP-3 направления для следующих экспериментов

### 1. Usage-aware hybrid exact+sparse PLE surgery

**Type:** hybrid exact + reconstructed embeddings / rare-row compression.
**Priority reason:** самый прямой post-hoc метод; не требует full retraining для первого screen; напрямую проверяет локальную reconstructibility PLE rows.

Experiment protocol:

- exact fractions `f ∈ {0.1%, 1%, 10%}`;
- sparse coefficients `k ∈ {1,2,3}`;
- select exact/basis rows by frequency and usage, not only random frequency rank;
- fit nearest-neighbor locally linear coefficients on calibration rows;
- report weighted reconstruction error, unweighted tail error, heldout PPL, physical bytes including ids/coefficients/bitmap/alignment;
- compare exactly against scalar1 and scalar2 at equal bytes.

GO criterion for next stage: `f=1%,k≤3` beats scalar1 quality/bytes tradeoff or reaches near-scalar2 quality below 18 B/row.

### 2. Additive neural dictionary coding / DCCL-CARVQ hybrid

**Type:** compositional embeddings + neural dictionary coding + optional residual quantization.
**Priority reason:** strongest measured NLP evidence among compositional methods; tiny dictionaries are cacheable; arithmetic fits strict budget.

Experiment protocol:

- train post-hoc dictionaries/assignments on frozen PLE rows;
- grid: `(M,K) ∈ {(16,512),(16,1024),(8,1024),(8,256)}`;
- use frequency/usage-weighted reconstruction objective plus tail-row worst-case reporting;
- optional arm A: group-wise RVQ L=1/h=8/k=4/g=1024 without corrective adaptor;
- optional arm B: reduced-width CARVQ-style neural decoder `m ∈ {1,2,4}` with fp16 per-row coefficients;
- compare reconstruction error and end-to-end PPL against scalar1 at same bytes.

GO criterion: materially better PPL than scalar1 at ≤18 B/row, or equal PPL at substantially fewer bytes with acceptable lookup cost.

### 3. Deterministic frequency-adaptive multi-hash shared-table representation

**Type:** hash-based compositional/adaptive embedding storage.
**Priority reason:** highest breakthrough potential because representation can become small enough for RAM/cache; deterministic hashes avoid metadata that kills Huffman/CCE.

Experiment protocol:

- shared table budgets `{1.0,1.5,2.5 GB}` equivalent;
- `num_hashes ∈ {4,8,10}`;
- deterministic hash assignment only; no per-row index storage;
- optimize shared table post-hoc against weighted reconstruction error;
- measure collision-induced irreducible error, lookup cost, cache behavior, heldout PPL;
- compare against Direction 2 at same artifact bytes.

GO criterion: collision error does not dominate and quality/bytes tradeoff beats scalar1/DCCL; otherwise classify as train-time-only method.

## Methods explicitly not selected

- **Scalar/PQ refinements alone:** already represented by failed/partial project screens; frequency-aware PQ remains a backup, not a breakthrough.
- **Vanilla CARVQ with m=16 corrective adaptor:** exact PLE arithmetic is 32.003 B/row, above budget; reduced-width `m=2–4` is only an unvalidated learned-reconstruction hypothesis.
- **HuffmanEmbed direct replication:** public implementation uses huge `int64` mapping tensors; metadata unresolved.
- **CCE direct replication:** training-time recommender method; cluster/index mapping not free.
- **LightToken:** interesting but compression accounting and official reproducibility are insufficiently transparent.
- **Tensor/TT replacement:** measured acceptable compression is far too low and reconstruction cost multiplies by 16 PLE rows/token.
- **ReALLM/full neural decompression:** violates random-access/resident-memory requirements unless redesigned row-wise.

## Final answer to the strategic question

Самый перспективный **недоказанный breakthrough** — переход от independent row quantization к **shared compositional representation**: neural dictionaries или deterministic multi-hash tables. Самый вероятный **near-term experiment** — usage-aware hybrid exact+sparse reconstruction, потому что его можно проверить post-hoc без обучения большой модели.

Но ни один embedding experiment не должен начинаться как полная компрессия. Сначала нужен small controlled screen: reconstruction error + heldout PPL + exact physical byte accounting. Если он не побеждает scalar1 at equal bytes, embedding direction закрывается без дальнейших затрат.
