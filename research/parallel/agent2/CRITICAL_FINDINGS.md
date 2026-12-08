# Agent 2 — критические findings

## Critical errors

Не найдено ни одной ошибки, которая отменяет NO-GO или превращает его в GO.

## Найденные существенные проблемы

### 1. MTP/layer40 scope inconsistency

**Файлы/фрагменты:**

- `results/phase2/core_gguf_tensor_sizes.json`: `blk.40.ffn_*_exps.weight`;
- `results/phase2c/final_decision.json:101-108`;
- `experiments/expert_cache_simulation.py:20-31,34-40`;
- `experiments/phase2c_bandwidth_scalable.py:51`.

**Доказательство:**

- main experts layers 0–39: 12.108955648 GB;
- MTP layer40 experts: 0.452984832 GB;
- all routed expert bytes: 12.561940480 GB;
- reported denominator соответствует только main 32.212254720B params;
- consistent main+MTP denominator: 33.017561088B params;
- bandwidth stream использует только `range(40)`.

**Последствие:** effective bitness и bandwidth/storage accounting смешивают разные scopes. Ошибка мала, но нарушает exact accounting.

**Минимальное исправление:** явно выбрать scope `main-only`, `main+MTP`, `MTP optional` и отдельно публиковать все bytes/parameters/traffic для каждого. Если MTP используется, включить layer40 в routing/traffic traces; если нет — удалить его bytes из candidate budget.

### 2. KV/context memory не был quantitatively integrated

**Файлы/фрагменты:**

- `results/model_inventory.json`, `config.text_config`;
- `research/phase2c/RESULTS.md:151` — только qualitative упоминание;
- `research/parallel/agent2/forensic_metrics.json`, ключ `kv_cache_lower_bound_bf16`.

**Доказательство:** 10 full-attention layers × 2(K,V) × 2 KV heads × 256 head_dim × 2 bytes = 20,480 bytes/token. Это 2.62144 GB при 128K и 20.48 GB при 1M только для BF16 KV.

**Последствие:** предыдущий bandwidth/storage analysis недооценивает системную невозможность; RAM/VRAM envelope несовместим с exact current-architecture long context ещё до полного model residency.

**Минимальное исправление:** добавить KV/state table во все feasibility reports: exact BF16, quantized variants, distributed RAM/VRAM, per-request concurrency.

### 3. Bandwidth evidence — measured scenario, не universal bound

**Файлы/фрагменты:**

- `research/phase2c/BANDWIDTH_FINAL.md:5,22,59,77`;
- `experiments/phase2c_bandwidth_scalable.py:50-60`;
- `results/phase2c/final_decision.json:79-99`.

**Доказательство:** использованы только 512 teacher-forced WikiText tokens на compressed IQ3_XXS runtime, без MTP, без real autoregressive long-context traces и без true speculative acceptance/rollback.

**Последствие:** нельзя утверждать mathematical impossibility. Можно утверждать только, что все measured/optimistic scenarios далеки от цели.

**Минимальное исправление:** в формулировках всегда писать “measured/optimistic scenario evidence”, а не “proven lower bound”; собрать long autoregressive traces перед любым renewed claim.

### 4. Межэкспертная redundancy закрыта только для узкого класса методов

**Файлы/фрагменты:**

- `results/expert_structure.json`;
- `research/phase2/ACTIVATION_SPACE.md`;
- `research/phase2b/JOINT_COMPRESSION.md`.

**Доказательство:** negative evidence в основном относится к raw cosine, independent low-rank, width pruning и underdetermined coordinate refit. Cross-layer/permutation/nonlinear/vector-quant redundancy не исследованы систематически.

**Последствие:** нельзя утверждать отсутствие exploitable redundancy вообще.

**Минимальное исправление:** выполнить sketch/hash-based all-expert cross-layer redundancy audit.

## Minor accounting issues

1. `research/phase2/NGRAM_ANALYSIS.md:11`: PLE payload больше exact multiplication на 192 bytes.
2. `results/phase2c/final_decision.json:104` включает full GGUF file bytes, а budget arithmetic использует tensor bytes; разница 11,006,752 bytes metadata/alignment.
3. Safetensors serialized lower bound отличается от logical payload на 198,656 bytes headers; tokenizer/config/decoder overhead не включён.

## Confirmed facts

- Checkpoint logical payload: 113,646,523,896 bytes, no overlapping tensor ranges.
- Main routed experts: 32,212,254,720 params.
- MTP routed experts add 805,306,368 params.
- 100 tok/s at 100 MB/s requires <1 MB total SSD traffic per accepted token.
- Current measured/optimistic expert-only cache scenarios remain tens of MB/token.

## Final audit verdict

**NO-GO** для текущего пути; **INCONCLUSIVE** для universal impossibility; **BLOCKED** для complete-quality positive claim.
