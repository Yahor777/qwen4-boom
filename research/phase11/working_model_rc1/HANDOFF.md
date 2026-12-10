# HANDOFF для Agent1 и Agent4

## Candidate и baseline

**Best local candidate:** `uniform_pvq17_direct_pvqc1` из `PLE_CANDIDATE.json`.
**Baseline для сравнения:** optimized Scalar1/B2 из Phase10 и equal-byte random/control rows из `PLE_PARETO.csv`; не заменять baseline адаптивным small13.

Candidate не quality-approved. Передавать его Agent1/4 только как лучший engineering/local candidate для falsification.

## Artifacts

- bounded packed artifact: `PLE_RC1_BOUNDED_SPARSE.bin`, SHA256 `118f18e1bdb41c1fabb9d0393b90b12be09a822d90484dbdc49dc8f406513dab`;
- exact test vectors: `PLE_RC1_TEST_VECTORS.npz`, SHA256 `f2d32d5033622f43a9bbd0a94f84939321b1d3e3d95d1a35722386320abc91c2`;
- BF16 codebooks: `PLE_RC1_CODEBOOKS_BF16.npz`, SHA256 `03f89347ce8975e8c8afdeaab649824681d4816609855fa1771d5646da47d3d3`;
- format spec: `FORMAT_SPEC.md`;
- encoder: `experiments/phase11/working_model_rc1/streaming_encoder.py`;
- builder: `experiments/phase11/working_model_rc1/streaming_builder.py`;
- decoder/reference: `experiments/phase11/working_model_rc1/ple_rc1_format.py`;
- source/artifact hashes: `SOURCE_HASHES.json`.

## Agent1 integration

`RC1_CONTRACT` не найден. Integration compatibility основана на deterministic self-contained format spec и PR38 byte ledger substitute. Нужно либо предоставить formal RC1_CONTRACT, либо принять этот spec как candidate contract. Direct decoder O(1), little-endian, BF16 bit-exact, memory-mappable. Sparse artifact не является complete production table.

## Agent4 falsification protocol

1. Проверить `PLE_RC1_TEST_VECTORS.npz` независимым decoder до model evaluation; row ids/payload/decoded BF16 bits должны совпасть exactly.
2. Один раз streaming-encode canonical raw BF16 PLE через `streaming_encoder.py` в PLENC1, затем собрать full direct artifact через `streaming_builder.py`. После сборки inference не должен обращаться к original PLE/teacher.
3. Сравнить minimum three conditions: exact PLE, optimized Scalar1 baseline, uniform PVQ17. Optional diagnostic: causal small13 p8.
4. Измерить downstream logits KLD/PPL, router drift и real generation на document-disjoint heldout, multilingual/math/code. Не использовать validation для tuning.
5. Не объявлять GO даже при улучшении local metrics без end-to-end gates. PR37 oracle curve указывает conservative target near alpha0.9375 residual removal; uniform PVQ17 локально далёк от этого.

## Diagnostic adapter

`FUNCTIONAL_ADAPTER_BF16.npz` сохранён как diagnostic artifact. Линейный `e16` variant даёт только около1.4% validation/1.2% unseen local improvement для uniform PVQ17, а richer nonlinear interaction overfits. Не подключать adapter к RC1 без controlled Agent4 downstream evaluation; сравнивать нужно оба варианта with/without adapter.
