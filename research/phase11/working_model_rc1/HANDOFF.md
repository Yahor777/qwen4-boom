# HANDOFF для Agent1 и Agent4

## Candidate и baseline

**Best local candidate:** `uniform_pvq17_direct_pvqc1` из `PLE_CANDIDATE.json`.
**Baseline для сравнения:** optimized Scalar1/B2 из Phase10 и equal-byte random/control rows из `PLE_PARETO.csv`; не заменять baseline адаптивным small13.

Candidate не quality-approved. Передавать его Agent1/4 только как лучший engineering/local candidate для falsification.

## Artifacts

- bounded packed artifact: `PLE_RC1_BOUNDED_SPARSE.bin`, SHA256 `0d96887e5da7e082e23df0a42c994a2c707ed873e6ba721ec09c61977e459d70`;
- exact test vectors: `PLE_RC1_TEST_VECTORS.npz`, SHA256 `d75a2b26487739999e0786f52cb8005210b599f87f14e885d5e254d11ad70c93`;
- BF16 codebooks: `PLE_RC1_CODEBOOKS_BF16.npz`, SHA256 `03f89347ce8975e8c8afdeaab649824681d4816609855fa1771d5646da47d3d3`;
- format spec: `FORMAT_SPEC.md`;
- encoder: `experiments/phase11/working_model_rc1/streaming_encoder.py`;
- builder: `experiments/phase11/working_model_rc1/streaming_builder.py`;
- decoder/reference: `experiments/phase11/working_model_rc1/ple_rc1_format.py`;
- source/artifact hashes: `SOURCE_HASHES.json`.

## Agent1 integration

Использован formal `RC1_CONTRACT` Agent1 из [PR #41](https://github.com/Yahor777/qwen4-boom/pull/41), pinned SHA256 `8ab3c1b9bc5f29bc48f61fad5be006ae4c32053325d6447bd1037701fff9fec5`. PLE-RC1 layout соответствует его little-endian/random-access constraints и использует 4096-byte section alignment. Reference batch row API — `decode_ple_rows(container, row_indices)`; direct decoder O(1), BF16 bit-exact, memory-mappable и не выполняет forbidden full decompression. Оставшийся integration gap: bundle-level `open_bundle/read_tensor_slice` adapter находится в стороне Agent1, а sparse artifact не является complete production table.

## Agent4 falsification protocol

1. Проверить `PLE_RC1_TEST_VECTORS.npz` независимым decoder до model evaluation; row ids/payload/decoded BF16 bits должны совпасть exactly. Дополнительно проверены Agent1/Phase10 PVQ conformance vectors SHA256 `9260006903893493838c909a8c158b1deb279170d6cbc1992572c35fab590088`: 128/128 rows bit-exact.
2. Один раз streaming-encode canonical raw BF16 PLE через `streaming_encoder.py` в PLENC1, затем собрать full direct artifact через `streaming_builder.py`. После сборки inference не должен обращаться к original PLE/teacher. Не подменять этот candidate результатами PR40: PR40 measured parallel surrogate failed gates, но не является evaluation exact uniform PVQ17 artifact из этого handoff.
3. Сравнить minimum three conditions: exact PLE, optimized Scalar1 baseline, uniform PVQ17. Optional diagnostic: causal small13 p8.
4. Измерить downstream logits KLD/PPL, router drift и real generation на document-disjoint heldout, multilingual/math/code. Не использовать validation для tuning.
5. Не объявлять GO даже при улучшении local metrics без end-to-end gates. PR37 oracle curve указывает conservative target near alpha0.9375 residual removal; uniform PVQ17 локально далёк от этого.

## Diagnostic adapter

`FUNCTIONAL_ADAPTER_BF16.npz` сохранён как diagnostic artifact. Линейный `e16` variant даёт только около1.4% validation/1.2% unseen local improvement для uniform PVQ17, а richer nonlinear interaction overfits. Не подключать adapter к RC1 без controlled Agent4 downstream evaluation; сравнивать нужно оба варианта with/without adapter.
