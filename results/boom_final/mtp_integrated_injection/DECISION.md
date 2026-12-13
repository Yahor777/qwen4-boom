# Integrated-style MTP GGUF injection tool

Status: **TOOL READY; synthetic PASS; real-target metadata transform PASS; no real draft available, no model artifact written, diagnostic-only**.

## Назначение

`runtime/boom_final/tools/inject_nextn_gguf.py` выполняет обратную операцию к `strip_nextn_gguf.py`: копирует ровно `blk.40.*` NextN tensors из external MTP draft GGUF в no-NextN production target и переписывает metadata trunk `40 -> 41` слоёв.

Это package/memory optimization против external sidecar: sidecar дублирует token embedding/output head только для того, чтобы draft был standalone model. Integrated-style layout переиспользует target embedding/output и хранит только NextN block tensors. Для q3d6 finalcandidate это уменьшает package против rv64/europlus sidecar примерно с `19.926GB` до `19.804GB` incl mmproj, если quantization/type layout MTP совместим.

## Fail-closed validation

Tool сознательно не делает silent best-effort injection:

- target не должен уже содержать `blk.40.*`;
- draft должен содержать ровно known 29-tensor qwen4exp MTP set;
- `qwen4exp.block_count` должен быть `40`;
- `qwen4exp.nextn_predict_layers` должен быть `0`;
- `attention.recurrent_layers` должен быть bool array length `40`;
- `attention.compress_ratios` должен быть int32 array length `40` с одним nonzero ratio;
- draft/target GGUF version и alignment должны совпадать;
- `--dry-run` проверяет input/metadata и печатает exact estimated output size без записи 19GB artifact.

Важное conversion requirement: external MTP extraction должна использовать fused expert layout (`--fuse-gate-up-exps`) или другой путь, дающий `blk.40.ffn_gate_up_exps.weight`. Если draft содержит separate `ffn_gate_exps/ffn_up_exps`, injection fails closed instead of silently changing architecture.

## Metadata rewrite

Для production q3d6 target metadata transform проверен без записи model artifact:

- target sha256 `803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2`;
- target metadata bytes `10,948,223`;
- transformed metadata bytes `10,948,228`;
- delta `+5` bytes;
- `block_count`: `40 -> 41`;
- `nextn_predict_layers`: `0 -> 1`;
- `recurrent_layers`: append `False` для full-attention MTP block;
- `compress_ratios`: append nonzero QSA ratio `4`; production target имеет 10 nonzero entries, все равны `4`, и 30 recurrent zeros.

## Validation evidence

Synthetic test создаёт tiny target/draft GGUF без model download и проверяет:

- 29 injected tensor names совпадают с expected qwen4exp MTP set;
- target tensor payload preserved byte-exact;
- every injected tensor payload copied byte-exact;
- metadata values/counts rewritten correctly;
- output total tensor count `30` для synthetic case.

Result: **PASS**.

Known limitation: это structural/binary validation только. Она не доказывает runtime numerical correctness, acceptance, speed или RX570 applicability. После появления deterministic draft artifact нужны sequential gates:

1. `--dry-run` against real q3d6 target + draft;
2. write diagnostic integrated-style GGUF in `/tmp` or bounded model dir;
3. server load smoke no-spec;
4. exact token-array equality no-spec vs nmax1/nmax2 under v11 Vulkan exact controls;
5. accepted-output-only streaming cost comparison.

## Artifact hashes

- tool sha256: `8b085016cfb3dfc350d70f997857b7b4cbe109cb4a1530f5c406d40d02d9d154`
- synthetic test sha256: `bbfbd3488ff5b9d097f727e9a50adfd51d90211c14a49055edfd4b0b0430a9f8`
- `synthetic_test_result.json` sha256: see manifest
- `real_target_metadata_validation.json` sha256: see manifest

No owner PC, no canonical integration, no target-hardware performance claim.
