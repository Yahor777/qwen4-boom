# Phase 12 — HANDOFF for Agent1/Agent4

## Один лучший compact candidate

`uniform_pvq17_m17`:

- exact direct projection: **2,721,198,080 bytes**;
- complete projection with RC1 non-PLE components: **9,945,829,712 bytes**;
- bounded production artifact: `research/phase11/working_model_rc1/PLE_RC1_BOUNDED_SPARSE.bin`, SHA256 `0d96887e5da7e082e23df0a42c994a2c707ed873e6ba721ec09c61977e459d70`;
- exact test vectors: `research/phase11/working_model_rc1/PLE_RC1_TEST_VECTORS.npz`, SHA256 `d75a2b26487739999e0786f52cb8005210b599f87f14e885d5e254d11ad70c93`;
- decoder: `experiments/phase11/working_model_rc1/ple_rc1_format.py`;
- streaming builder/encoder: `experiments/phase11/working_model_rc1/streaming_builder.py`, `streaming_encoder.py`;
- controlled downstream KLD/PPL для PVQ17: **NOT_MEASURED**;
- nearest measured Scalar1 surrogate control: mean-domain/worst-domain KLD **0.099275/0.196873** (ALL-token micro mean **0.081655**) — quality fail, но это не PVQ17 measurement;

## Один control

`scalar_lloyd2_rms`:

- exact direct projection: **5,440,196,608 bytes**;
- complete projection: **12,664,828,240 bytes**, over budget by **2,664,828,240 bytes**;
- validation output mean **0.225580**;
- measured narrow WikiText validation/heldout PPL **4.5161/7.5805** vs BF16 **4.4655/7.4901**;
- controlled multi-domain KLD **NOT_MEASURED**;
- exact control vectors: `SCALAR2_CONTROL_TEST_VECTORS.npz`, SHA256 `51a230d1c7cd8cbacb3f4f4883237f5a66b9684db6ffb0347da52dd5b4ef694c`;
- diagnostic CPU decoder/encoder: `experiments/phase12/ple_quality/ple_codecs.py`; production packer not built because this control is physically over budget.

## GPU priority

См. `GPU_TASKS.json`. Сначала high-rate quality curve, затем compact-vs-control. Не тратить GPU на adaptive rows: локально не побеждает uniform PVQ17.

## Integration warning

Bounded sparse artifact не является full production table. Full build должен идти через streaming encoder/builder из canonical BF16 rows и после этого не обращаться к teacher/original PLE. PLENC1 использовать только с Agent1-compatible loader; иначе standard GGUF форматы предпочтительнее, но они слишком велики.
