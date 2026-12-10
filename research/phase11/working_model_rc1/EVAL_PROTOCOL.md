# Phase 11 — EVAL_PROTOCOL

Классификация: **pre-registered evaluation protocol**. Документ зафиксирован до GPU execution Phase11.

## Reference identity

Полный BF16 checkpoint Qwen4-35B-A3B pinned revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d` является semantic reference, но он **не скачан** и не используется как executable teacher. Поэтому Phase11 не может доказать original BF16 parity.

Executable controlled surrogate reference:

- core: IQ3_XXS GGUF shard1, sha256 `6c9edd5e:e7913f23:bb571604:08b0f9c7:acf9d923:54b84dca:ba7bdbc0:a0e5b033`;
- PLE: exact BF16 PLE GGUF, sha256 `7acac59c:c1bc60d7:02b85cb9:9bee81f9:912a011b:91e6051f:836af5d4:5f70ad49`;
- runtime: local research llama.cpp qwen4exp instrumentation, не upstream runtime и не production loader;
- tokenizer JSON sha256 `acfb8b5f:1aefe5b6:705cb33f:4bd82e05:25efcd6c:26658f26:a1539769:6983262e`;
- `add_bos_token=false`; BOS не вставляется controlled perplexity harness.

Это surrogate reference. Любой KLD/PPL относительно него является controlled evidence, не доказательством эквивалентности оригинальному BF16 checkpoint.

## Fixed decoding/evaluation configuration

- `llama-perplexity`, CUDA, `-ngl 99 -cmoe`;
- context/chunk size 512, threads 4, batch/ubatch semantic configuration inherited from controlled harness;
- seed `20261209`;
- teacher-forced evaluation, не autoregressive generation validation;
- KLD reference token stream: `/home/ubuntu/data/phase6_downstream/ref_l10.kld`, sha256 `b561f5e8:2564c630:4302f657:59decc64:70a0c11f:50c99544:44cd5be5:20ad02ad`.

## Data splits

Calibration/test separation из предыдущих фаз сохраняется. Phase11 **не выполняет training/fitting** и не использует evaluation data для подбора codec/hyperparameters.

Для causal interaction screen используется Phase6 heldout corpus только потому, что для него уже существуют byte-identical aligned native capture, BF16 replacement reference, actual QMoE residual и probe references:

- corpus sha256 `42885551:a27d598e:f42b6f57:91c3e180:d7ae2d2a:66847ad3:db82eec3:2142891d`;
- 2940 tokens, five full 512-token chunks, 2560 processed positions;
- domains share 512-token chunks, поэтому результат является interaction diagnostic, а не final independent-domain release validation.

Final release quality на independent-domain corpus не выполняется без integrated candidate artifact. Phase8 balanced independent corpus остаётся предпочтительным для integrated validation, но для него нет aligned actual QMoE residual и нет packed runtime.

## Fixed gates

Causal surrogate screening gates сохранены:

- mean domain KLD <= 0.03;
- worst-domain mean KLD <= 0.05.

Release criteria, additionally fixed before candidate evaluation:

- PPL ratio <= 1.05;
- aggregate benchmark degradation <= 2 percentage points;
- individual domain degradation <= 5 percentage points.

Они применяются только к paired reference/candidate measurements при identical prompts, decoding и position alignment. Маленькая выборка не является proof of full equivalence.

## Statistical uncertainty

For paired arms report token-level paired differences. Primary uncertainty summary: deterministic block bootstrap by whole 512-token chunks, seed `20261210`, 2000 resamples, percentile 95% interval for mean-KLD differences. Because only five chunks exist in the interaction corpus, intervals are wide and do not establish full-model equivalence. Boundary/chunk-crossing limitation is reported separately.

## Causal interaction arms

A. `exact_reference`: exact BF16 PLE, native controlled-runtime MoE, zero perturbation control. Existing capture reused only after path/fingerprint checks.

B. `compressed_ple_only`: Scalar1 quantized K+V, zero MoE perturbation.

C. `compressed_moe_only`: exact BF16 PLE, actual unnormalized QMoE replacement residual at layer10. Existing capture reused only after fingerprint checks.

D. `compressed_ple_moe_joint`: Scalar1 quantized K+V plus the same actual unnormalized QMoE replacement residual at layer10.

E. `joint_compensation`: **BLOCKED unless a real joint recovery artifact exists**. No synthetic compensation is invented.

All replay interventions are isolated teacher-forced component replacement, not integrated codec validation and not autoregressive generation validation.

## Release gate labels

- `RUNNABLE_PASS`: integrated artifact loads and generates through a real loader;
- `SIZE_PASS`: exact physical bytes <= 10,000,000,000;
- `QUALITY_SCREEN_PASS`: causal surrogate gates pass;
- `ORIGINAL_PARITY_PASS`: measured against original BF16 under fixed protocol;
- `SPEED_PASS`: user Ryzen5600/RX570 end-to-end accepted output tokens/s >=100;
- `VISION_PASS`: integrated vision path measured.

`UNVERIFIED` is used where evidence is absent. `FAIL` is used only for measured or logically impossible violations. No T4 measurement is RX570 evidence.
