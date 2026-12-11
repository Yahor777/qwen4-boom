# Phase 12 — EVAL_PROTOCOL

Классификация: **pre-registered evaluation protocol**. Зафиксировано до новых GPU runs Phase12.

## GPU coordination

- GPU owner: **этот Agent4 session**; пользователь подтвердил, что GPU есть только здесь.
- GPU: NVIDIA Tesla T4, driver `580.196.07`, VRAM `15360 MiB`.
- VM storage constraint: about 11 GiB free at protocol time; large full-model artifacts cannot be materialized.
- Source weights: full BF16 checkpoint is absent and must not be downloaded. Available controlled runtime is IQ3_XXS core plus exact BF16 PLE; layer10 BF16 expert slices and calibration Hessians exist locally.
- No fixed new external GPU allocation was specified. Therefore Phase12 uses a conservative self-imposed initial cap of **900 seconds GPU-related execution**, separate from CPU preparation. The prior Phase11 arithmetic remainder is not treated as an active limit.
- All GPU launches require bounded timeout, wall-clock accounting, peak memory observation when available, and post-run GPU process verification.

## Evidence levels

Раздельно и только с явными labels:

1. `ORIGINAL_BF16_PARITY`: оригинальный full BF16 checkpoint. Сейчас недоступен.
2. `CONTROLLED_SURROGATE`: IQ3_XXS core + exact BF16 PLE reference.
3. `ISOLATED_TEACHER_FORCED`: teacher-forced replacement/injection, не integrated autoregressive codec.
4. `LOCAL_OR_OFFLINE`: offline tensors/local reconstruction without downstream runtime validation.
5. `BLOCKED`/`UNVERIFIED`.

Surrogate evidence never proves original BF16 parity. Tesla T4 speed/memory never proves RX570 speed.

## Fixed reference/evaluation configuration

Initial controlled surrogate reference:

- core GGUF `/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`;
- PLE GGUF `/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf`;
- tokenizer `/home/ubuntu/data/qwen_tokenizer/tokenizer-compat/tokenizer.json`;
- llama.cpp local research build, not an upstream contribution;
- context chunk size 512, seed `20261210`, deterministic file order;
- primary corpus: Phase8 balanced independent-domain corpus `data/phase8/independent_domains/phase8_balanced_corpus.txt` unless a fingerprint-valid replacement is explicitly registered before evaluation.

## Splits

For training/recovery experiments, splits must be chunk-disjoint and, where corpus construction permits, document-disjoint. Validation/test rows must not fit coefficients, select hyperparameters, or choose operating points. Because the Phase8 corpus is short, any small-sample result is a screen, not parity proof.

Planned initial capture split:

- calibration chunks: first 4 whole 512-token chunks;
- heldout validation chunks: remaining whole chunks;
- final independent test: unavailable unless a separate corpus/candidate is registered.

## Gates and margins

Comparable causal surrogate gates:

- mean domain KLD ≤ `0.03` using unweighted mean of domain means;
- worst-domain mean KLD ≤ `0.05`.

Additional release criteria, not proof from small screens:

- PPL ratio ≤ `1.05`;
- aggregate benchmark degradation ≤ 2 percentage points;
- individual domain degradation ≤ 5 percentage points.

Primary uncertainty summary: paired token differences and deterministic block bootstrap by whole 512-token chunks, seed `20261210`, 2000 resamples. With few chunks confidence intervals are wide and descriptive.

## Required comparisons when artifacts exist

A. reference;
B. compressed MoE only;
C. compressed PLE only;
D. joint compression;
E. joint compression + independent layer recovery;
F. joint compression + progressive student-state recovery.

No simple subadditivity is recovery. Recovery requires lower downstream error on heldout positions at equal bytes/training compute, preferably lower KLD/PPL/top1 degradation in paired runtime evaluation.

## Phase12 bounded experimental plan

Priority A: create reusable consecutive-layer captures for layers 9/10/11 on reference and joint-student runs: hidden states, routed input activations, selected expert IDs, reconstructed router logits/weights, mixture outputs where hook support exists, downstream logits/KLD.

Priority B: screen available Agent2/Agent3 candidates from PR42/PR44 without repeating failed variants. Both currently have local quality NO-GO evidence; full integrated end-to-end evaluation is blocked unless a complete loadable artifact exists.

Priority C: train only tiny bounded recovery adapters if capture alignment succeeds. Compare independent and progressive student-state recovery at equal rank/bytes/training compute. Stop if heldout local signal is negative.

Priority D: paired downstream evaluation only for candidates passing the heldout local screen.

## Candidate status at protocol time

- Agent1 PR41: runtime contract/harness exists, but no complete quality-approved compressed model.
- Agent2 PR44: physical MQE1 bounded slices exist, but redistribution NO-GO and no complete packed checkpoint.
- Agent3 PR42: deterministic PLE packed bounded artifact exists, but quality NO-GO/inconclusive and no complete direct production file on this VM.

Therefore no integrated RC1 candidate is assumed. Missing pieces are blockers, not licenses to claim existence from byte ledgers.

## Release statuses

`RUNNABLE`, `SIZE_PASS`, `QUALITY_SCREEN_PASS`, `ORIGINAL_PARITY_PASS`, `SPEED_PASS`, `VISION_PASS` are recorded separately. Unknown results are `UNVERIFIED`. `RELEASE_GO` is prohibited unless mandatory quality/size/runtime evidence exists.
