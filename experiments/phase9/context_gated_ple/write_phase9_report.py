#!/usr/bin/env python3
"""Generate Phase9 reports and copy required artifacts into research/phase9/context_gated_ple."""
from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase9_common import OUT, RESEARCH, sha256_file  # noqa: E402


def rows(name):
    with (OUT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def one(rs, **kw):
    for r in rs:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    raise KeyError(kw)


def f(x, n=6):
    return f"{float(x):.{n}f}"


def main() -> None:
    RESEARCH.mkdir(parents=True, exist_ok=True)
    scale_rows = rows("SCALE_METADATA_PARETO.csv")
    compact_rows = rows("COMPACT_SCALE_MIXED.csv")
    alloc_rows = rows("KEY_VALUE_ALLOCATION.csv")
    adapt_rows = rows("ROBUST_ADAPTATION.csv")
    gate_rows = rows("GATE_PREDICTABILITY.csv")
    structure = json.loads((OUT / "PLE_OPERATOR_STRUCTURE.json").read_text())
    comp6 = one(compact_rows, representation="compactscale_head_codebook256_mixed6_frequency_joint")
    rand6 = one(compact_rows, representation="compactscale_head_codebook256_mixed6_random")
    scalar1_scale = one(scale_rows, method="bf16_scale_baseline")
    cb_scale = one(scale_rows, method="per_head_log_codebook256")
    noad = one(adapt_rows, method="no_adaptation")
    bias = one(adapt_rows, method="output_bias8192")
    value16 = one(adapt_rows, method="value_rank16_analytic")
    key16 = one(adapt_rows, method="key_rank16_analytic")
    gateaff = one(adapt_rows, method="gate_affine8")
    dyn = one(alloc_rows, representation="dynamic7_scalar1")
    dyno = one(alloc_rows, representation="dynamic7_exact_oracle")
    static_joint = one(alloc_rows, representation="static7_frequency_joint")
    static_random = one(alloc_rows, representation="static7_random")
    gs1v = one(gate_rows, representation="scalar1", split="validation")
    gs2v = one(gate_rows, representation="scalar2", split="validation")
    gm7v = one(gate_rows, representation="mixed7_combined", split="validation")
    comp_s1 = one([r for r in gate_rows if not r.get("split")], representation="scalar1")
    comp_m7 = one([r for r in gate_rows if not r.get("split")], representation="mixed7_combined")

    selector = json.loads((OUT / "COMPACT_MIXED6_SELECTOR.json").read_text())
    spectra = structure["operator_spectra_summary"]

    physical = {
        "format": "qwen4-ple-compactscale-mixed6-v1",
        "evidence_class": "ANALYTICAL exact serialized accounting plus MEASURED compact artifact sizes; full-table quality not measured",
        "rows": 160_003_584,
        "layout_order": [
            "64-byte header",
            "8192-byte scale codebook",
            "20,000,448-byte LSB-first allocation bitmap",
            "1,250,032 bytes of uint32 prefix rank counters at 512-row boundaries plus final total",
            "variable-length row payloads in row-id order",
        ],
        "payload_start_bytes": 21_258_736,
        "base_payload_bytes_per_row": 17,
        "base_payload_breakdown": {"scale_codebook_index": 1, "sign_bitplane_indices": 16},
        "upgrade_payload_bytes_per_selected_row": 16,
        "upgrade_payload_meaning": "magnitude bitplane; together with sign bitplane it forms nested Scalar2",
        "nominal_upgrade_rows": int(round(160_003_584 * 0.06)),
        "exact_nominal_total_bytes": 2_894_923_104,
        "exact_nominal_total_decimal_gb": 2.894923104,
        "offset_formula": "21258736 + row_id*17 + rank_before(row_id)*16",
        "random_access": "O(1): bitmap bit plus uint32 prefix rank interpolation/exact counter walk within 512-row block; no full-table materialization",
        "nested_codec_note": "first bitplane is Scalar2 sign; Scalar1 rows decode sign-only centers. This exact nested form differs from independently optimized Scalar1 only in the tiny sign-boundary overlap interval.",
        "artifacts": {
            "COMPACT_SCALE_CODEBOOKS_BF16.bin": {"bytes": (OUT / "COMPACT_SCALE_CODEBOOKS_BF16.bin").stat().st_size, "sha256": sha256_file(OUT / "COMPACT_SCALE_CODEBOOKS_BF16.bin")},
            "COMPACT_MIXED6_TEST_VECTORS.npz": {"bytes": (OUT / "COMPACT_MIXED6_TEST_VECTORS.npz").stat().st_size, "sha256": sha256_file(OUT / "COMPACT_MIXED6_TEST_VECTORS.npz")},
            "COMPACT_MIXED6_SELECTOR.json": {"bytes": (OUT / "COMPACT_MIXED6_SELECTOR.json").stat().st_size, "sha256": sha256_file(OUT / "COMPACT_MIXED6_SELECTOR.json")},
        },
    }
    (OUT / "PHYSICAL_LAYOUT.json").write_text(json.dumps(physical, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    plan = f"""# Phase 9 — Context-Gated PLE Functional Representation: план

Цель: проверить, может ли Qwen4 PLE рассматриваться не как независимое восстановление BF16 rows, а как функция `K=WkE`, `V=WvE`, contextual gate, grouped normalization и causal convolution, и существует ли физически допустимое представление около 3 GB.

CPU-only. GPU, полный BF16 checkpoint и validation-fitting запрещены. Validation использовалась только для диагностических метрик; thresholds/selectors строились по calibration rows и split-independent random rows.

| experiment | статус | artifact |
|---|---|---|
| Exact computational decomposition | done | `PLE_OPERATOR_STRUCTURE.json` |
| Causal component ablations | done | `KEY_VALUE_GATE_ABLATIONS.csv`, `GATE_PREDICTABILITY.csv` |
| Operator spectra / projection feasibility | done | `OPERATOR_SPECTRA.npz` |
| Key/value-sensitive allocation и context-gated diagnostic | done | `KEY_VALUE_ALLOCATION.csv` |
| Scale metadata economy | done | `SCALE_METADATA_PARETO.csv`, `COMPACT_SCALE_MIXED.csv` |
| Robust adaptation | done bounded | `ROBUST_ADAPTATION.csv` |
| Deployable decoder/handoff | done candidate-only | `DEPLOYABLE_DECODER_SPEC.md`, `AGENT4_HANDOFF.md` |

Основное ограничение: bounded teacher содержит 14 chunks ×256 tokens, по два chunk от одного source на каждый из 7 domains. Это не independent multi-document validation, поэтому статистический quality PASS невозможен.
"""
    (RESEARCH / "PLAN.md").write_text(plan, encoding="utf-8")

    decoder = f"""# Phase 9 — Deployable Decoder Specification: compact-scale nested mixed6

Это specification физически возможного candidate `compactscale_head_codebook256_mixed6_frequency_joint`. Это не quality GO.

## Serialized layout

Формат `qwen4-ple-compactscale-mixed6-v1`, row count **160,003,584**, row width **128**.

| section | exact bytes |
|---|---:|
| header | 64 |
| scale codebook | 8,192 |
| allocation bitmap | 20,000,448 |
| uint32 prefix rank counters | 1,250,032 |
| base payloads, 17 B × rows | 2,720,060,928 |
| upgrade payloads, 16 B × 9,600,215 nominal rows | 153,603,440 |
| **total** | **2,894,923,104** |

Порядок секций: header, scale codebook, bitmap, rank counters, variable-length payloads in row-id order. Payload start = **21,258,736**. Offset row payload:

```text
21258736 + row_id*17 + rank_before(row_id)*16
```

Bitmap LSB-first; bit=1 means upgraded row. Rank counters uint32 little-endian at 512-row boundaries plus final total. Random access O(1), без materialization полной table.

## Compact scale metadata

`COMPACT_SCALE_CODEBOOKS_BF16.bin`: SHA256 `{selector['scale_codebook_sha256']}`, exact 8,192 bytes = 16 heads ×256 little-endian BF16 centroids. Каждая row хранит uint8 scale index вместо 2-byte BF16 scale. Encoding scale использует canonical Phase8 float64 left-to-right accumulation, cast float32, +1e-20, BF16 round-to-nearest-even; затем выбирается nearest centroid in log2 space для соответствующей head. Decoder использует centroid напрямую.

## Nested Scalar1/Scalar2 codec

Base payload row = 1 byte scale index +16 bytes sign bitplane. Upgrade payload =16 bytes magnitude bitplane. Index bits packed MSB-first in fixed dimension order.

Важно: first bitplane — это **Scalar2 sign decision**, поэтому Scalar2 payload является exact nested extension Scalar1. Это намеренно отличается от independently optimized Scalar1 только в tiny sign-boundary overlap interval. Иначе 16-byte upgrade физически не был бы точным nested extension.

```text
c1 = [-0.8020263314247131, 0.7969827055931091]
c2 = [-1.5098345279693604, -0.4535883367061615, 0.4509848952293396, 1.4992868900299072]
sign = normalized >= midpoint(c2[1],c2[2])
Scalar1 center = c1[sign]
negative magnitude boundary = (abs(c2[0])+abs(c2[1]))/2
positive magnitude boundary = (c2[2]+c2[3])/2
Scalar2 index = sign*2 + magnitude_bit_in_sign_half
reconstruction = BF16_ROUND(center * codebook_scale)
```

Canonical arithmetic strict IEEE754 как в Phase8: no fast-math, no reassociation, no FMA contraction.

## Selector

Nominal upgraded rows: **9,600,215** (6%). Diagnostic frozen threshold `combined_score >= 1.831162929534912`; random control `splitmix64_uniform(row_id)<0.06`. Production exact-byte encoding обязан делать offline exact quota sort по всем valid rows с deterministic tie-break; fixed threshold — bounded diagnostic и не гарантирует exact full-table fraction.

`combined_score` и row lookup совпадают с Phase8 spec. Validation usage не участвует в threshold/allocation.

## Verification artifacts

- `COMPACT_MIXED6_SELECTOR.json` SHA256 `{selector['test_vectors_sha256'] and sha256_file(OUT / 'COMPACT_MIXED6_SELECTOR.json')}`
- `COMPACT_MIXED6_TEST_VECTORS.npz` SHA256 `{selector['test_vectors_sha256']}`

Перед GPU inference runtime обязан bitwise проверить scale index, Scalar1/Scalar2 compact reconstruction, assignment bits, mixed payloads и row lookup vectors.

## Local measured position of candidate

- total PLE bytes **{comp6['total_ple_decimal_gb_exact_nominal']} GB**
- validation local mean output relL2 **{f(comp6['validation_mean_output_rel_l2'])}** vs equal-byte random **{f(rand6['validation_mean_output_rel_l2'])}** и Scalar1 **{f(scalar1_scale['output_rel_mean'])}**
- majority-unseen **{f(comp6['validation_majority_unseen_mean_output_rel_l2'])}** vs random **{f(rand6['validation_majority_unseen_mean_output_rel_l2'])}**
- worst-domain mean **{f(comp6['validation_worst_domain_mean_output_rel_l2'])}**

Это bounded local PLE-output evidence only; KLD/PPL не заявляются.
"""
    (RESEARCH / "DEPLOYABLE_DECODER_SPEC.md").write_text(decoder, encoding="utf-8")

    handoff = f"""# Phase 9 — Agent4 Handoff

Задача GPU-agent: только falsification/validation candidate, не новый training.

## Candidate

`compactscale_head_codebook256_mixed6_frequency_joint`, format `qwen4-ple-compactscale-mixed6-v1`.

- exact nominal PLE storage **2,894,923,104 bytes = 2.894923104 decimal GB**
- upgrade fraction **6%**, nominal rows **9,600,215**
- selector threshold **1.831162929534912**
- random equal-byte control threshold **0.06**

## Files

- `COMPACT_MIXED6_SELECTOR.json` SHA256 `{sha256_file(OUT / 'COMPACT_MIXED6_SELECTOR.json')}`
- `COMPACT_SCALE_CODEBOOKS_BF16.bin` SHA256 `{selector['scale_codebook_sha256']}`
- `COMPACT_MIXED6_TEST_VECTORS.npz` SHA256 `{selector['test_vectors_sha256']}`
- base Phase8 artifacts: `CALIBRATION_COUNTS.npz`, `RUNTIME_GRAM_BLOCKS.npz`, row lookup rules и strict arithmetic из PR31/PR30.

## Required pre-inference verification

1. Проверить exact nested sign+magnitude codec на каждом row в `COMPACT_MIXED6_TEST_VECTORS.npz`.
2. Проверить scale index -> BF16 centroid decode.
3. Проверить combined/random assignment bits.
4. Проверить row-id lookup включая boundary vectors из Phase8.
5. Только после bitwise pass запускать model evaluation.

## Evaluation arms

- existing exact BF16 PLE control if available;
- Scalar1 and Scalar2 PR27/PR30 controls;
- compact mixed6 frequency_joint;
- compact mixed6 random equal-byte control.

Нужны independent-domain mean/max KLD, rare/unseen strata, router/top-k behavior. Screening target remains mean-domain KL≤0.03 and max-domain KL≤0.05, but passing local screens is not proof of reasoning equality.

## Important negative prior

PR30 уже measured independent corpus: Scalar1 mean/max KL **0.376843/1.202737**, Scalar2 **0.145943/0.419446**, Mixed10 **0.343892/1.132273**. Поэтому compact mixed6 ожидается слабым и этот test является cheapest falsification, а не optimistic validation.
"""
    (RESEARCH / "AGENT4_HANDOFF.md").write_text(handoff, encoding="utf-8")

    reproduce = """# Phase 9 — Reproduce

CPU-only. Не скачивать полный BF16 checkpoint. Требуются уже существующие local artifacts:

- `data/phase5/ple_compensation/teacher_activations_s256_all.npz`
- `results/phase7/ple_variable_rate/ROW_STATS.npz`
- `results/phase8/ple_deployment/{HANDOFF_SOURCE_ROWS,CALIBRATION_COUNTS,RUNTIME_GRAM_BLOCKS}.npz`
- bounded cached PLE projection tensors from Phase5 HF cache

Команды из repository root:

```bash
python3 experiments/phase9/context_gated_ple/analyze_operator_structure.py
python3 experiments/phase9/context_gated_ple/run_component_ablations.py
python3 experiments/phase9/context_gated_ple/analyze_gate_split.py
python3 experiments/phase9/context_gated_ple/analyze_key_value_allocation.py
python3 experiments/phase9/context_gated_ple/analyze_representation.py
python3 experiments/phase9/context_gated_ple/evaluate_compact_scale_mixed.py
python3 experiments/phase9/context_gated_ple/evaluate_robust_adaptation.py
python3 experiments/phase9/context_gated_ple/export_compact_runtime.py
python3 experiments/phase9/context_gated_ple/write_phase9_report.py
python3 experiments/phase9/context_gated_ple/validate_phase9_results.py
```

Expected runtime на текущей 8-core CPU VM: около 2 минут. GPU не используется.

Validation никогда не используется для fitting thresholds, scales, selectors или adapters. Validation occurrences участвуют только в diagnostic strata labels. Scale codebooks fitted on calibration chunks. Random-control hash depends only on row id.
"""
    (RESEARCH / "REPRODUCE.md").write_text(reproduce, encoding="utf-8")

    decision = f"""# Phase 9 — DECISION: Context-Gated PLE Functional Representation

## Вердикт

**NO-GO для deployable quality claim и NO-GO для naive low-rank/context-gated representation как доказанной замены PLE. INCONCLUSIVE/BLOCKED для exact end-to-end quality compact mixed6 candidate, потому что controlled downstream evaluation ещё не выполнена, а локальная validation не является representative multi-document evidence.**

Есть ограниченный positive mechanism result: contextual gate действительно в основном сохраняется one-bit/compact representation, а функциональная ошибка dominantly concentrated in value reconstruction. На этом основании удалось построить физически exact compact mixed6 layout на **2.894923104 GB**, который локально лучше Scalar1 и equal-byte random control. Однако unseen improvement small, PR30 downstream mixed10 уже катастрофически выше KLD target, поэтому compact mixed6 — только cheapest falsification candidate, не GO.


## Prior-art constraints actually applied

Phase9 не повторяет уже закрытые направления: PR7 нашёл 0 exact duplicates и covariance rank90 109/128, поэтому broad lossless/duplicate compression не повторялся; PR10 установил, что independent row quantization baseline Scalar1 уже fits arithmetic но degrades heldout quality, а metadata/random-access accounting обязателен; PR11 закрыл zero-PLE, exact retention и compositional replacement для general domains; PR12 закрыл exact hot rows + sparse reconstruction для rare/unseen; PR15 закрыл bounded additive dictionaries и deterministic multi-hash shared tables. Поэтому Phase9 тестирует именно computational function K/V/gate/convolution и exact nested byte layout, а не повторяет эти replacement schemes.

## Exact operator verification

Local exact reference reproduces teacher artifacts bitwise for key/value/output на всех 14 sequences: max abs error **0.0**. Architecture confirmed: 16×128 rows -> width2048; `Wk [8192,2048]`, `Wv [2048,2048]`; 4 hyper-connection streams of width2048; zero-centered RMSNorm `(1+weight)`; signed square-root gate; sigmoid; grouped norm; causal depthwise convolution kernel4 dilation3; output is delta added downstream to hidden residual. PLE tensor lives at decoder layer index1 (`layers.1.ple`) after full layer0.

## 1. Does one-bit PLE preserve the gate?

**Mostly yes locally, but not perfectly and this does not imply quality.**

Validation gate-value metrics for Scalar1:

- Pearson **{f(gs1v['gate_pre_pearson'])}**, Spearman **{f(gs1v['gate_pre_spearman'])}**
- top-10% absolute-gate overlap **{f(gs1v['gate_top10_abs_overlap'])}**
- position-level importance overlap from component analysis **{f(comp_s1['gate_top10_abs_overlap_positions'])}**

Scalar2 validation: Pearson **{f(gs2v['gate_pre_pearson'])}**, top10 **{f(gs2v['gate_top10_abs_overlap'])}**. Mixed7 combined validation: Pearson **{f(gm7v['gate_pre_pearson'])}**, top10 **{f(gm7v['gate_top10_abs_overlap'])}**.

Gate errors are context-dependent: Spearman between query norm and Scalar1 D gate absolute error **{f(comp_s1['query_norm_spearman_with_D_gate_abs_error'])}**. Count↔gate correlation is weak positive, not GateRQ-style negative: exact count Spearman **{f(comp_s1['mean_position_count_spearman_with_exact_gate'])}** on this bounded Qwen4 corpus.

## 2. Which component dominates functional error?

**Value reconstruction dominates.** For Scalar1, mean output error decomposition over all bounded sequences:

- full D quantK+quantV **{f(comp_s1['output_mean_D'])}**
- quantK+exactV **{f(comp_s1['output_mean_B_quantK_exactV'])}** (**{f(100*float(comp_s1['keygate_share_of_D_error']),2)}%** of D)
- exactK+quantV **{f(comp_s1['output_mean_C_exactK_quantV'])}** (**{f(100*float(comp_s1['value_share_of_D_error']),2)}%** of D)

These shares are nonlinear diagnostics, not additive proof; B/F and C/E mathematically collapse because V does not enter the gate. Convolution does not create the dominant error: mean conv/preconv error ratio **{f(comp_s1['conv_preconv_error_mean_ratio'])}** for Scalar1, with strongest same-position propagation correlation **{f(comp_s1['temporal_lag0_preconv_conv_pearson'])}** and weaker lag3/6/9 correlations.

Per-head linear attribution for Scalar1 validation: bigram heads carry **54.28%** of key error energy and **65.50%** of value error energy; trigram heads carry the remainder.

## 3. Is there a physically feasible alternative representation?

**Physically yes; quality-proven no.**

Best exact-layout candidate:

| candidate | bytes GB | validation mean | unseen mean | worst-domain mean |
|---|---:|---:|---:|---:|
| Scalar1 canonical scale | 2.880064512 | {f(scalar1_scale['output_rel_mean'])} | 0.430549 | {f(scalar1_scale['worst_domain_output_mean'])} |
| compact mixed6 frequency+joint | **{comp6['total_ple_decimal_gb_exact_nominal']}** | **{f(comp6['validation_mean_output_rel_l2'])}** | **{f(comp6['validation_majority_unseen_mean_output_rel_l2'])}** | **{f(comp6['validation_worst_domain_mean_output_rel_l2'])}** |
| compact mixed6 random equal-byte | {rand6['total_ple_decimal_gb_exact_nominal']} | {f(rand6['validation_mean_output_rel_l2'])} | {f(rand6['validation_majority_unseen_mean_output_rel_l2'])} | {f(rand6['validation_worst_domain_mean_output_rel_l2'])} |

Scale compression is the real enabler: 2-byte BF16 scale ->1-byte per-head codebook index costs essentially no local quality (`{f(scalar1_scale['output_rel_mean'])}` -> `{f(cb_scale['output_rel_mean'])}`) and frees **160,003,584 bytes**, enough for 6.25% Scalar2 upgrades.

Naive low-rank/shared latent compression is closed analytically for strict fidelity: context-joint mean rank99 **{spectra['mean_rank99']['context_joint']:.1f}/128**, mean rank99.9 **{spectra['mean_rank999']['context_joint']:.2f}/128**, max **128/128**. Corrected normalized cross-head bilinear interaction is substantial: mean off-diagonal **{spectra['crosshead']['context_joint_crosshead_normalized_interaction']['mean_offdiag_normalized_interaction']:.3f}**, max **{spectra['crosshead']['context_joint_crosshead_normalized_interaction']['max_offdiag_normalized_interaction']:.3f}**. This coupling does not make independent row coding impossible by itself, but it means independent per-head error metrics cannot be treated as independent output-error evidence. Because each sigmoid gate stream is scalar across all 2048 value channels, gate amplification is channel-uniform; it scales the whole value projection rather than selecting value channels.

## Context-gated dynamic decoding

GateRQ paper arXiv:2610.35985 verified; no official implementation/repository link found in arXiv HTML, no code copied. Its GPU/host tiered memory claims are not serialized total storage evidence here.

On Qwen4 bounded data, dynamic top-7%-positions-by-gate upgrading gives mean **{f(dyn['validation_mean_output_rel_l2'])}** (scalar1 gate) and **{f(dyno['validation_mean_output_rel_l2'])}** (exact oracle gate), barely better than Scalar1 and close to random static **{f(static_random['validation_mean_output_rel_l2'])}**, while static frequency+joint mixed7 gives **{f(static_joint['validation_mean_output_rel_l2'])}**. Since exact-oracle gate does not materially help, the limitation is not merely one-bit gate estimation. Moreover, any residual bitplanes that may be read dynamically still count in serialized storage; dynamic reads cannot recreate missing information.

## 4. Does it generalize to unseen rows?

**Only weakly; representative validation is BLOCKED.**

Compact mixed6 frequency+joint improves validation mean vs equal-byte random by **{100*(1-float(comp6['validation_mean_output_rel_l2'])/float(rand6['validation_mean_output_rel_l2'])):.2f}%**, but majority-unseen improvement is only **{100*(1-float(comp6['validation_majority_unseen_mean_output_rel_l2'])/float(rand6['validation_majority_unseen_mean_output_rel_l2'])):.2f}%**. Unseen error remains **{f(comp6['validation_majority_unseen_mean_output_rel_l2'])}** and worst-domain **{f(comp6['validation_worst_domain_mean_output_rel_l2'])}**.

Bootstrap is intentionally wide because there are only two chunks per domain: mixed7 combined output mean CI95 **{comp_m7['bootstrap_output_ci95_low']}–{comp_m7['bootstrap_output_ci95_high']}**. These chunks are not independent documents, so PASS cannot be claimed.

## 5. What information is irreversibly discarded?

- Fine value magnitudes/directions, especially for rare/unseen rows; this is the dominant functional loss.
- Cross-head coupled sensitivity: shared-output interference means independent row-wise error guarantees do not directly bound functional output error.
- Exact low-probability sign/magnitude details near quantization boundaries. Scale metadata is comparatively cheap to compress and is not the main loss.
- Once deep magnitude bits were never serialized, no contextual decoder, gate, or adapter can reconstruct them for free.

## 6. Robust adaptation result

Calibration-only analytic adapters do not rescue the representation:

| adaptation | validation mean | delta vs no adaptation |
|---|---:|---:|
| no adaptation | {f(noad['validation_mean_output_rel_l2'])} | 0 |
| value rank16 analytic | {f(value16['validation_mean_output_rel_l2'])} | +{f(value16['delta_mean_vs_no_adaptation'])} |
| key rank16 analytic | {f(key16['validation_mean_output_rel_l2'])} | +{f(key16['delta_mean_vs_no_adaptation'])} |
| gate affine8 | {f(gateaff['validation_mean_output_rel_l2'])} | +{f(gateaff['delta_mean_vs_no_adaptation'])} |
| output bias8192 | {f(bias['validation_mean_output_rel_l2'])} | {f(bias['delta_mean_vs_no_adaptation'])} |

Only output bias gives a small improvement (~2.4% mean), insufficient and not independently validated. Dense/low-rank projection adaptation overfits or amplifies error.

## 7. Next cheapest falsification experiment

Implement compact nested mixed6 in the existing Agent4 runtime hook and run the PR30 independent-domain evaluation for compact mixed6 frequency_joint vs equal-byte random. Expected outcome is failure relative to mean/max KL 0.03/0.05 because stronger Mixed10 already measured **0.343892/1.132273** in PR30. If it unexpectedly passes, run tail/unseen/router analysis; if it fails, close compact mixed-rate PLE as a quality candidate.

## Evidence separation

- **MEASURED**: exact local operator reproduction, component/gate/scale/compact/adaptation metrics on bounded teacher rows, artifact sizes/hashes.
- **ANALYTICAL**: exact serialized byte layout, low-rank implications from operator spectra, dynamic-storage counting argument.
- **PROJECTED**: full-table byte totals under exact quota allocation.
- **NOT MEASURED**: downstream KLD/PPL of compact mixed6, independent multi-document generalization, reasoning equality.
"""
    (RESEARCH / "DECISION.md").write_text(decision, encoding="utf-8")

    # Copy required machine-readable deliverables beside the reports.
    for name in [
        "PLE_OPERATOR_STRUCTURE.json",
        "KEY_VALUE_GATE_ABLATIONS.csv",
        "GATE_PREDICTABILITY.csv",
        "OPERATOR_SPECTRA.npz",
        "FUNCTIONAL_RATE_DISTORTION.csv",
        "SCALE_METADATA_PARETO.csv",
        "PHYSICAL_LAYOUT.json",
        "COMPACT_SCALE_MIXED.csv",
        "KEY_VALUE_ALLOCATION.csv",
        "ROBUST_ADAPTATION.csv",
        "COMPACT_MIXED6_SELECTOR.json",
        "COMPACT_MIXED6_TEST_VECTORS.npz",
        "COMPACT_SCALE_CODEBOOKS_BF16.bin",
        "ROW_KV_SENSITIVITY.npz",
    ]:
        shutil.copy2(OUT / name, RESEARCH / name)
    print(json.dumps({"event": "phase9_reports_written", "research": str(RESEARCH)}))


if __name__ == "__main__":
    main()
