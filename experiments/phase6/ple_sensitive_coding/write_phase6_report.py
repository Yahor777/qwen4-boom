#!/usr/bin/env python3
"""Generate Russian Phase 6 reports from measured artifacts."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase6_common import RESEARCH, RESULTS


def rows_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open(newline="", encoding="utf-8")))


def f(x) -> float:
    return float(x)


def main() -> None:
    pareto = rows_csv(RESULTS / "SENSITIVITY_PARETO.csv")
    domain = rows_csv(RESULTS / "DOMAIN_RESULTS.csv")
    oracle = rows_csv(RESULTS / "ORACLE_CURVES.csv")
    sens = json.loads((RESULTS / "SENSITIVITY_ANALYSIS.json").read_text())
    phys = json.loads((RESULTS / "PHYSICAL_ACCOUNTING.json").read_text())
    audit = json.loads((RESULTS / "TRAINING_AUDIT.json").read_text())
    export = json.loads((RESULTS / "PHASE5_ADAPTER_EXPORT_AUDIT.json").read_text())
    jac = json.loads((RESULTS / "FUNCTIONAL_JACOBIAN_PROBE.json").read_text())
    structural = json.loads((RESULTS / "AUDIT.json").read_text()) if (RESULTS / "AUDIT.json").exists() else {"passed": 0, "failed": 0}

    by = {r["method"]: r for r in pareto}
    rank = by["scalar1_plus_rank16_rowfrozen"]
    best = min(pareto, key=lambda r: f(r["validation_mean"]))
    scalar_correction_delta = f(by["scalar1"]["validation_mean"]) - f(rank["validation_mean"])
    sens_correction_delta = f(by["sensitivity_mixed"]["validation_mean"]) - f(by["sensitivity_mixed_plus_rank16_row"]["validation_mean"])
    sens_uniform_beats_random = f(by["sensitivity_uniform"]["validation_mean"]) < f(by["random_orth_uniform"]["validation_mean"])
    sens_mixed_beats_random = f(by["sensitivity_mixed"]["validation_mean"]) < f(by["random_orth_mixed"]["validation_mean"])
    sens_tail_improves = f(by["sensitivity_mixed"]["validation_max_position"]) < f(by["random_orth_mixed"]["validation_max_position"])
    sens_extra_bits = sum(int(float(by["sensitivity_mixed"].get(f"allocation_count_bit{b}") or 0)) * (b - 1) for b in (2, 3))
    sens_zero_bits = int(float(by["sensitivity_mixed"].get("allocation_count_bit0") or 0))
    def corrected_method(name: str) -> bool:
        return "plus_rank16" in name or "plus_sensitive" in name
    best_uncorrected = min([r for r in pareto if not corrected_method(r["method"])], key=lambda r: f(r["validation_mean"]))
    gate_any = any(r["gate_20pct_vs_rank16"] == "True" for r in pareto)
    gate_uncorrected = any(r["gate_20pct_vs_rank16"] == "True" for r in pareto if not corrected_method(r["method"]))
    gate_corrected = any(r["gate_20pct_vs_rank16"] == "True" for r in pareto if corrected_method(r["method"]))
    if gate_uncorrected:
        verdict = "**INCONCLUSIVE для end-to-end GO; uncorrected transform coding passed the predeclared 20% local gate, но требует controlled end-to-end validation**"
    elif gate_any:
        verdict = "**INCONCLUSIVE для end-to-end GO; только correction-combination passed the local gate, uncorrected transform coding не прошёл predeclared 20% gate**"
    elif not sens_uniform_beats_random and not sens_mixed_beats_random:
        verdict = "**INCONCLUSIVE для end-to-end GO; sensitivity-aware transform coding не превосходит random/centered controls при равных байтах и не проходит predeclared 20% gate**"
    elif f(best_uncorrected["validation_mean"]) < f(by["scalar1"]["validation_mean"]):
        verdict = "**INCONCLUSIVE для end-to-end GO; transform coding даёт local improvement над Scalar1, но не проходит predeclared 20% gate относительно rank16 baseline**"
    else:
        verdict = "**INCONCLUSIVE для end-to-end GO; bounded evidence скорее negative для projection-sensitive transform coding при равных байтах**"

    pareto_md = "\n".join(
        f"| `{r['method']}` | {f(r['total_decimal_gb']):.6f} | {int(float(r['metadata_bytes']))} | {int(float(r['adapter_bytes']))} | {f(r.get('validation_input_mean') or float('nan')):.6f} | {f(r['validation_mean']):.6f} | {f(r['validation_worst_domain_mean']):.6f} | {f(r['validation_max_position']):.6f} | {f(r['validation_probe_singleton_mean']):.6f} | {r['gate_20pct_vs_rank16']} |"
        for r in pareto
    )
    alloc_md = "\n".join(
        f"| `{r['method']}` | {int(float(r.get('allocation_count_bit0') or 0))} | {int(float(r.get('allocation_count_bit1') or 0))} | {int(float(r.get('allocation_count_bit2') or 0))} | {int(float(r.get('allocation_count_bit3') or 0))} | {f(r.get('zero_bit_dimension_fraction') or 0):.4f} |"
        for r in pareto if r.get('allocation_count_bit0') not in (None, '')
    )
    dom_rows = []
    for r in domain:
        if r["split"] == "validation" and r["stratum"] == "all":
            dom_rows.append(f"| {r['domain']} | `{r['method']}` | {f(r['mean']):.6f} | {f(r['p90']):.6f} | {f(r['max']):.6f} |")
    dom_md = "\n".join(dom_rows)

    rare_rows = []
    for method in [r["method"] for r in pareto]:
        vals = [r for r in domain if r["method"] == method and r["split"] == "validation" and r["stratum"] == "any_probe_singleton"]
        maj = [r for r in domain if r["method"] == method and r["split"] == "validation" and r["stratum"] == "majority_unseen_union"]
        rare_rows.append(
            f"| `{method}` | {sum(f(r['mean']) for r in vals)/len(vals):.6f} | {max(f(r['mean']) for r in vals):.6f} | {sum(f(r['mean']) for r in maj)/len(maj):.6f} | {max(f(r['mean']) for r in maj):.6f} |"
        )
    rare_md = "\n".join(rare_rows)

    oracle16 = [r for r in oracle if r["topk"] == "16"]
    oracle_rows = []
    for bits in ("1", "2"):
        vals = [f(r["mean_error_energy_fraction_removed"]) for r in oracle16 if r["bits"] == bits]
        oracle_rows.append(f"| {bits} | {sum(vals)/len(vals):.6f} | {min(vals):.6f} | {max(vals):.6f} | {16/128:.6f} |")
    oracle_md = "\n".join(oracle_rows)
    jac_md = "\n".join(
        f"| {dom} | {jac['correlations'][dom]['pearson_log']:.6f} | {jac['correlations'][dom]['spearman']:.6f} | {jac['correlations'][dom]['n']} |"
        for dom in ("english", "math", "russian", "pooled")
    )

    codec_diag = audit.get("codec_diagnostics", {})
    diag_md = "\n".join(
        f"| `{k}` | {v['deployment_bf16_roundtrip_rel_l2_mean']:.6f} | {v['deployment_bf16_roundtrip_rel_l2_p99']:.6f} | {v['deployment_bf16_roundtrip_rel_l2_max']:.6f} |"
        for k, v in sorted(codec_diag.items())
    )

    gram = sens["global_spectrum"]
    cross = sens["cross_head"]
    fg = sens["functional_gain_calibration"]
    trace = sens["trace"]
    artifact = export["artifact_sha256"]

    report = f"""# Phase 6 — Projection-Sensitive PLE Transform Coding

## Вердикт

{verdict}

Предварительно зафиксированный промежуточный gate: validation mean ≤ **0.3186304** (20% reduction от 0.398288), worst-domain mean ≤ **0.423980**, worst position ≤ **0.638008**, при physical size ≤2.9 GB. Это не end-to-end quality evidence.

Лучший transform codec без correction по validation mean: `{best_uncorrected['method']}` — **{f(best_uncorrected['validation_mean']):.6f}**. Лучший метод overall: `{best['method']}` — **{f(best['validation_mean']):.6f}**. Frozen PR #19 rank16 control: **{f(rank['validation_mean']):.6f}**.

## Sensitivity decomposition

Размеры projection matrices: key `{sens['projection_shapes']['key']}`, value `{sens['projection_shapes']['value']}`, concatenated `{sens['projection_shapes']['concatenated']}`. Combined linear metric использует `P^T P`, но не является exact nonlinear output loss.

- combined trace **{trace['combined']:.6f}**; key fraction **{trace['key_fraction']:.4f}**, value fraction **{trace['value_fraction']:.4f}**;
- global top16 projection energy fraction **{gram['energy_fraction_by_k']['16']:.6f}** против uniform 16/2048 = **0.007812**;
- within-head mean top16 eigenvalue fraction **{sens['per_head_top16_eigenvalue_fraction_mean']:.6f}** против uniform 16/128 = **0.125000**;
- within-head Frobenius fraction **{cross['within_head_frobenius_fraction']:.6f}**, cross-head fraction **{cross['cross_head_frobenius_fraction']:.6f}**.

Concentration global eigenvectors по heads показывает, доступна ли sensitivity для independent per-head transforms:

| topk | mean max-head energy | enrichment vs uniform 1/16 | min max-head energy | mean top2-head energy |
|---:|---:|---:|---:|---:|
"""
    for c in cross["global_eigenvector_head_concentration"]:
        report += f"| {c['topk']} | {c['mean_max_head_energy_fraction']:.6f} | {c.get('mean_max_head_enrichment_over_uniform', c['mean_max_head_energy_fraction'] / (1/16)):.3f}x | {c['min_max_head_energy_fraction']:.6f} | {c['mean_top2_head_energy_fraction']:.6f} |\n"
    report += f"""

Global 2048-dimensional transform нельзя применять бесплатно к independent random-access rows: каждая physical row имеет только 128 dimensions, а остальные 15 heads являются другими rows и недоступны при lookup одной строки. Поэтому implementable transform является block-diagonal per-head transform. Cross-head interactions могут влиять на output error, но не дают legal joint coding basis без нарушения random-access semantics. Uniform baseline для max-head energy — 1/16=0.0625. Для top16 global eigenvectors measured mean max-head energy составляет {cross["global_eigenvector_head_concentration"][2]["mean_max_head_energy_fraction"]:.6f} ({cross["global_eigenvector_head_concentration"][2]["mean_max_head_enrichment_over_uniform"]:.3f}x baseline), а mean top2-head energy только {cross["global_eigenvector_head_concentration"][2]["mean_top2_head_energy_fraction"]:.6f}; то есть concentration умеренная, но dominant head всё равно содержит лишь около 10% direction energy, поэтому per-head transform не может точно представить global sensitive directions.

Calibration functional gain для Scalar errors:

| bits | Pearson log corr | Spearman corr | mean gain | p10/p90 gain |
|---:|---:|---:|---:|---:|
"""
    for bits in ("1", "2"):
        x = fg[bits]
        report += f"| {bits} | {x['pearson_log_predicted_vs_measured']:.6f} | {x['spearman_predicted_vs_measured']:.6f} | {x['effective_output_gain_over_projection_energy_mean']:.6g} | {x['effective_output_gain_over_projection_energy_p10']:.6g}/{x['effective_output_gain_over_projection_energy_p90']:.6g} |\n"
    report += f"""

Это population-level approximation связи `e^T(P^T P)e` с measured nonlinear gated output error. Оно используется для диагностики, не для validation selection.

Directional finite-difference Jacobian probe при fixed hidden state и position даёт более чистую проверку local sensitivity. Correlation между `sqrt(d^T P^T P d)` и measured directional output norm:

| domain | Pearson log | Spearman | n |
|---|---:|---:|---:|
{jac_md}

Внутри fixed positions correlation высокая, то есть projection sensitivity реально связана с local output Jacobian. Более слабая/negative population correlation выше не опровергает local sensitivity, но показывает, что projection-only metric недостаточен для cross-position prediction: hidden-state gains, nonlinear gating и context variation могут менять effective sensitivity. Это interpretation, не separately measured mechanism.

## Oracle curves

Mean fraction of within-head projection-weighted quantization error, removed by exact protection of top16 sensitive directions; cross-head terms omitted by construction:

| bits | mean | worst head | best head | uniform-random baseline |
|---:|---:|---:|---:|---:|
{oracle_md}

Полные curves по k=1..128: `results/phase6/ple_sensitive_coding/ORACLE_CURVES.csv`. Oracle является upper/diagnostic curve, не доказательством implementable codec: защита directions всё равно должна быть оплачена bits/metadata.

## Equal-byte Pareto

Все candidates используют fixed row payload **18 bytes/row**: 2 bytes BF16 scale + exactly 128 fixed-width bitpacked scalar indices. Shared transforms, means, codebooks, allocations и row-range table добавлены в metadata. `input mean` — ошибка concatenated embedding после decode и после correction, если correction применяется.

| method | total GB | metadata bytes | adapter bytes | input mean | output mean | worst domain mean | worst position | probe-singleton mean | gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
{pareto_md}

Compact residual control: rank16 correction снижает mean на **{scalar_correction_delta:.6f}** для Scalar1 и на **{sens_correction_delta:.6f}** для `sensitivity_mixed`. В этом screen эффективность correction не зависит от специального sensitive transform; выбор codec главным образом меняет исходную ошибку.

`sensitive_rank1perhead` — compact correction с frozen measurement subspace: top1 sensitivity eigenvector на каждый head, затем calibration-only training только coefficient matrix `u`. Для `sensitivity_mixed` этот subspace уже amortized в stored transform matrix, поэтому additional bytes считаются только для `u`; для Scalar1 `v` тоже учитывается в adapter bytes. Это не symmetric direction-only scaling: output rows `u` свободны и могут проецировать correction вне исходной sensitive direction.

## Bit allocation

Counts суммированы по всем 16×128 dimensions. 0-bit dimensions восстанавливаются только через shared coefficient mean и ниже явно валидируются на domain/rare strata; это не скрытое бесплатное удаление.

Важное бюджетное ограничение: oracle говорит о top16 directions на каждый head, то есть 256 directions суммарно. Но при average rate 1 bit/row-dimension каждая extra bit сверх 1 должна быть оплачена zero-bit dimension. В measured `sensitivity_mixed` allocation enhanced-precision directions дают только **{sens_extra_bits}** extra bits при **{sens_zero_bits}** zero-bit dimensions; этого недостаточно для exact protection всех 256 oracle directions. Поэтому oracle curve является диагностикой concentration, а не реалистичным equal-byte codec.

| method | 0-bit | 1-bit | 2-bit | 3-bit | zero fraction |
|---|---:|---:|---:|---:|---:|
{alloc_md}

## Deployment transform roundtrip

BF16 rounding делает stored matrices не идеально orthogonal. Measured unquantized roundtrip error на split-independent random rows:

| codec | mean rel L2 | p99 | max |
|---|---:|---:|---:|
{diag_md}

## Validation по доменам

| domain | method | mean | p90 | max |
|---|---|---:|---:|---:|
{dom_md}

## Rare/unseen strata

| method | probe-singleton mean | worst domain singleton | majority-unseen mean | worst domain unseen |
|---|---:|---:|---:|---:|
{rare_md}

## Physical accounting

{phys['row_payload_formula']}. Random access: {phys['random_access']}. Codec reproduction bundle: `{phys['codec_params_artifact']}`, SHA256 `{phys['codec_params_artifact_sha256']}`, {phys['codec_params_artifact_bytes']} bytes. Full exact accounting: `results/phase6/ple_sensitive_coding/PHYSICAL_ACCOUNTING.json`. Reference row format implemented in `pack_row_payload`/`unpack_row_payload` (2-byte little-endian BF16 scale + 16 index bytes).

Важно: artifact `TRANSFORM_CODEC_PARAMS.npz` является reproduction bundle и может содержать diagnostic values сверх minimal deployment metadata; physical accounting считает minimal required metadata по allocation tables, а не размер debug NPZ.

Fixed byte-aligned 18 bytes/row conservative format не использует весь slack до 2.9 GB: примерно 19–20 MB остаются unspent. Это не скрытое хранение информации; fractional cross-row bitstream или larger residual corrections были бы отдельными candidates и не включены в predeclared screen.

## Frozen PR #19 adapter export

Artifact: `results/phase6/ple_sensitive_coding/PHASE5_FROZEN_ADAPTERS_BF16.npz`, SHA256 `{artifact}`. Export содержит exact BF16 bit layout, tensor hashes, semantics и GPU validation specification в `research/phase6/ple_sensitive_coding/GPU_VALIDATION_SPEC.md`.

## Ограничения

1. Нет controlled end-to-end runtime и нет compensated KLD/PPL/top-1 agreement. Вердикт end-to-end остаётся INCONCLUSIVE.
2. Metric — bounded first-injection gated PLE-output error, а не full model quality.
3. Random-row codec fitting sample: 1024 rows/head; это split-independent deterministic sample, не validation selection. Validation union overlap: {audit['codec_random_rows']['validation_union_overlap_count']} rows ({audit['codec_random_rows']['validation_union_overlap_fraction_of_random_sample']:.4%} of random sample); overlap измерен и не фильтровался.
4. Projection Gram не учитывает exact nonlinear normalization/gating; functional gain является calibration diagnostic.
5. 0-bit dimensions validated explicitly, но означают reconstruction through shared coefficient mean и могут быть unsafe для rare rows даже при хорошем mean.
6. Transform matrices в BF16 не идеально orthogonal; roundtrip error измерен выше.
7. `original_centered_*` identity control добавлен как diagnostic ablation после первого screen, чтобы отделить effect of mean/codebook от rotation; он не использовался для fitting или изменения predeclared gate.

## Команды воспроизведения

```bash
python3 -m pip install -r experiments/phase6/ple_sensitive_coding/requirements.txt
python3 experiments/phase5/ple_compensation/extract_functional_teacher.py --seq-len 256 --workers 48
python3 experiments/phase6/ple_sensitive_coding/fetch_random_rows.py
python3 experiments/phase6/ple_sensitive_coding/export_phase5_adapters.py
python3 experiments/phase6/ple_sensitive_coding/analyze_sensitivity.py
python3 experiments/phase6/ple_sensitive_coding/analyze_functional_jacobian.py
python3 experiments/phase6/ple_sensitive_coding/run_transform_screen.py
python3 experiments/phase6/ple_sensitive_coding/validate_phase6_results.py
python3 experiments/phase6/ple_sensitive_coding/write_phase6_report.py
PYTHONPATH=.:src pytest -q
```

## Pinned inputs

- Model: `{audit.get('pinned_model', 'Qwen/Qwen4-35B-A3B')}` revision `{audit.get('pinned_revision', 'e45bb9529f2e6c3f4c2c91984926a3e1619f296d')}`.
- Teacher archive: `{audit.get('teacher_archive', 'data/phase5/ple_compensation/teacher_activations_s256_all.npz')}`, SHA256 `{audit.get('teacher_archive_sha256', 'unrecorded')}`.
- Random rows artifact: `{audit.get('random_rows_artifact', 'data/phase6_random_rows.npz')}`, SHA256 `{audit.get('random_rows_artifact_sha256', 'unrecorded')}`.

## Evidence labels

- **MEASURED:** real checkpoint weights/rows, bounded teacher activation evaluation, artifact hashes.
- **PROJECTED:** full-table physical bytes для 160,003,584 rows.
- **ANALYTICAL:** Gram/eigen/block decomposition.
- **SURROGATE/BLOCKED:** любой вывод о end-to-end KLD/PPL.
"""

    decision = f"""# Phase 6 — Projection-Sensitive PLE Transform Coding: DECISION

## Вердикт

{verdict}

## Количественное основание

- Лучший transform codec без correction: `{best_uncorrected['method']}` validation mean **{f(best_uncorrected['validation_mean']):.6f}**, worst-domain **{f(best_uncorrected['validation_worst_domain_mean']):.6f}**, worst position **{f(best_uncorrected['validation_max_position']):.6f}**.
- Исходный Scalar1: validation mean **{f(by['scalar1']['validation_mean']):.6f}**.
- Frozen PR #19 rank16 control: validation mean **{f(rank['validation_mean']):.6f}**, worst-domain **{f(rank['validation_worst_domain_mean']):.6f}**, worst position **{f(rank['validation_max_position']):.6f}**.
- Уменьшение mean от rank16 correction на Scalar1: **{scalar_correction_delta:.6f}**; на sensitivity-mixed codec: **{sens_correction_delta:.6f}**. Это разделяет эффект самого codec и generic downstream correction.
- Sensitivity-aware codec лучше random control: uniform **{sens_uniform_beats_random}**, mixed **{sens_mixed_beats_random}**; sensitivity-mixed улучшает worst-position tail относительно random control: **{sens_tail_improves}**.
- Centered original-coordinate control mean **{f(by["original_centered_uniform"]["validation_mean"]):.6f}** vs random orthogonal **{f(by["random_orth_uniform"]["validation_mean"]):.6f}**, sensitivity uniform **{f(by["sensitivity_uniform"]["validation_mean"]):.6f}**, sensitivity mixed **{f(by["sensitivity_mixed"]["validation_mean"]):.6f}**.
- Sensitive rank1/head correction: Scalar1 mean **{f(by["scalar1_plus_sensitive_rank1perhead"]["validation_mean"]):.6f}**, sensitivity-mixed mean **{f(by["sensitivity_mixed_plus_sensitive_rank1perhead"]["validation_mean"]):.6f}**. Это один прямой test rank-16 correction с measurement subspace, restricted to top1 sensitivity eigenvector per head; он слабее generic rank16 и ухудшает Scalar1 worst-domain p90 до **{f(by["scalar1_plus_sensitive_rank1perhead"]["validation_worst_domain_p90"]):.6f}** против **{f(by["scalar1"]["validation_worst_domain_p90"]):.6f}**.
- Предварительно зафиксированный 20% gate mean threshold: **0.3186304**; any pass **{gate_any}**, uncorrected pass **{gate_uncorrected}**, correction-combination pass **{gate_corrected}**.
- Лучший метод overall: `{best['method']}` validation mean **{f(best['validation_mean']):.6f}**.
- Global top16 projection energy fraction: **{gram['energy_fraction_by_k']['16']:.6f}** vs uniform **0.007812**; within-head mean top16 eigenvalue fraction **{sens['per_head_top16_eigenvalue_fraction_mean']:.6f}** vs uniform **0.125000**.
- Cross-head Frobenius fraction: **{cross['cross_head_frobenius_fraction']:.6f}**; это доля cross-block matrix interactions, а не direct quality share. Она показывает, что global sensitivity не сосредоточена в independent per-head blocks.

## GO/NO-GO/INCONCLUSIVE

| вопрос | verdict | причина |
|---|---|---|
| End-to-end GO | **INCONCLUSIVE** | нет controlled runtime KLD/PPL compensated measurements |
| Scaling transform coding без end-to-end validation | **{'INCONCLUSIVE — local gate passed' if gate_uncorrected else 'NO-GO по predeclared local gate'}** | uncorrected gate: {gate_uncorrected}; correction-combination gate: {gate_corrected} |
| Sensitivity-aware direction protection как гипотеза | **INCONCLUSIVE** | oracle/sensitivity неоднородны, но implementable equal-byte codec должен доказать functional gain |
| GPU validation следующим шагом | **только frozen rank16 candidate из PR #19** | transform codecs не масштабировать после failed gate; использовать exported artifacts без retraining validation |

## Рекомендация

Не заявлять end-to-end качество. Передать GPU-агенту `PHASE5_FROZEN_ADAPTERS_BF16.npz`, `TRANSFORM_CODEC_PARAMS.npz`, `PHYSICAL_ACCOUNTING.json` и `GPU_VALIDATION_SPEC.md`. Поскольку local gate не passed, не масштабировать transform coding дальше без нового математического обоснования; GPU validation имеет смысл прежде всего для frozen rank16 candidate из PR #19, а не для rejected sensitivity codec.

Подробный report: `PLE_TRANSFORM_CODEC.md`.
"""
    RESEARCH.mkdir(parents=True, exist_ok=True)
    (RESEARCH / "PLE_TRANSFORM_CODEC.md").write_text(report, encoding="utf-8")
    (RESEARCH / "DECISION.md").write_text(decision, encoding="utf-8")
    print(json.dumps({"wrote": ["PLE_TRANSFORM_CODEC.md", "DECISION.md"], "best": best["method"], "gate_any": gate_any}))


if __name__ == "__main__":
    main()
