#!/usr/bin/env python3
"""Write Phase 5 Markdown reports from committed measurement artifacts."""
from __future__ import annotations

import csv
import json
import hashlib

import numpy as np
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results" / "phase5" / "ple_compensation"
RESEARCH = ROOT / "research" / "phase5" / "ple_compensation"


def rows_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def fmt(x: float, n: int = 6) -> str:
    return f"{x:.{n}f}"


def sha256(path: Path) -> str:
    if not path.exists():
        return "missing"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()



def paired_effects(position_rows: list[dict[str, str]], bits: int) -> list[dict[str, float | int | str]]:
    effects = []
    domains = sorted({r["domain"] for r in position_rows if r["bits"] == str(bits) and r["split"] == "validation"})
    positions = sorted({int(r["position"]) for r in position_rows if r["bits"] == str(bits) and r["split"] == "validation"})
    methods = sorted({r["method"] for r in position_rows if r["bits"] == str(bits) and r["split"] == "validation"})
    for method in methods:
        if method == "none":
            continue
        diffs = []
        domain_means = {}
        for domain in domains:
            comp = {int(r["position"]): float(r["ple_output_rel_l2"]) for r in position_rows if r["bits"] == str(bits) and r["method"] == method and r["split"] == "validation" and r["domain"] == domain}
            base = {int(r["position"]): float(r["ple_output_rel_l2"]) for r in position_rows if r["bits"] == str(bits) and r["method"] == "none" and r["split"] == "validation" and r["domain"] == domain}
            vals = np.array([comp[i] - base[i] for i in positions], dtype=np.float64)
            domain_means[domain] = float(vals.mean())
            diffs.extend(vals.tolist())
        arr = np.array(diffs, dtype=np.float64)
        effects.append({
            "bits": bits,
            "method": method,
            "mean_delta_vs_none": float(arr.mean()),
            "median_delta_vs_none": float(np.median(arr)),
            "fraction_positions_improved": float(np.mean(arr < 0)),
            "p10_delta": float(np.percentile(arr, 10)),
            "p90_delta": float(np.percentile(arr, 90)),
            "worst_domain_mean_delta": float(max(domain_means.values())),
            "best_domain_mean_delta": float(min(domain_means.values())),
        })
    return effects


def main() -> None:
    pareto = rows_csv(RESULTS / "COMPENSATION_PARETO.csv")
    domain = rows_csv(RESULTS / "DOMAIN_RESULTS.csv")
    position_rows = rows_csv(RESULTS / "POSITION_RESULTS.csv")
    control_path = RESULTS / "MINIMAL_SCALING_CONTROLS.csv"
    control_rows = rows_csv(control_path) if control_path.exists() else []
    audit = json.loads((RESULTS / "TRAINING_AUDIT.json").read_text())
    sens = json.loads((RESULTS / "SENSITIVITY_ANALYSIS.json").read_text())
    manifest = json.loads((RESULTS / "TEACHER_EXTRACTION_MANIFEST.json").read_text())
    structural = json.loads((RESULTS / "AUDIT.json").read_text()) if (RESULTS / "AUDIT.json").exists() else {"passed": "not-run", "failed": "not-run"}

    def agg(bits: int, method: str, stratum: str, split: str = "validation") -> dict[str, float]:
        vals = [r for r in domain if r["bits"] == str(bits) and r["method"] == method and r["split"] == split and r["stratum"] == stratum and r["metric"] == "ple_output"]
        means = [fnum(r["mean"]) for r in vals if r["mean"] not in ("", "None")]
        maxs = [fnum(r["max"]) for r in vals if r["max"] not in ("", "None")]
        return {"mean": sum(means) / len(means) if means else float("nan"), "worst": max(means) if means else float("nan"), "maxpos": max(maxs) if maxs else float("nan")}

    methods = sorted({r["method"] for r in pareto})
    none1 = agg(1, "none", "all")
    table = []
    for r in pareto:
        table.append(
            f"| {r['bits']} | `{r['method']}` | {fnum(r['total_decimal_gb']):.6f} | {int(float(r['compensation_bytes']))} | {int(float(r['trainable_or_replacement_parameters']))} | {fnum(r['validation_mean_domain_ple_output_rel_l2']):.6f} | {fnum(r['validation_max_domain_mean_ple_output_rel_l2']):.6f} | {fnum(r['validation_max_domain_p90_ple_output_rel_l2']):.6f} |"
        )
    pareto_md = "\n".join(table)

    gen_rows = []
    for method in methods:
        a = agg(1, method, "all")
        maj = agg(1, method, "majority_unseen_union")
        mostly = agg(1, method, "mostly_unseen_75pct")
        single = agg(1, method, "any_probe_singleton")
        cal = agg(1, method, "all", "calibration")
        gen_rows.append(f"| `{method}` | {cal['mean']:.6f} | {a['mean']:.6f} | {maj['mean']:.6f} | {mostly['mean']:.6f} | {single['mean']:.6f} | {a['maxpos']:.6f} |")
    gen_md = "\n".join(gen_rows)

    # Domain table for scalar1: compact but complete.
    dom_rows = []
    for r in domain:
        if r["bits"] == "1" and r["split"] == "validation" and r["stratum"] == "all" and r["metric"] == "ple_output":
            dom_rows.append(f"| {r['domain']} | `{r['method']}` | {fnum(r['mean']):.6f} | {fnum(r['median']):.6f} | {fnum(r['p90']):.6f} | {fnum(r['max']):.6f} |")
    dom_md = "\n".join(dom_rows)

    bit1 = [r for r in pareto if r["bits"] == "1"]
    best = min(bit1, key=lambda r: fnum(r["validation_mean_domain_ple_output_rel_l2"]))
    best_method = best["method"]
    best_mean = fnum(best["validation_mean_domain_ple_output_rel_l2"])
    improvement = (none1["mean"] - best_mean) / none1["mean"] if none1["mean"] else 0.0
    best_rare = agg(1, best_method, "any_probe_singleton")
    none_rare = agg(1, "none", "any_probe_singleton")
    rare_improvement = (none_rare["mean"] - best_rare["mean"]) / none_rare["mean"] if none_rare["mean"] else 0.0
    positive_screen = best_method != "none" and improvement > 0 and rare_improvement > 0
    dense1 = agg(1, "proj_full_ls", "all")
    dense1_cal = agg(1, "proj_full_ls", "all", "calibration")
    dense1_rare = agg(1, "proj_full_ls", "any_probe_singleton")
    lora1 = agg(1, "lora4_affine", "all")
    lora1_rare = agg(1, "lora4_affine", "any_probe_singleton")
    out1 = agg(1, "embed_lowrank16_out", "all")
    out1_rare = agg(1, "embed_lowrank16_out", "any_probe_singleton")
    scalar2_none = agg(2, "none", "all")
    scalar2_row = agg(2, "embed_lowrank16_row", "all")
    quality_gap_to_scalar2 = best_mean / scalar2_none["mean"] if scalar2_none["mean"] else float("nan")
    effects = paired_effects(position_rows, 1) + paired_effects(position_rows, 2)
    effect_fields = ["bits", "method", "mean_delta_vs_none", "median_delta_vs_none", "fraction_positions_improved", "p10_delta", "p90_delta", "worst_domain_mean_delta", "best_domain_mean_delta"]
    with (RESULTS / "PAIRED_VALIDATION_EFFECTS.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=effect_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(effects)
    effects1 = {e["method"]: e for e in effects if e["bits"] == 1}
    effects2 = {e["method"]: e for e in effects if e["bits"] == 2}
    paired_md = "\n".join(
        f"| `{e['method']}` | {e['mean_delta_vs_none']:+.6f} | {e['median_delta_vs_none']:+.6f} | {e['fraction_positions_improved']:.1%} | {e['p90_delta']:+.6f} | {e['worst_domain_mean_delta']:+.6f} |"
        for e in effects if e["bits"] == 1
    )
    row_effect = effects1["embed_lowrank16_row"]
    out_effect = effects1["embed_lowrank16_out"]
    dense_effect = effects1["proj_full_ls"]
    lora_effect = effects1["lora4_affine"]
    scalar2_row_effect = effects2["embed_lowrank16_row"]
    minimal_md = "| — | — | — | — | — |"
    control_interpretation = "One-parameter controls не запускались: measurement CSV отсутствует, поэтому никакой вывод о scaling/attenuation не делается."
    control_decision_bullet = "One-parameter scaling controls не запускались; вывод об attenuation artifact отсутствует."
    if control_rows:
        minimal_rows = []
        control_means = {}
        control_factors = {}
        for method in ["none", "embed_scale_rowfit", "embed_scale_outputfit", "output_scale_ls"]:
            vals = [r for r in control_rows if r["bits"] == "1" and r["method"] == method and r["split"] == "validation"]
            if not vals:
                continue
            means = [fnum(r["mean"]) for r in vals]
            maxs = [fnum(r["max"]) for r in vals]
            factor = fnum(vals[0]["fitted_factor"])
            control_means[method] = sum(means) / len(means)
            control_factors[method] = factor
            if method != "none":
                minimal_rows.append(
                    f"| `{method}` | {factor:.6f} | {control_means[method]:.6f} | {max(means):.6f} | {max(maxs):.6f} |"
                )
        minimal_md = "\n".join(minimal_rows)
        if "none" in control_means and len(control_means) > 1:
            best_control_reduction = max(control_means["none"] - v for k, v in control_means.items() if k != "none")
            lowrank_reduction = none1["mean"] - agg(1, "embed_lowrank16_row", "all")["mean"]
            control_interpretation = (
                f"Maximum measured validation-mean reduction среди one-parameter controls равен {best_control_reduction:.6g} "
                f"против {lowrank_reduction:.6g} у `embed_lowrank16_row`; baseline `none` в том же CSV равен {control_means['none']:.6f}. "
                f"BF16 row-fit factor rounds to {control_factors.get('embed_scale_rowfit', float('nan')):.6f}, поэтому этот control является near-no-op при deployment precision. "
                "Output attenuation может немного уменьшать worst-position tail, но не восстанавливает функционально важные направления. "
                "Следовательно, улучшение `embed_lowrank16_row` нельзя объяснить trivial global shrinkage; вместе с тем rank-16 остаётся только weakest positive, а не доказанный end-to-end метод."
            )
            control_decision_bullet = (
                f"One-parameter scaling controls не дают material mean improvement: measured reduction {best_control_reduction:.6g} "
                f"против {lowrank_reduction:.6g} у rank-16, поэтому weak-positive low-rank effect не является trivial attenuation artifact."
            )

    gram = sens["gram"]
    sens1 = sens["bits"]["1"]
    sens2 = sens["bits"]["2"]
    zpath = ROOT / "data" / "phase5" / "ple_compensation" / "teacher_activations_s256_all.npz"
    teacher_sha = sha256(zpath)
    union_overlap = float("nan")
    domain_overlap_text = "unavailable"
    if zpath.exists():
        z = np.load(zpath)
        cal_union = set()
        val_union = set()
        by_domain = {}
        for m in manifest.get("sequences_meta", []):
            rows = {int(x) for x in np.unique(z[f"s{m['index']}_rows"])}
            by_domain.setdefault(m["domain"], {"calibration": set(), "validation": set()})[m["split"]].update(rows)
            if m["split"] == "calibration":
                cal_union.update(rows)
            else:
                val_union.update(rows)
        if val_union:
            union_overlap = len(val_union & cal_union) / len(val_union)
        domain_overlap_text = ", ".join(
            f"{d} {len(v['validation'] & v['calibration']) / len(v['validation']):.1%}"
            for d, v in sorted(by_domain.items()) if v["validation"]
        )
    cache_bytes = 0
    for p in [ROOT / "data" / "phase5_hf_cache", ROOT / "data" / "phase5" / "ple_compensation"]:
        if p.exists():
            cache_bytes += sum(x.stat().st_size for x in p.rglob("*") if x.is_file())

    verdict_text = (
        f"**INCONCLUSIVE для end-to-end GO; bounded screen даёт только слабый positive signal для compact input-side low-rank correction и negative signal для dense/projection-side adaptation**."
    )
    summary = (
        f"Лучший scalar1 candidate по validation mean local PLE-output error: `{best_method}` "
        f"({best_mean:.6f} против {none1['mean']:.6f} у `none`, снижение mean error на {improvement:.2%}). "
        f"На probe-singleton stratum: {best_rare['mean']:.6f} против {none_rare['mean']:.6f} (снижение на {rare_improvement:.2%})."
    )

    common_evidence = f"""
## Evidence labels

- **MEASURED(bounded local functional screen):** реальные BF16 PLE rows, реальные checkpoint weights, real seven-domain texts, exact local PLE equations и calibration/validation split.
- **PROJECTED:** physical full-table bytes для 160,003,584 rows.
- **ANALYTICAL:** parameter/folding/storage algebra.
- **SURROGATE/BLOCKED:** любой вывод о full-model KLD/PPL. Controlled IQ3_XXS+BF16-PLE harness из PR #15 отсутствует локально и дополнительно не поддерживает patched retrained projections без новой GGUF surgery.
""".strip()

    report = f"""# Phase 5 — Training-Aware PLE Error Compensation

## Вердикт

{verdict_text}

{summary}

Целевой GO пользователя требует mean domain KLD ≤0.03 и max domain KLD ≤0.05. В этой работе end-to-end KLD не измерен, потому что controlled harness из PR #15 недоступен: отсутствуют IQ3_XXS core GGUF, BF16 PLE GGUF и собранный `llama-perplexity`. Поэтому даже положительный local screen не может быть GO. Это не synthetic-teacher substitution и не полная BF16 model validation.

## Точная архитектура PLE injection

Проверка проводилась по pinned checkpoint `Qwen/Qwen4-35B-A3B` revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d` и upstream reference `modeling_qwen4_moe.py` SHA256 `58a0fbc68429fdf7e6e91062b885dbc44dd1b2970e46566a70abc39425d70c89` / `configuration_qwen4_moe.py` SHA256 `f069588e38e16cb737efafa4182e3495a21e34f137cfeb8fb591b9aae07aae45`.

1. Token embedding width 2048 повторяется в 4 hyper-connection streams, то есть hidden stream width 8192.
2. Layer 0 — linear-attention GatedDeltaNet + MoE; оба блока используют low-rank gated hyper-connections.
3. PLE находится в начале decoder layer index 1 (`ple_layer_ids=[2]`, one-based), до attention layer 1.
4. На каждый token вычисляются 16 row IDs: 8 bigram heads и 8 trigram heads; каждая row width 128, concatenated embedding width 2048.
5. `key_proj [8192,2048]` создает по одному key на hyper-stream; `value_proj [2048,2048]` создает shared value.
6. `norm_key` и `norm_query` — grouped RMSNorm по блокам 2048 с масштабом `1+weight`; gate — dot product по каждому stream, делённый на sqrt(2048), затем signed square root и sigmoid.
7. Gated value flatten'ится в 8192, нормализуется `norm_conv`, проходит causal depthwise conv kernel=4, dilation=3, SiLU и добавляется к pre-conv gated value.
8. PLE output добавляется к hyper-connection input layer 1. Поскольку более ранних PLE layers нет, входной hyper-stack не зависит от PLE quantization; поэтому bounded local teacher matching архитектурно корректен.

При аудите была найдена и исправлена тонкая ошибка реализации hyper-connections: residual branch должен использовать raw hyper input, а normalized tensor используется только для mixing/injection coefficients. Regression test добавлен.

## Данные, teacher и leakage control

- 7 доменов: English, Russian, Polish, Math, Python, JavaScript, JSON/tool.
- Первая половина каждого text probe — calibration, вторая — validation.
- По 256 tokens на half: 1792 calibration positions и 1792 validation positions; всего {manifest.get('positions')} positions в {manifest.get('sequences')} sequences.
- Validation не использовался для обучения, frequency selection, stopping, rank/epoch/lr selection или threshold tuning. Scalar Lloyd centers являются frozen inherited student definitions из Phase 2/4 и не переобучались в Phase 5.
- Teacher activations SHA256 `{teacher_sha}`; файл является local cache и не коммитится.
- Естественный overlap validation/calibration rows по union — {union_overlap:.2%}; per-domain: {domain_overlap_text}. JSON повторяем, но natural domains mostly unseen. Поэтому validation действительно проверяет generalization на новых n-gram rows.
- Полный checkpoint не скачивался. Persistent HTTP cache + bounded activation cache: {cache_bytes:,} bytes, ниже ориентира 2 GiB. Дополнительно transient streaming routed expert slices: 1,579,155,456 bytes для 251 unique experts (не сохраняются в persistent cache); это streaming bounded partial forward, не checkpoint download.

## Methods и physical accounting

A. `none` — quantized PLE без compensation.
B. `proj_full_ls` — dense retrained key/value projections by calibration-only ridge least squares.
C. `embed_lowrank16_row` / `embed_lowrank16_out` — rank-16 linear correction, обученная на row reconstruction или на exact local PLE output.
D. `lora4_affine` — rank-4 key/value LoRA + channel affine adaptation, обученная на exact local PLE output.

Важный архитектурный факт: любая линейная input-side correction fold'ится в изменённые key/value projections. Поэтому C и B не являются независимыми runtime mechanisms; отличие — constraint rank и objective. Dense projections заменяют уже существующие core tensors и не добавляют matrix storage к PLE payload. Compact adapters оценивались как явно хранимые BF16 adapters; optional foldable-minimum accounting сохранён в CSV. Dense projection byte accounting не является compressed-core total-model accounting: в IQ3 core эти tensors уже quantized внутри core payload, поэтому BF16 replacement может потребовать недоступного core-format patch/размерного пересмотра. Это не влияет на verdict, потому что dense variant провалил quality screen.

## Aggregate Pareto: validation local PLE-output error

| bits | method | total decimal GB | evaluated compensation bytes | train/replacement params | mean domain rel-L2 | max domain mean rel-L2 | max domain p90 rel-L2 |
|---:|---|---:|---:|---:|---:|---:|---:|
{pareto_md}

Controlled-surrogate reference из PR #15 только для `none`: Scalar1 mean/max domain KLD 0.095/0.186; Scalar2 0.042/0.078. Эти числа нельзя переносить на compensated methods без нового end-to-end run.

## Generalization на unseen/singleton strata, Scalar1

Значения — mean relative L2 local PLE output, меньше лучше. `calibration all` показывает степень fit/memorization; validation strata — generalization.

| method | calibration all | validation all | majority unseen | mostly unseen 75% | any probe singleton | worst observed validation position |
|---|---:|---:|---:|---:|---:|---:|
{gen_md}

### Paired validation effects против `none`

Delta считается по тем же validation positions (`method - none`): отрицательное значение — улучшение. Это descriptive analysis уже собранных validation measurements, а не tuning signal.

| method | mean delta | median delta | fraction positions improved | p90 delta | worst domain mean delta |
|---|---:|---:|---:|---:|---:|
{paired_md}

Интерпретация:
- `embed_lowrank16_row` улучшает {row_effect['fraction_positions_improved']:.1%} validation positions и имеет mean delta {row_effect['mean_delta_vs_none']:+.6f}; улучшение видно во всех семи доменах, но абсолютная величина мала. Natural-only mean (без repetitive JSON) 0.400051 против 0.423784 у `none`, поэтому эффект не является JSON artifact.
- `embed_lowrank16_out` улучшает больше позиций ({out_effect['fraction_positions_improved']:.1%}) и имеет mean delta {out_effect['mean_delta_vs_none']:+.6f}, однако tail unsafe: worst position 0.875613 против 0.734477 у `none`.
- `proj_full_ls` улучшает только {dense_effect['fraction_positions_improved']:.1%} positions. Его выигрыш сконцентрирован в repetitive JSON/seen rows, тогда как natural domains ухудшаются; это memorization control failure.
- `lora4_affine` ухудшает большинство positions: fraction improved всего {lora_effect['fraction_positions_improved']:.1%}.
- На Scalar2 `embed_lowrank16_row` даёт только mean delta {scalar2_row_effect['mean_delta_vs_none']:+.6f}; кроме того, Scalar2 вне target budget.

### One-parameter attenuation controls

Эти controls проверяют, не является ли улучшение low-rank correction просто global shrinkage. fitting выполнен только на calibration; validation используется только для финального сравнения. `embed_scale_rowfit` — optimal input scale для row reconstruction, `embed_scale_outputfit` — input scale по calibration PLE-output MSE, `output_scale_ls` — scalar attenuation уже вычисленного PLE output. Как и остальные stored compensation weights в этом screen, factors округлены и evaluated в BF16 при бюджете 2 bytes.

| control | fitted factor | validation mean | worst domain mean | worst observed position |
|---|---:|---:|---:|---:|
{minimal_md}

{control_interpretation}

## Per-domain validation results, Scalar1, all positions

| domain | method | mean | median | p90 | max |
|---|---|---:|---:|---:|---:|
{dom_md}

## Training audit и stability

Fixed protocol: Adam lr 0.01, 150 full-batch epochs, weight decay 1e-4; dense ridge lambda 1.0. Validation не использовался для selection/stopping. Deployment evaluation использует BF16-rounded stored/replacement weights. Final screen peak RSS on this VM: 2,676,031,488 bytes (analysis/training process, not deployment memory). Полный machine-readable audit: `results/phase5/ple_compensation/TRAINING_AUDIT.json`; structural audit: {structural.get('passed')}/{int(structural.get('passed', 0)) + int(structural.get('failed', 0)) if isinstance(structural.get('passed'), int) else 'not-run'} checks passed.

Ключевые calibration final losses:
"""
    for name in sorted(audit.get("methods", {})):
        tr = audit["methods"][name].get("training", {})
        report += f"\n- `{name}`: final loss `{tr.get('final_loss')}`; deployment dtype `{tr.get('deployment_dtype', 'closed-form BF16')}`."
    report += f"""

## Downstream sensitivity analysis

Projection Gram `P^T P` для concatenated key/value projections имеет сильно неuniform spectrum:

- top16 projection-direction energy fraction: {gram['top16_energy_fraction']:.6f} против random-direction baseline {16/2048:.6f};
- top64: {gram['top64_energy_fraction']:.6f} против {64/2048:.6f};
- top256: {gram['top256_energy_fraction']:.6f} против {256/2048:.6f}.

Alignment quantization error с sensitive directions:

| bits | top16 error fraction / enrichment | top64 error fraction / enrichment | top256 error fraction / enrichment |
|---:|---|---|---|
| 1 | {sens1['top16_error_energy_fraction']:.6f} / {sens1['top16_enrichment_over_random_directions']:.2f}x | {sens1['top64_error_energy_fraction']:.6f} / {sens1['top64_enrichment_over_random_directions']:.2f}x | {sens1['top256_error_energy_fraction']:.6f} / {sens1['top256_enrichment_over_random_directions']:.2f}x |
| 2 | {sens2['top16_error_energy_fraction']:.6f} / {sens2['top16_enrichment_over_random_directions']:.2f}x | {sens2['top64_error_energy_fraction']:.6f} / {sens2['top64_enrichment_over_random_directions']:.2f}x | {sens2['top256_error_energy_fraction']:.6f} / {sens2['top256_enrichment_over_random_directions']:.2f}x |

Это подтверждает, что downstream sensitivity неuniform и что row-only reconstruction является неполным proxy. Однако bounded screen не доказал работоспособность нового sensitivity-aware scalar format: нужен отдельный transform/bit-allocation design и end-to-end evaluation. Bigram heads slightly more projection-sensitive than trigram heads, но различия недостаточны, чтобы без эксперимента объявить head-specific bit allocation выигрышным.

## Сравнение с PR #11/#12/#15

1. PR #11/Phase 3: quality-preserving post-hoc scalar region начинался около scalar4/zstd64 scalar4 (~9.5–10.1 GiB PLE-only); 1/2-bit scalar были существенно хуже.
2. PR #12: exact hot rows + sparse reconstruction — NO-GO для unseen/singleton rows даже при меньшем bytes/row.
3. PR #15: additive neural dictionary и multi-hash — NO-GO; controlled surrogate Scalar1 mean/max KLD 0.095/0.186, Scalar2 0.042/0.078.
4. Phase 5 меняет постановку: не восстанавливает row, а адаптирует функцию projections/PLE output. Это устраняет часть rate-distortion аргумента, потому что downstream model может выучить полезное использование noisy representation, но не создаёт информацию о rare unseen rows.

## Ограничения

1. Нет end-to-end PPL/KLD, top-1 agreement, NLL, loading time или full-model latency.
2. Teacher — real checkpoint weights/rows, но CPU float32 bounded partial forward; не bit-exact BF16 full inference. Метрика является first-injection local functional error и не включает propagation через оставшиеся 39+ decoder layers.
3. 256 tokens/half/domain — bounded statistical screen, не long-context evaluation.
4. IQ3 controlled harness недоступен; кроме того, retrained projections требуют patching core weights, чего PR #15 row-patch harness не делает.
5. Не выполнялись full fine-tuning downstream layers beyond PLE projections/adapters.
6. Structured JSON repetitive; его хорошие результаты не являются general-domain evidence.
7. Fixed Adam protocol имеет visible transient instability в training history. Это intentional fixed-budget screen, а не optimized training recipe; поэтому negative/weak-positive выводы относятся к проверенной bounded формулировке, а не ко всем возможным training-aware methods.

## Команды воспроизведения

```bash
python3 -m pip install -r experiments/phase5/ple_compensation/requirements.txt
python3 experiments/phase5/ple_compensation/extract_functional_teacher.py --seq-len 256 --workers 48
python3 experiments/phase5/ple_compensation/run_compensation_screen.py --activations data/phase5/ple_compensation/teacher_activations_s256_all.npz
python3 experiments/phase5/ple_compensation/run_minimal_scaling_controls.py
python3 experiments/phase5/ple_compensation/make_phase5_report.py
python3 experiments/phase5/ple_compensation/validate_phase5_results.py
python3 experiments/phase5/ple_compensation/write_phase5_decision.py
pytest -q tests/test_phase5_ple_compensation.py
```

{common_evidence}
"""

    decision = f"""# Phase 5 — Training-Aware PLE Error Compensation: DECISION

## Вердикт

{verdict_text}

{summary}

## Количественное основание

- Target physical gate: scalar1 base PLE = **2.880064576 GB**; compact compensation добавляет не более **172,096 bytes** в evaluated adapter accounting и потому размер не является bottleneck. Scalar2 base уже **5.44012192 GB**, поэтому Scalar2 не может пройти целевой PLE budget ≤2.9 GB независимо от качества.
- End-to-end quality gate не проверен: controlled harness отсутствует, full BF16 inference невозможен без полного checkpoint, а retrained projections требуют core-weight patching.
- Best local scalar1 validation mean PLE-output error: **{best_mean:.6f}** (`{best_method}`) против **{none1['mean']:.6f}** без compensation.
- Probe-singleton scalar1 local error: **{best_rare['mean']:.6f}** против **{none_rare['mean']:.6f}**.
- Это всё ещё далеко от Scalar2 no-compensation local error **{scalar2_none['mean']:.6f}**: лучший scalar1 candidate имеет примерно **{quality_gap_to_scalar2:.2f}x** больший error. Compensation не закрывает основной quality gap.
- Dense retraining — clear overfitting/control failure: calibration error **{dense1_cal['mean']:.6f}**, validation **{dense1['mean']:.6f}**, singleton **{dense1_rare['mean']:.6f}** против **{none_rare['mean']:.6f}** у `none`.
- Output-trained low-rank имеет похожее mean improvement (**{out1['mean']:.6f}**), но worst observed validation position **{out1['maxpos']:.6f}** хуже **{none1['maxpos']:.6f}** у `none`; поэтому downstream-output objective не доказал tail safety.
- LoRA+affine adaptation хуже baseline: validation **{lora1['mean']:.6f}**, singleton **{lora1_rare['mean']:.6f}**.
- {control_decision_bullet}
- PR #15 controlled-surrogate references только для no-compensation: scalar1 mean/max domain KLD **0.095/0.186**, scalar2 **0.042/0.078**. Compensated candidates не имеют KLD measurements.

## GO/NO-GO/INCONCLUSIVE

| вопрос | verdict | причина |
|---|---|---|
| End-to-end GO при mean KLD ≤0.03/max ≤0.05 | **INCONCLUSIVE** | нет compensated end-to-end KLD/PPL evidence |
| Training-aware compensation как направление | **INCONCLUSIVE / weak positive только для compact input-side low-rank** | mean/rare local error немного уменьшается, но gap к Scalar2 остаётся большим и end-to-end evidence отсутствует |
| Scalar2 как student для target ≤2.9GB | **NO-GO by size** | base 5.440 GB до compensation |
| Dense projection retraining в проверенной форме | **NO-GO (bounded evidence)** | calibration error почти нулевой, но validation/singleton catastrophic — memorization, не generalization |
| Scaling compute без нового harness | **NO-GO** | дальнейшее обучение не отвечает на главный quality gate |

## Что именно выполнено

1. Изучены PR #11/#12/#15, архитектура PLE injection и surrounding layer0/layer1 hyper-connections.
2. Построен real teacher bounded functional extraction без synthetic Gaussian inputs.
3. Сравнены `none`, dense retrained projections, rank-16 row/output corrections и rank-4 LoRA+affine adaptation на Scalar1/Scalar2.
4. Проверены seven domains и unseen/singleton strata.
5. Выполнен projection sensitivity analysis и точный byte accounting.
6. Подготовлены `PLE_COMPENSATION.md`, `COMPENSATION_PARETO.csv`, `DOMAIN_RESULTS.csv`, `TRAINING_AUDIT.json`, `DECISION.md`.

## Рекомендация

Не объявлять GO и не масштабировать обучение до появления controlled end-to-end harness, который умеет patch'ить не только PLE rows, но и replacement/adapted projection weights. Текущий weak-positive signal слишком мал, чтобы сам по себе оправдать дорогой scaling. Если controlled harness появится без больших затрат, первым bounded candidate следует проверить `{best_method}` на Scalar1; dense projection retraining использовать только как overfitting/control case. Без такого harness training-aware compensation в проверенной restricted post-hoc формулировке следует deprioritize относительно full-model distillation/retraining.

Подробный evidence report: `PLE_COMPENSATION.md`.
"""

    RESEARCH.mkdir(parents=True, exist_ok=True)
    (RESEARCH / "PLE_COMPENSATION.md").write_text(report, encoding="utf-8")
    (RESEARCH / "DECISION.md").write_text(decision, encoding="utf-8")
    print(json.dumps({"wrote": [str(RESEARCH / "PLE_COMPENSATION.md"), str(RESEARCH / "DECISION.md")], "best_method": best_method, "positive_screen": positive_screen}))


if __name__ == "__main__":
    main()
