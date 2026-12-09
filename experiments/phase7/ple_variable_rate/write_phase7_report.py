#!/usr/bin/env python3
"""Generate Phase 7 DECISION.md and REPRODUCE.md from measured artifacts."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results" / "phase7" / "ple_variable_rate"
OUT = ROOT / "research" / "phase7" / "ple_variable_rate"


def f(x):
    return float(x)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((RESULTS / "PLE_RATE_DISTORTION.csv").open()))
    physical = json.loads((RESULTS / "PHYSICAL_LAYOUT.json").read_text())
    audit = json.loads((RESULTS / "VARIABLE_RATE_AUDIT.json").read_text())
    binary = json.loads((RESULTS / "BINARY_ASSIGNMENT_DIAGNOSTIC.json").read_text())
    alloc_actual = list(csv.DictReader((RESULTS / "ALLOCATION_ACTUAL_VALIDATION.csv").open()))
    domain_rows = list(csv.DictReader((RESULTS / "DOMAIN_RESULTS.csv").open()))

    def get(selector, frac, comp=False):
        for r in rows:
            if r["selector"] == selector and r["scalar2_fraction"] == str(frac) and r["compensated"] == str(comp):
                return r
        raise KeyError((selector, frac, comp))

    def rowline(r):
        return f"| `{r['method']}` | {f(r['total_decimal_gb']):.6f} | {f(r['validation_output_mean']):.6f} | {f(r['validation_output_worst_domain_mean']):.6f} | {f(r['validation_output_max_position']):.6f} | {f(r['validation_probe_singleton_mean']):.6f} | {f(r['validation_majority_unseen_mean']):.6f} |"

    fractions = ["0.05", "0.07", "0.1", "0.2", "0.3", "0.42"]
    best_lines = []
    comp_lines = []
    improvements = []
    for frac in fractions:
        candidates = [r for r in rows if r["scalar2_fraction"] == frac and r["compensated"] == "False"]
        best = min(candidates, key=lambda r: f(r["validation_output_mean"]))
        rnd = get("random", frac)
        best_lines.append(rowline(best))
        imp = (f(rnd["validation_output_mean"]) - f(best["validation_output_mean"])) / f(rnd["validation_output_mean"])
        improvements.append((frac, imp, best["selector"]))
        bc = get(best["selector"], frac, True)
        comp_lines.append(f"| {float(frac):.2%} | `{best['selector']}` | {f(best['validation_output_mean']):.6f} | {f(bc['validation_output_mean']):.6f} | {f(bc['validation_output_mean']) - f(best['validation_output_mean']):+.6f} |")

    scalar1 = get("random", "0.0")
    scalar1c = get("random", "0.0", True)
    scalar2 = get("random", "1.0")
    scalar2c = get("random", "1.0", True)
    combined7 = get("combined_frequency_sensitivity", "0.07")
    combined10 = get("combined_frequency_sensitivity", "0.1")
    combined42 = get("combined_frequency_sensitivity", "0.42")
    oracle42 = get("oracle_encoding_projection", "0.42")

    domain_compare_lines = []
    for domain in ("english", "russian", "polish", "math", "python", "javascript", "json_tool"):
        def drow(method):
            return next(r for r in domain_rows if r["method"] == method and r["stratum"] == "all" and r["domain"] == domain)
        rrnd = drow("random__f0.1")
        rcom = drow("combined_frequency_sensitivity__f0.1")
        domain_compare_lines.append(f"| {domain} | {f(rrnd['mean']):.6f} | {f(rcom['mean']):.6f} | {f(rcom['p90']):.6f} | {f(rcom['max']):.6f} |")

    scen_lines = []
    for s in physical["scenarios"]:
        budget = "unknown" if s["budget_bytes"] is None else f"{s['budget_bytes']/1e9:.3f} GB"
        scen_lines.append(f"| {s['scenario']} | {budget} | {s['max_scalar2_fraction']:.4%} | {s['scalar1_fits']} |")

    enrich = []
    for r in alloc_actual:
        if r["selector"] in ("random", "combined_frequency_sensitivity", "oracle_encoding_projection") and r["target_fraction"] in ("0.05", "0.1", "0.42"):
            enrich.append(f"| {r['selector']} | {float(r['target_fraction']):.0%} | {float(r['validation_row_position_scalar2_fraction']):.2%} | {float(r['validation_unique_scalar2_fraction']):.2%} |")

    decision = f"""# Phase 7 — PLE Variable-Rate Coding: DECISION

## Вердикт

**INCONCLUSIVE для end-to-end GO; positive local signal для mixed Scalar1/Scalar2 rate-distortion coding.** В отличие от Phase 6 transform coding, variable-rate coding даёт воспроизводимое улучшение bounded local gated PLE-output error на validation при exact random-access physical accounting. Это не end-to-end KLD/PPL доказательство.

## Главные measured результаты

Endpoint controls:

| method | total GB | output mean | worst-domain mean | max position | probe-singleton | majority-unseen |
|---|---:|---:|---:|---:|---:|---:|
{rowline(scalar1)}
{rowline(scalar2)}
{rowline(scalar1c)}
{rowline(scalar2c)}

Лучший uncompensated selector на каждой non-endpoint fraction:

| method | total GB | output mean | worst-domain mean | max position | probe-singleton | majority-unseen |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(best_lines)}

`combined_frequency_sensitivity` — лучший mean selector на всех measured non-endpoint fractions. Improvement против random allocation при той же nominal Scalar2 fraction: {", ".join(f"{float(fr):.0%}: {imp:.2%}" for fr, imp, _sel in improvements)}.

## Scenario-relevant точки

| scenario | budget | max Scalar2 fraction | Scalar1 fits |
|---|---:|---:|---|
{chr(10).join(scen_lines)}

Measured точки рядом с этими budget limits:

- QMoE multimodal ~7.37% max: combined 7% занимает **{f(combined7['total_decimal_gb']):.6f} GB**, output mean **{f(combined7['validation_output_mean']):.6f}**, worst-domain **{f(combined7['validation_output_worst_domain_mean']):.6f}**, max position **{f(combined7['validation_output_max_position']):.6f}**.
- Phase6 VQ text ~10.61% max: combined 10% занимает **{f(combined10['total_decimal_gb']):.6f} GB**, output mean **{f(combined10['validation_output_mean']):.6f}**, worst-domain **{f(combined10['validation_output_worst_domain_mean']):.6f}**.
- QMoE text ~42.64% max: combined 42% занимает **{f(combined42['total_decimal_gb']):.6f} GB**, output mean **{f(combined42['validation_output_mean']):.6f}**, worst-domain **{f(combined42['validation_output_worst_domain_mean']):.6f}**, max position **{f(combined42['validation_output_max_position']):.6f}**.
- Full Scalar2 diagnostic: output mean **{f(scalar2['validation_output_mean']):.6f}**, но размер **{f(scalar2['total_decimal_gb']):.6f} GB**.

Для контекста: scalar1+frozen rank16 при **{f(scalar1c['total_decimal_gb']):.6f} GB** имеет output mean **{f(scalar1c['validation_output_mean']):.6f}**. Combined 7% при **{f(combined7['total_decimal_gb']):.6f} GB** improves mean до **{f(combined7['validation_output_mean']):.6f}**, но это не equal-byte comparison; это точка на rate-distortion frontier.

## Selector definitions

- `random`: deterministic splitmix64 hash of row id.
- `calibration_frequency`: all calibration-observed rows first; remaining quota backfilled by hash among unseen rows.
- `row_distortion`: Scalar1 relative row reconstruction error.
- `projected_benefit`: unweighted squared reconstruction-error reduction `(||e1||²-||e2||²)/16` per added byte.
- `combined_frequency_sensitivity`: `(1+log1p(calibration_count)) × sensitivity_proxy`, где `sensitivity_proxy` — Gram-weighted Scalar1 error normalized by row energy.
- `oracle_encoding_projection`: exact Gram/projection-weighted benefit `(e1ᵀGe1-e2ᵀGe2)/16`; diagnostic encoding/projection oracle, не validation-frequency oracle.

## Selector interpretation

- Random allocation улучшается монотонно с rate, но является weakest deployable baseline.
- Calibration frequency помогает против random, но хуже combined: validation positions enriched in Scalar2 because calibration-hot rows receive precision; это ожидаемый usage-aware effect, не leakage.
- Row distortion alone близок к random: high reconstruction error не означает high functional value.
- Unweighted projected benefit лучше random, но не лучший.
- Combined frequency+functional sensitivity лучший по mean на всех non-endpoint fractions.
- Encoding/projection oracle лучше combined по worst-domain/unseen на 42% (`{f(oracle42['validation_output_worst_domain_mean']):.6f}`/`{f(oracle42['validation_majority_unseen_mean']):.6f}` vs `{f(combined42['validation_output_worst_domain_mean']):.6f}`/`{f(combined42['validation_majority_unseen_mean']):.6f}`), но хуже mean (`{f(oracle42['validation_output_mean']):.6f}` vs `{f(combined42['validation_output_mean']):.6f}`). Это diagnostic upper bound только в encoding/projection sense; validation-frequency oracle запрещён и не использовался.

Per-domain comparison at 10% Scalar2 (random vs combined; это особенно важно для multilingual/math):

| domain | random 10% mean | combined 10% mean | combined p90 | combined max |
|---|---:|---:|---:|---:|
{chr(10).join(domain_compare_lines)}

Validation-position Scalar2 enrichment (measurement, не selector input):

| selector | target | validation row-position Scalar2 | validation unique-row Scalar2 |
|---|---:|---:|---:|
{chr(10).join(enrich)}

## Frozen Phase5 rank16 compensation

| fraction | selector | без compensation | с frozen rank16 | delta |
|---:|---|---:|---:|---:|
{chr(10).join(comp_lines)}

Endpoint deltas: Scalar1 improves на **{f(scalar1['validation_output_mean']) - f(scalar1c['validation_output_mean']):.6f}** (`{f(scalar1['validation_output_mean']):.6f}` → `{f(scalar1c['validation_output_mean']):.6f}`), но full Scalar2 degrades на **{f(scalar2c['validation_output_mean']) - f(scalar2['validation_output_mean']):+.6f}** (`{f(scalar2['validation_output_mean']):.6f}` → `{f(scalar2c['validation_output_mean']):.6f}`). Вывод: frozen rank16 adapter не является universal correction для mixed-rate noise distribution; uniform application часто overcorrects rows с меньшей ошибкой. Его нельзя считать бесплатным improvement без rate-aware validation.

## Binary assignment diagnostic

Real per-head Gram + original PLE rows, BF16-rounded weighted scale:

- 1 sweep: weighted objective improvement **{binary['pooled']['sweep1_weighted_rel_improvement']:.2%}**, unweighted L2 improvement **{binary['pooled']['sweep1_unweighted_l2_rel_improvement']:.2%}**.
- 5 sweeps: weighted objective improvement **{binary['pooled']['sweep5_weighted_rel_improvement']:.2%}**, unweighted L2 improvement **{binary['pooled']['sweep5_unweighted_l2_rel_improvement']:.2%}**.

Механический weighted objective действительно снижается, но unweighted row L2 ухудшается. Поскольку независимая synthetic simulation дала только ~2.24% L2 improvement, а здесь нет положительного unweighted/functional evidence, **binary assignment не масштабировать**. Это diagnostic closed for current project unless downstream validation докажет, что weighted tradeoff переводится в quality.

## Physical random-access layout

- Scalar1 payload: 18 bytes/row; Scalar2: 34 bytes/row; добавленная стоимость Scalar2 ровно 16 bytes/row.
- Bitmap + prefix rank counters every 512 rows, включая initial/final counters: exactly **{physical['bitmap_plus_rank_index_overhead_bytes']} bytes**, совпадает с независимым accounting пользователя.
- Header: 64 bytes. Scalar1 total **{physical['scalar1_only_bytes']/1e9:.9f} GB**; full Scalar2 total **{physical['full_scalar2_bytes']/1e9:.9f} GB**.
- Offset formula: `header+bitmap+counters+row*18+rank_before_row*16`. Exact serialization roundtrip и block-boundary cases покрыты tests.

## GO/NO-GO/INCONCLUSIVE

| вопрос | verdict | причина |
|---|---|---|
| End-to-end quality GO | **INCONCLUSIVE** | controlled complete-model KLD/PPL не измерялся; это задача Agent4 |
| Mixed Scalar1/Scalar2 как direction | **GO для controlled follow-up validation** | consistent local frontier improvement, exact physical layout, no validation leakage in deployable selectors |
| Combined frequency+sensitivity selector | **GO для Agent4 end-to-end validation** | лучший mean на 5–42% fractions и сильные rare/unseen метрики |
| Frozen rank16 поверх mixed-rate | **NO-GO как uniform default** | улучшает Scalar1, но degrades full Scalar2 и часто mixed-rate combined selector |
| Binary sign assignment | **NO-GO для масштабирования сейчас** | weighted objective падает, но unweighted L2 ухудшается; нет positive functional evidence |

## Ограничения

1. Это bounded local PLE functional screen, не complete model quality.
2. `ROW_STATS.npz` покрывает 59,404 observed/random rows, а не все 160,003,584 rows; это measurement sample. Data-dependent thresholds калиброваны на 16,384 split-independent random rows; exact full-table selected fraction в deployment будет зависеть от offline scan, но bitmap format способен хранить любую exact allocation.
3. Validation enrichment measured and disclosed; validation statistics не использовались для threshold/selector fitting. Random sample overlap with validation/calibration is measured in `VARIABLE_RATE_AUDIT.json` and not filtered because sample selection is split-independent.
4. Oracle является encoding/projection oracle без validation usage, не true deployment quality oracle.
5. Agent4 должен измерить KLD/PPL/top-agreement/latency и подтвердить, что local gain сохраняется end-to-end.

## Agent4 handoff

Frozen adapter artifact: `results/phase6/ple_sensitive_coding/PHASE5_FROZEN_ADAPTERS_BF16.npz`
SHA256: `{audit['adapter']['sha256']}`
Branch path: `https://github.com/Yahor777/qwen4-boom/blob/devin/phase7-ple-variable-rate/results/phase6/ple_sensitive_coding/PHASE5_FROZEN_ADAPTERS_BF16.npz`
Existing specification: `research/phase6/ple_sensitive_coding/GPU_VALIDATION_SPEC.md`
Recommended first candidate: `combined_frequency_sensitivity` at 7% для multimodal budget и 10% для VQ-text budget; additionally validate 42% для QMoE-text budget. Include `oracle_encoding_projection` at the same fractions as a tail-robust encoding/projection control. Не применять frozen rank16 uniformly без отдельного ablation.
"""
    (OUT / "DECISION.md").write_text(decision, encoding="utf-8")

    reproduce = f"""# Phase 7 reproduction

CPU-only. Do not download the full checkpoint.

```bash
git checkout devin/phase7-ple-variable-rate
python3 -m pip install -r experiments/phase7/ple_variable_rate/requirements.txt
python3 experiments/phase7/ple_variable_rate/run_variable_rate_screen.py
python3 experiments/phase7/ple_variable_rate/run_binary_assignment_diagnostic.py
python3 experiments/phase7/ple_variable_rate/validate_phase7_results.py
python3 experiments/phase7/ple_variable_rate/write_phase7_report.py
PYTHONPATH=src python3 -m pytest -q tests
```

Pinned model revision: `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`
Teacher archive SHA256: `{audit['teacher_archive_sha256']}`
Random rows SHA256: `{audit['random_rows_sha256']}`
ROW_STATS SHA256: `{audit['row_stats_sha256']}`
Frozen adapter SHA256: `{audit['adapter']['sha256']}`

Required inputs are inherited from PR #19/#22: bounded teacher archive and phase6 random rows. The screen uses only calibration usage and split-independent random rows for selector/threshold fitting. Validation is measurement-only.
"""
    (OUT / "REPRODUCE.md").write_text(reproduce, encoding="utf-8")
    print(json.dumps({"wrote": ["DECISION.md", "REPRODUCE.md"], "best_selectors": {fr: sel for fr, _imp, sel in improvements}}))


if __name__ == "__main__":
    main()
