#!/usr/bin/env python3
"""Generate Phase 8 runtime specification, physical accounting, reproduction notes and decision."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "phase7" / "ple_variable_rate"))
from mixed_rate_layout import HEADER_BYTES, index_overhead_bytes, total_bytes  # noqa: E402

OUT = ROOT / "results" / "phase8" / "ple_deployment"
RESEARCH = ROOT / "research" / "phase8" / "ple_deployment"
TOTAL_ROWS = 160_003_584
VALID_ROW_END = 160_003_086


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rows_csv(name: str) -> list[dict]:
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def fmt(x, n=6):
    return f"{float(x):.{n}f}"


def main() -> None:
    RESEARCH.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((OUT / "FROZEN_SELECTOR_CONFIG.json").read_text())
    hashes = {p.name: sha256_file(p) for p in sorted(OUT.iterdir()) if p.is_file()}
    sizes = {p.name: p.stat().st_size for p in sorted(OUT.iterdir()) if p.is_file()}

    base = HEADER_BYTES + index_overhead_bytes(TOTAL_ROWS) + TOTAL_ROWS * 18
    scenarios = []
    for f in (0.07, 0.10, 0.20, 0.42):
        n2 = int(round(TOTAL_ROWS * f))
        n3 = int(round(TOTAL_ROWS * f / 2))
        n4 = int(round(TOTAL_ROWS * f / 3))
        scenarios.append({
            "target_extra_bits_per_row": f,
            "mixed_1_2_upgrade_rows": n2,
            "mixed_1_2_nominal_bytes": int(base + n2 * 16),
            "mixed_1_3_upgrade_rows": n3,
            "mixed_1_3_nominal_bytes": int(base + n3 * 32),
            "mixed_1_4_upgrade_rows": n4,
            "mixed_1_4_nominal_bytes": int(base + n4 * 48),
        })
    physical = {
        "total_rows": TOTAL_ROWS,
        "valid_addressed_row_end": VALID_ROW_END,
        "trailing_unreachable_padding_rows": TOTAL_ROWS - VALID_ROW_END,
        "row_width": 128,
        "binary_index": {
            "bitmap_bits_per_row": 1,
            "rank_counter_rows": 512,
            "counter_bytes": 4,
            "index_overhead_bytes": index_overhead_bytes(TOTAL_ROWS),
            "header_bytes": HEADER_BYTES,
            "offset_formula": "header+bitmap+counters+row*scalar1_payload+rank_before_row*(upgrade_payload-scalar1_payload)",
            "header": "64 bytes: magic Q4BPMR1\0 then uint64 little-endian row count then zero padding",
            "bitmap_bit_order": "LSB-first within each byte; bit 1 means upgraded row",
            "rank_counters": "uint32 little-endian prefix counters at 512-row boundaries plus final total",
            "scalar_payload": "2-byte little-endian BF16 scale followed by MSB-first fixed-order scalar indices; Scalar1 16 index bytes, Scalar2 32 index bytes",
            "encoder_scalar_scale_rule": "Phase8 canonical float64 accumulation, cast float32, +1e-20, BF16 round-to-nearest-even",
        },
        "payloads_bytes_per_row": {"scalar1": 18, "scalar2": 34, "signed_q2_0": 36, "vq3_64": 48, "scalar3": 50, "scalar4": 66},
        "scalar1_only_bytes": total_bytes(0),
        "full_scalar2_bytes": total_bytes(TOTAL_ROWS),
        "scenarios": scenarios,
        "runtime_handoff_artifact_bytes": {k: sizes[k] for k in ("FROZEN_SELECTOR_CONFIG.json", "CALIBRATION_COUNTS.npz", "CALIBRATION_COUNTS.bin", "RUNTIME_GRAM_BLOCKS.npz", "RUNTIME_GRAM_BLOCKS.f32", "MIXED_RATE_TEST_VECTORS.npz") if k in sizes},
        "evidence": "ANALYTICAL exact format accounting plus PROJECTED full-table totals; runtime artifact sizes MEASURED",
    }
    (OUT / "PHYSICAL_LAYOUT.json").write_text(json.dumps(physical, indent=2, sort_keys=True) + "\n")
    hashes["PHYSICAL_LAYOUT.json"] = sha256_file(OUT / "PHYSICAL_LAYOUT.json")
    sizes["PHYSICAL_LAYOUT.json"] = (OUT / "PHYSICAL_LAYOUT.json").stat().st_size

    thresholds = []
    for f, rec in cfg["fractions"].items():
        thresholds.append(f"| {f} | `{rec['combined_frequency_sensitivity_threshold']:.15g}` | `{rec['random_threshold']:.15g}` | {rec['nominal_scalar2_rows']} |")
    artifact_lines = []
    for name in ("FROZEN_SELECTOR_CONFIG.json", "CALIBRATION_COUNTS.npz", "RUNTIME_GRAM_BLOCKS.npz", "CALIBRATION_COUNTS.bin", "RUNTIME_GRAM_BLOCKS.f32", "BOUNDARY_ROWS.npz", "HANDOFF_SOURCE_ROWS.npz", "MIXED_RATE_TEST_VECTORS.npz", "PHYSICAL_LAYOUT.json"):
        artifact_lines.append(f"| `{name}` | {sizes.get(name, (OUT / name).stat().st_size)} | `{hashes.get(name, sha256_file(OUT / name))}` |")

    head_lines = []
    for h, (off, voc) in enumerate(zip(cfg["head_offsets"], cfg["head_vocab_sizes"])):
        head_lines.append(f"| {h} | {'bigram' if h < 8 else 'trigram'} | {off} | {voc} |")
    head_table = "\n".join(head_lines)

    spec = f"""# Phase 8 — Deployable Variable-Rate PLE Runtime Specification

Это specification для bounded GPU/CPU runtime evaluation mixed Scalar1/Scalar2 PLE. Это не end-to-end quality claim и не инструкция применять frozen rank16.

## 1. Compact artifacts

| artifact | bytes | SHA256 |
|---|---:|---|
{chr(10).join(artifact_lines)}

Дополнительно используются committed CPU reference `experiments/phase8/ple_deployment/runtime_reference.py` и exact vector validator `validate_phase8_results.py`. `HANDOFF_SOURCE_ROWS.npz` — compact committed extraction (~100 KiB), поэтому regeneration runtime vectors не требует 393 MiB teacher cache. Полная materialization 160,003,584-row table не требуется: runtime вычисляет score только для rows, реально встреченных в evaluation batch.

## 2. PLE layout и row-id lookup

- physical rows: **160,003,584**, width **128 BF16 values**; concatenated token embedding = 16 heads × 128 = width2048.
- valid addressed head ranges end at row **160,003,086**; trailing **498** physical rows are unreachable padding under current GGUF head metadata and must remain Scalar1 in offline allocation.
- row order в `ple_inp->rows`: token-major, затем head `0..15`; heads 0..7 bigram, 8..15 trigram.
- hash semantics точно как `experiments/ngram_trace_analysis.py::ple_rows_for_tokens`: uint64 multiplication wrap, XOR mixing, EOS cut, `row = mixed % vocab[head] + offset[head]`.

| head | n-gram | offset | vocab size |
|---:|---|---:|---:|
{head_table}

- в llama.cpp upstream `build_inp_ple` уже создаёт tensor `rows`. Для mixed-rate hook нельзя использовать текущий PR27 `ggml_map_custom1` без row ids; нужно использовать `ggml_map_custom2(ctx0, emb, rows, ...)` или эквивалентный side-channel. Row slice для token `t`, head `h`: `rows[t*16+h]`, value slice `emb[t*2048 + h*128 : +128]`. Обязательный порядок hook: сначала вычислить score/bits по original unquantized row values для всех rows в batch, затем записывать quantized values in-place; нельзя вычислять sensitivity после overwrite.

## 3. Frozen scalar quantization semantics

Canonical scalar quantization:

```text
ss = 0.0 float64; for j in 0..127 left-to-right: ss += float64(x_j) * float64(x_j)
scale = BF16_ROUND(float32(sqrt(ss / 128.0)) + float32(1e-20))
y = x / scale
index = searchsorted(midpoints(centers), y, side="right")
quantized = BF16_ROUND(centers[index] * scale)
```

BF16 rounding — round-to-nearest-even high 16 bits of IEEE754 float32. Centers frozen:

- Scalar1 `[-0.8020263314247131, 0.7969827055931091]`
- Scalar2 `[-1.5098345279693604, -0.4535883367061615, 0.4509848952293396, 1.4992868900299072]`

PR27 C++ hook использует double accumulation, те же centers, BF16 round-to-nearest-even и `>=` boundaries. Exact scalar harness compiled from the PR27 snippet is bitwise identical to the canonical CPU reference on all exported vector rows (`PR27_SEMANTICS_AUDIT.json`). Legacy NumPy float32-mean screen отличается только порядком accumulation; на 16,384 stratified rows BF16 scales bit-identical, но exact full-table equivalence не доказано; canonical deployment specification intentionally фиксирует float64 accumulation и совпадает с PR27.

## 4. Combined selector и random control

Sparse calibration counts хранятся в `CALIBRATION_COUNTS.npz` как sorted `row_id_u32,count_u32`; absent row => count 0. Для C++ hook дополнительно supplied exact flat binary `CALIBRATION_COUNTS.bin`: magic `PLECNT1\\0`, uint64 little-endian entry count, затем sorted interleaved little-endian `row_id_u32,count_u32`. `RUNTIME_GRAM_BLOCKS.f32` — row-major little-endian `float32[16][128][128]`. Validation usage не используется.

```text
e1 = scalar1(x) - x
pairwise128(v): repeat 7 times v[k] = v[2k] + v[2k+1]
a_i = pairwise128_j(float64(e1_j) * float64(G_head[j,i]))
numerator = pairwise128_i(a_i * float64(e1_i))
norm = pairwise128_j(float64(x_j) * float64(x_j))
sensitivity = float32(numerator / (norm + 1e-30))
combined_score = frequency_weight[count] * float64(sensitivity)
combined bits = 2 iff combined_score >= threshold
random bits = 2 iff splitmix64_uniform(row_id) < fraction
```

`frequency_weight` — frozen exact lookup for integer counts 0..12: `[1.0, 1.6931471805599454, 2.0986122886681096, 2.3862943611198908, 2.6094379124341005, 2.791759469228055, 2.9459101490553135, 3.0794415416798357, 3.1972245773362196, 3.3025850929940459, 3.3978952727983707, 3.4849066497880004, 3.5649493574615367]`. Это exact float64 equivalents of `1+log1p(count)` на текущей calibration table; exact C99 hexfloat forms also recorded in `FROZEN_SELECTOR_CONFIG.json`, runtime не должен зависеть от platform libm. Strict IEEE754 semantics required: no fast-math, no reassociation and no fused multiply-add contraction (`-ffp-contract=off` or equivalent). `splitmix64_uniform` — exact function в `runtime_reference.py`; raw uint64 vectors включены в `MIXED_RATE_TEST_VECTORS.npz`.

| target extra-bit fraction | combined threshold | random threshold | nominal Scalar2 rows |
|---:|---:|---:|---:|
{chr(10).join(thresholds)}

Offline exact quota encoder вместо fixed threshold обязан sort all valid row scores descending, выбрать exactly nominal rows и deterministic tie-break by smaller row_id. Для bounded runtime diagnostic допустим frozen threshold, но тогда фактические bytes являются random/sample-dependent и должны сравниваться с `ALLOCATION_UNCERTAINTY.json`.

## 5. Required runtime verification before KLD

Перед любым KLD/PPL запуском GPU-agent должен загрузить `MIXED_RATE_TEST_VECTORS.npz` и проверить без model inference:

1. recompute row ids from `lookup_tokens` == `lookup_expected_rows` for all 64 positions, plus `lookup_edge_tokens` == `lookup_edge_expected_rows` for 16 EOS-boundary positions;
2. Scalar1/Scalar2 quantized BF16 bits exact for all vector rows;
3. sensitivity, combined score, splitmix64 raw hashes exact under the frozen strict-IEEE pairwise/lookup semantics;
4. assignment bits exact for 7%,10%,20%,42% combined/random;
5. concatenated token outputs exact for two token positions;
6. first mismatch must print row id, head, selector, fraction и bitwise expected/actual values.

Только после этого допустимы runtime arms:

- `mixed_combined_f007`, `mixed_combined_f010`, `mixed_combined_f020`, `mixed_combined_f042`;
- `mixed_random_f007`, `mixed_random_f010`, `mixed_random_f020`, `mixed_random_f042`;
- existing PR27 `scalar1`/`scalar2` controls.

Frozen rank16 не включать в default candidate. PR27 уже измерил downstream degradation rank16; новый training не нужен.

## 6. PR27 compatibility audit

| component | status |
|---|---|
| centers | exact match |
| boundary rule | exact match (`>=` / searchsorted side=right) |
| BF16 rounding | exact round-to-nearest-even match |
| 16×128 head concatenation | exact match |
| scale accumulation | PR27 double accumulation matches Phase8 canonical; legacy CPU float32 mean equivalent on tested rows |
| row-id visibility | **missing in PR27 hook**; required for combined selector |
| mixed per-row rates | **missing in PR27 hook**; required new mode |
| sparse counts / Gram | **not loaded in PR27**; supplied here compactly |

## 7. Limits

- Это bounded runtime specification, не proof of end-to-end quality.
- sensitivity Gram comes from Phase6/7 bounded calibration projections; cross-head interactions не используются.
- threshold fitting uses split-independent random rows and calibration counts only.
- exact quota full-table encoder still requires one offline pass over original table or a trusted precomputed allocation bitmap; runtime test его не materializes.
"""
    (RESEARCH / "PLE_RUNTIME_SPEC.md").write_text(spec)

    # Concise reproduction notes.
    repro = f"""# Phase 8 reproduction

CPU-only; no GPU; no full checkpoint download. Working directory: repository root.

```bash
python3 experiments/phase8/ple_deployment/export_runtime_handoff.py
python3 experiments/phase8/ple_deployment/analyze_global_allocation.py
python3 experiments/phase8/ple_deployment/evaluate_external_formats.py
python3 experiments/phase8/ple_deployment/analyze_multirate_extension.py
python3 experiments/phase8/ple_deployment/write_phase8_report.py
python3 experiments/phase8/ple_deployment/validate_phase8_results.py
PYTHONPATH=src python3 -m pytest -q tests
```


`BOUNDARY_ROWS.npz` and `HANDOFF_SOURCE_ROWS.npz` are committed and normally do not need regeneration.  To regenerate boundary rows from the pinned model revision using three small HTTP range reads (not a checkpoint download), run `python3 experiments/phase8/ple_deployment/fetch_boundary_rows.py`.  One-time regeneration of the compact source rows requires the optional local teacher/random artifacts and uses `python3 experiments/phase8/ple_deployment/export_handoff_source.py`.

Runtime-vector regeneration needs only committed compact inputs plus Phase7 stats:

- `results/phase8/ple_deployment/HANDOFF_SOURCE_ROWS.npz`
- `results/phase8/ple_deployment/BOUNDARY_ROWS.npz`
- `results/phase7/ple_variable_rate/ROW_STATS.npz`
- `results/phase7/ple_variable_rate/GRAM_BLOCKS.npz`
- `results/phase7/ple_variable_rate/ALLOCATION_TRACE.csv`

Global/external/multirate analysis regeneration additionally uses inherited local artifacts `data/phase6_random_rows.npz`, `data/phase5/ple_compensation/teacher_activations_s256_all.npz`, `PLE_RATE_DISTORTION.csv` and `DOMAIN_RESULTS.csv`; those analyses are already committed as CSV/JSON outputs and are not needed by the GPU runtime hook. The optional random rows can be deterministically regenerated with `python3 experiments/phase6/ple_sensitive_coding/fetch_random_rows.py` using small HTTP Range reads, not a full checkpoint download.

External format reference: `synchopate/llama-modchip` commit `8fbf10c`, `patches/llama-modchip-v4.1.0.patch`; pinned upstream llama.cpp `017c3a785bf2118947b3593f5f7696d4225f0306`. Their published PPL/MMLU are not used as measurements here.

Artifact hashes are recorded in `PLE_RUNTIME_SPEC.md`; validation writes `PHASE8_AUDIT.json`. The runtime-vector audit is self-contained from committed artifacts. If optional local `data/phase6_random_rows.npz` is present, validation additionally checks exact canonical-vs-legacy semantics on all 16,384 stratified rows.
"""
    (RESEARCH / "REPRODUCE.md").write_text(repro)

    # Decision summary assembled from generated CSVs.
    audit = json.loads((OUT / "PHASE8_AUDIT.json").read_text()) if (OUT / "PHASE8_AUDIT.json").exists() else {"passed": 0, "failed": 0}
    ext = rows_csv("EXTERNAL_FORMAT_RATE.csv")
    ext_rand = {r["method"]: r for r in ext if r["stratum"] == "stratified_random"}
    glob = rows_csv("PLE_GLOBAL_RATE.csv")
    comb = {r["target_fraction"]: r for r in glob if r["selector"] == "combined_frequency_sensitivity"}
    dom = rows_csv("PLE_GLOBAL_DOMAIN_RATE.csv")
    multi = rows_csv("MULTIRATE_CONSTRAINED.csv")

    def dom_mean(selector: str, frac: float, stratum: str) -> tuple[float, float]:
        rs = [r for r in dom if r["selector"] == selector and abs(float(r["target_fraction"]) - frac) < 1e-9 and r["stratum"] == stratum]
        vals = [float(r["validation_output_mean"]) for r in rs]
        return (sum(vals) / len(vals), max(vals)) if vals else (float("nan"), float("nan"))

    quality_rows = ""
    for frac in (0.07, 0.10, 0.20, 0.42):
        for sel in ("random", "combined_frequency_sensitivity"):
            all_mean, all_max = dom_mean(sel, frac, "all")
            un_mean, un_max = dom_mean(sel, frac, "majority_unseen_union")
            quality_rows += f"| {frac} | {sel} | {all_mean:.6f} | {all_max:.6f} | {un_mean:.6f} | {un_max:.6f} |\n"

    def mline(bits):
        vals = [r for r in multi if r["stratum"] == "validation_unseen" and r["target_extra_bits_per_row"] == "0.2" and int(r["upgrade_bits"]) == bits]
        return float(vals[0]["mean_relative_l2"]) if vals else float("nan")

    decision = f"""# Phase 8 decision — deployable variable-rate PLE handoff

**Verdict: INCONCLUSIVE for end-to-end quality GO; GO only for bounded GPU runtime evaluation handoff.** Это не KLD/PPL evidence. Основной deliverable — exact, compact, reproducible runtime specification и test vectors для существующего mixed-rate candidate.

## Evidence boundary

- **MEASURED here:** exact vector roundtrips, stratified/teacher bounded-row reconstruction errors, external format pack/dequant behavior, runtime artifact sizes.
- **MEASURED inherited:** Phase7 validation local gated-PLE output metrics and PR27 controlled-surrogate KLD; neither is full BF16 end-to-end evidence.
- **ANALYTICAL:** packed payload sizes, bitmap/rank layout and exact quota byte totals.
- **PROJECTED:** full-table selected fractions, expected bytes and sampling uncertainty inferred from 1,024 stratified random rows per head.
- **NOT MEASURED:** mixed-rate KLD/PPL, autoregressive quality, full BF16 model quality, exact full-table allocation bitmap.

## Что готово

- exact CPU reference и compact artifacts для combined frequency+sensitivity at 7%,10%,20%,42% plus equal-byte random controls;
- exact n-gram row lookup, BF16 scalar semantics, allocation scoring, thresholds и token/row test vectors;
- runtime handoff не требует full materialization 160M-row table;
- structural/exact validation: **{audit['passed']}/{audit['passed'] + audit['failed']} passed** locally (`results/phase8/ple_deployment/PHASE8_AUDIT.json`); a minimal committed-artifact checkout runs one check fewer because the optional ignored 16,384-row random artifact is absent. External format Python ports bit-exact против committed C harness на 128 deterministic rows.

## PR27 measured context and semantics

PR27 controlled surrogate (`IQ3_XXS core + exact BF16 PLE`, не full BF16 model) measured mean/max domain KLD: Scalar1 **0.09927/0.19687**, Scalar1+frozen rank16 **0.11188/0.25298**, Scalar2 **0.07354/0.17376**. Поэтому rank16 excluded from this handoff. Эти числа являются PR27 evidence boundary, not a new Phase8 measurement.

PR27 Scalar1/Scalar2 hook совпадает с CPU reference по centers, boundaries, BF16 rounding, head layout и canonical float64 scale accumulation. Однако текущий hook получает только embedding tensor и не имеет row ids/counts, поэтому **не может реализовать combined mixed-rate selector** без `ggml_map_custom2` или эквивалентного row-id side-channel. Это блокер интеграции, не ошибка scalar quantization.

## Global rate allocation

Fixed frozen threshold дает estimated full-table fraction близко к target, но не exact. Оценка использует exact census всех calibration-observed rows и per-head stratified random sample только для unseen rows:

| target | estimated combined fraction | 95% CI bytes | head min/max | cross-split rate abs diff |
|---:|---:|---:|---:|---:|
"""
    for f in ("0.07", "0.1", "0.2", "0.42"):
        r = comb[f]
        decision += f"| {f} | {fmt(r['estimated_full_table_scalar2_fraction'])} | {int(r['bytes_ci95_low'])}–{int(r['bytes_ci95_high'])} | {fmt(r['head_fraction_min'],4)}/{fmt(r['head_fraction_max'],4)} | {fmt(r.get('cross_split_estimated_fraction_abs_diff') or 0)} |\n"
    decision += f"""

Интервал — conditional sampling uncertainty fixed threshold для unseen rows; hot-row inclusion exact. Поскольку threshold fitted on same random sample, central estimate близко к target by construction; он не включает threshold-refit uncertainty. Cross-split diagnostic показывает дополнительную rate instability порядка 0.0045–0.0193 fraction, поэтому для production byte budget нужен offline exact quota selection. Для GPU diagnostic fixed threshold допустим, но random и combined arms имеют одинаковый nominal, не гарантированно identical exact bytes.

Head-level allocation highly nonuniform: at 42% target, head fractions range approximately {fmt(comb['0.42']['head_fraction_min'],4)}–{fmt(comb['0.42']['head_fraction_max'],4)}. Это measured property score distribution, не validation tuning. `sensitivity_only` — allocation decomposition diagnostic; его validation-quality columns intentionally blank, потому что Phase7 не измерял этот selector функционально.

## Quality/rate curves: domains and rare/unseen strata

Ниже unweighted mean across seven domain means и max domain mean; полные position-aligned rows в `PLE_GLOBAL_DOMAIN_RATE.csv`.

| target | selector | all mean | all max-domain | majority-unseen mean | majority-unseen max-domain |
|---:|---|---:|---:|---:|---:|
{quality_rows}
Combined улучшает local output error также в majority-unseen stratum, но margin меньше, чем на all positions; это не end-to-end evidence.

## External llama-modchip formats on identical bounded BF16 rows

| method | bytes/row | random mean relL2 | random p90 |
|---|---:|---:|---:|
| Scalar1 | 18 | {fmt(ext_rand['scalar1']['mean'])} | {fmt(ext_rand['scalar1']['p90'])} |
| Scalar2 | 34 | {fmt(ext_rand['scalar2']['mean'])} | {fmt(ext_rand['scalar2']['p90'])} |
| Signed-Q2_0 | 36 | {fmt(ext_rand['signed_q2_0_llama_modchip']['mean'])} | {fmt(ext_rand['signed_q2_0_llama_modchip']['p90'])} |
| VQ3_64 | 48 | {fmt(ext_rand['vq3_64_llama_modchip']['mean'])} | {fmt(ext_rand['vq3_64_llama_modchip']['p90'])} |
| Scalar3 constrained | 50 | {fmt(ext_rand['scalar3_constrained_extension']['mean'])} | {fmt(ext_rand['scalar3_constrained_extension']['p90'])} |
| Scalar4 constrained | 66 | {fmt(ext_rand['scalar4_constrained_extension']['mean'])} | {fmt(ext_rand['scalar4_constrained_extension']['p90'])} |

Signed-Q2_0 существенно хуже Scalar2 при большем размере и не является кандидатом. VQ3_64 лучше Scalar2, но хуже Scalar3 при почти том же размере; поэтому нет local reconstruction reason переносить этот format в mixed-rate PLE. Это не отрицание их published MMLU/PPL на другой интеграции — те числа здесь не использовались.

## Constrained multi-rate extension

At equal added-bit budget 0.2 bits/row, validation-unseen mean relative L2: binary Scalar1/2 **{mline(2):.6f}**, concentrated Scalar1/3 **{mline(3):.6f}**, concentrated Scalar1/4 **{mline(4):.6f}**. Concentrating bits improves hot/seen mean but worsens unseen rows because fewer rows receive any upgrade. Поэтому multi-rate не рекомендуется как default перед end-to-end validation simple mixed1/2.

## Required next measurement

GPU-agent может начинать bounded runtime evaluation после exact vector pass. Recommended arms: combined 7%,10%,42% plus equal-byte random controls; 20% как middle ablation. Если combined не улучшает KLD относительно random equal-byte, variable-rate direction закрывается без дальнейшей оптимизации.

## Files

- Runtime spec: `research/phase8/ple_deployment/PLE_RUNTIME_SPEC.md`
- Frozen config: `results/phase8/ple_deployment/FROZEN_SELECTOR_CONFIG.json`
- Test vectors: `results/phase8/ple_deployment/MIXED_RATE_TEST_VECTORS.npz`
- Global rates: `results/phase8/ple_deployment/PLE_GLOBAL_RATE.csv`, `PLE_GLOBAL_DOMAIN_RATE.csv`
- Uncertainty: `results/phase8/ple_deployment/ALLOCATION_UNCERTAINTY.json`
- External formats: `results/phase8/ple_deployment/EXTERNAL_FORMAT_RATE.csv`
- Multi-rate diagnostic: `results/phase8/ple_deployment/MULTIRATE_CONSTRAINED.csv`
- Physical accounting: `results/phase8/ple_deployment/PHYSICAL_LAYOUT.json`
- PR27 scalar semantics audit: `results/phase8/ple_deployment/PR27_SEMANTICS_AUDIT.json`
"""
    (RESEARCH / "DECISION.md").write_text(decision)
    print(json.dumps({"event": "phase8_report_written", "spec": str(RESEARCH / "PLE_RUNTIME_SPEC.md"), "decision": str(RESEARCH / "DECISION.md")}))


if __name__ == "__main__":
    main()
