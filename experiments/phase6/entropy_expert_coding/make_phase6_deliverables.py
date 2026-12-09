#!/usr/bin/env python3
"""Generate Phase 6 Russian deliverables from measured raw artifacts."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase6_core import write_json  # noqa: E402

OUT = ROOT / "results/phase6/entropy_expert_coding"
RES = ROOT / "research/phase6/entropy_expert_coding"


def f(x, n=3):
    try:
        return f"{float(x):.{n}f}"
    except Exception:
        return ""


def write_rate_distortion_csv(raw):
    """Flatten independently measured metrics without inheriting BF16 values."""
    base_fields = [
        "method", "physical_bytes", "effective_bits_per_original_parameter",
        "evidence", "quantized_metrics_measured_after_recode",
    ]
    metric_fields = []
    domain_fields = []
    flat_rows = []
    domains = sorted({d for r in raw["results"] for sp in ["validation", "test"] for d in r[sp].get("active_by_domain", {})})
    for sp in ["validation", "test"]:
        for prefix in ["active", "partial_mixture", "full_mixture"]:
            for metric in ["mean", "median", "p90", "max", "abs_mean", "abs_p90"]:
                metric_fields.append(f"{sp}_{prefix}_{metric}")
        for dom in domains:
            domain_fields.extend([
                f"{sp}_{dom}_active_mean", f"{sp}_{dom}_active_abs_mean",
                f"{sp}_{dom}_fullmixture_mean", f"{sp}_{dom}_fullmixture_rows",
            ])
    fields = base_fields + metric_fields + domain_fields + ["validation_fullmixture_rows", "test_fullmixture_rows"]
    for r in raw["results"]:
        flat = {
            "method": r["method"],
            "physical_bytes": r["physical_bytes"],
            "effective_bits_per_original_parameter": r["effective_bits_per_original_parameter"],
            "evidence": r.get("evidence", "MEASURED activation SURROGATE teacher"),
            "quantized_metrics_measured_after_recode": "true",
        }
        for sp in ["validation", "test"]:
            for prefix in ["active", "partial_mixture", "full_mixture"]:
                for metric in ["mean", "median", "p90", "max", "abs_mean", "abs_p90"]:
                    flat[f"{sp}_{prefix}_{metric}"] = r[sp][prefix].get(metric, "")
            for dom in domains:
                aa = r[sp].get("active_by_domain", {}).get(dom, {})
                ff = r[sp].get("full_mixture_by_domain", {}).get(dom, {})
                flat[f"{sp}_{dom}_active_mean"] = aa.get("mean", "")
                flat[f"{sp}_{dom}_active_abs_mean"] = aa.get("abs_mean", "")
                flat[f"{sp}_{dom}_fullmixture_mean"] = ff.get("mean", "")
                flat[f"{sp}_{dom}_fullmixture_rows"] = ff.get("rows", "")
        flat["validation_fullmixture_rows"] = r["validation"]["full_mixture"].get("rows", 0)
        flat["test_fullmixture_rows"] = r["test"]["full_mixture"].get("rows", 0)
        flat_rows.append(flat)
    with (OUT / "RATE_DISTORTION.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(flat_rows)
    return flat_rows


def main():
    raw = json.loads((OUT / "phase6_raw.json").read_text())
    oracle = raw["oracle"]
    oracle["definitions"] = {
        "joint_nonlinear_swiglu": "router-probability-squared weighted exact diagonal first-order sensitivity of isolated SwiGLU expert outputs, including nonlinear gate/up gains and down-projection column norms",
        "diagonal_hessian": "projection-local router-weighted diagonal input/hidden covariance proxy without nonlinear down-projection coupling",
        "local_full_covariance_proxy": "router-weighted full-covariance interaction mass proxy without nonlinear gains; bounded local approximation, not a full inverse-Hessian method",
        "perturbation_error": "measured active-slot error after additive 1% global-RMS noise on validation positions; diagnostic only",
    }
    write_json(OUT / "SENSITIVITY_ORACLE.json", oracle)
    rows = write_rate_distortion_csv(raw)
    by = {r["method"]: r for r in rows}
    cov = raw["coverage"]
    resraw = {r["method"]: r for r in raw["results"]}

    def rr(name): return by[name]
    strict = min((r for r in rows if float(r["effective_bits_per_original_parameter"]) <= 1.12), key=lambda r: float(r["validation_partial_mixture_mean"]))
    res5 = rr("vq_d4_k16_resid_joint5pct")
    diag5 = rr("vq_d4_k16_resid_diag5pct")
    rand5 = rr("vq_d4_k16_resid_random5pct")
    vq05 = rr("vq_d8_k16")
    vq1 = rr("vq_d4_k16")
    vq2 = rr("vq_d4_k256")
    rht2 = rr("rht_scalar2")
    scalar2 = rr("scalar_uniform2")

    # augment physical storage with deployment interpretation
    phys = json.loads((OUT / "PHYSICAL_STORAGE.json").read_text())
    for cand in phys.get("candidates", {}).values():
        if "codebook_bytes" in cand and "input_scale_bytes" not in cand:
            cand["input_scale_bytes"] = int(cand.get("extra_bytes", 0)) - int(cand.get("codebook_bytes", 0))
    phys["container_design"] = {
        "entropy_stream": "compact canonical Huffman over uint16 symbols; one shared stream per candidate family; exact bit offsets per matrix block; compact sparse symbol/length table",
        "scalar_widthmap": "implicit for uniform widths; fixed 2 bits/group for mixed widths; scales and min values BF16 per 256-weight group",
        "vector_quantization": "shared BF16 codebook per projection family; indices entropy-coded; no per-expert dense BF16 reconstruction required by format",
        "residual": "bitmap per 256-weight group plus entropy-coded q8 affine residual values and BF16 min/scale",
        "measured_csv_defect_fix": "all Phase 6 quantized validation/test metrics are measured after recoding; absent metrics are not inherited from BF16 rows",
    }
    phys["fused_decode_feasibility"] = {
        "scalar_affine": "feasible in principle: affine dequantization is one multiply-add per weight in registers; Huffman decode is sequential and is the dominant unmeasured CPU overhead",
        "shared_rht": "quality-compatible without dense inverse because xQ can be computed once per token for gate/up and hQ once per active expert for down; adds O(n log n) transform FLOPs, small relative to dense expert MACs but nonzero",
        "vector_quantization": "feasible in principle: diagonal input-column scaling can be applied once to the activation vector, then centroid lookup is fused into matmul; no dense BF16 matrix materialization; sequential entropy index decode remains unmeasured overhead",
        "selective_residual": "bitmap/q8 correction can be fused with dequantization; small extra memory traffic and additions, no extra matrix multiplication",
        "not_implemented": "no production CPU kernel, no measured decode latency, no claim that entropy decoding satisfies deployment throughput",
    }
    write_json(OUT / "PHYSICAL_STORAGE.json", phys)

    table = []
    for r in rows:
        table.append(
            f"| {r['method']} | {f(r['effective_bits_per_original_parameter'])} | {f(r['validation_partial_mixture_mean'])} | {f(r['validation_partial_mixture_p90'])} | {f(r['validation_full_mixture_mean'])} | {r['validation_fullmixture_rows']} | {f(r['test_partial_mixture_mean'])} |"
        )

    codec_md = f"""# CODEC_DESIGN — Phase 6 sensitivity-aware entropy-constrained expert coding

## Scope и evidence labels

Исследован CPU-only subset layer 0/top32 calibration-frequency convenience experts из original BF16 checkpoint. Original expert identities и top-8 routing сохранены; pruning не использовался. Routed activations реальные из controlled llama.cpp capture, но input distribution — **SURROGATE** относительно full BF16 teacher. Все quality numbers являются isolated-layer functional measurements, не end-to-end validation.

Validation/test не использовались для sensitivity estimation, codebook training, bit allocation, residual selection или tuning. Exact row overlap: calibration/validation `{cov['exact_row_overlap']['calibration_validation']}`, calibration/test `{cov['exact_row_overlap']['calibration_test']}`, validation/test `{cov['exact_row_overlap']['validation_test']}`.

## Связь с предыдущими Phase/PR

- PR #13 (`devin/phase4-expert-qat`): QAT локально улучшал Q2/Q3 surrogate, но minimum implemented E256 nonuniform-Q2 storage был 8.307 GB только для experts; strict average precision около 1.12 bits/param осталась недостигнутой.
- PR #17 (`devin/phase5-gpu-functional-qat`): exact QMoE layer10 dictionary/QAT candidate достиг 0.907429 effective bpw, но full routed mixture mean error был 1.057283; endpoint QAT улучшил bounded subset error, но не приблизил quality gate.
- PR #18 (`devin/phase5-functional-expert-codes`): shared basis/functional residual factorization дал STOP/NO-GO уже при true-2x compression; 4x sub-bit variants были catastrophic.
- Ранние Phase 2–3 post-hoc quantization/permutation/shared-weight failures не повторяются напрямую. Здесь проверяется другой вопрос: может ли nonuniform sensitivity-aware representation с exact entropy accounting улучшить rate-distortion frontier.

## Изученные методы

Проверены оригинальные papers/implementations:

- **QuIP** ([arXiv:2307.13304](https://arxiv.org/abs/2307.13304)): incoherence processing через random orthogonal transforms и adaptive rounding под quadratic proxy.
- **QuIP#** ([arXiv:2402.04396](https://arxiv.org/abs/2402.04396), [implementation](https://github.com/Cornell-RelaxML/quip-sharp)): randomized Hadamard transform, vector quantization с E8 lattice codebooks и fine-tuning.
- **AQLM** ([arXiv:2401.06118](https://arxiv.org/abs/2401.06118), [implementation](https://github.com/vahe1994/AQLM)): additive multi-codebook quantization, input-adaptive codebook learning и joint optimization.
- **VPTQ** ([arXiv:2409.17066](https://arxiv.org/abs/2409.17066), [implementation](https://github.com/microsoft/VPTQ)): Hessian/second-order-guided vector post-training quantization и residual vector codebooks.
- Outlier-aware quantization и learned entropy-constrained VQ рассмотрены как motivation для selective residual и exact entropy accounting.

Эти методы **не объявляются совместимыми с Qwen4**. Здесь протестированы только bounded CPU reimplementations/inspired combinations, а не полные official pipelines.

## Реализованные physical formats

### 1. Scalar affine + exact entropy coding

- group size 256 weights;
- BF16 min/scale per group;
- uniform 1/2/3-bit или sensitivity-mixed widths;
- mixed widthmap: fixed 2 bits/group;
- quantized symbols remapped into disjoint width contexts before entropy coding;
- compact canonical Huffman over uint16 symbols;
- exact bit offsets per matrix block для random access;
- header/table/offsets/padding включены в bytes.

### 2. Shared sign-flipped Hadamard incoherence transform

Используется deterministic normalized Hadamard transform с random sign flips из fixed seed. Это bounded approximation QuIP/QuIP# incoherence processing, но без official LDLQ/E8 lattice pipeline. В storage transform не занимает dense matrix bytes. Fused inference алгебраически возможен через `xQ @ Z^T`; numerical check max abs error записан в `PHYSICAL_STORAGE.json`.

### 3. Sensitivity-scaled shared vector quantization

- shared codebook per projection family (`gate`, `up`, `down`), а не per-expert dense tables;
- vector dimensions 4/8;
- K=16/32/64/256;
- per-input-column joint-SwiGLU sensitivity scaling как bounded approximation Hessian-aware transform coding; scales clipped to [1e-2,1e2], хранятся BF16 и включены в bytes;
- BF16 scaled-space codebook entries; decode делит centroid на corresponding input-column scale;
- exact Huffman-coded vector indices;
- не реализованы official E8 lattice, additive multi-codebook beam search и inverse-Hessian VPTQ optimization.

### 4. Selective q8 residual correction

После compact base выбираются top groups по `sensitivity * residual^2` на calibration weights/activations. Для selected groups хранятся bitmap, BF16 min/scale и entropy-coded q8 residual. Это deployable-style sparse correction, а не oracle cheating: positions/scales/payload полностью включены в byte accounting.

## Rate-distortion curve

`mean/p90` — per-row relative L2 error. `partial` rows содержат только слоты, попавшие в выбранный expert subset, и являются diagnostic; `full-top8` rows содержат все 8 selected slots и являются exact joint routed mixture внутри этого layer. Absolute errors приведены в `RATE_DISTORTION.csv` как `*_abs_mean`/`*_abs_p90`; per-domain active/fullmixture metrics также включены в CSV.

| method | eff bits/param | validation partial mean | partial p90 | full-top8 mean | full rows | test partial mean |
|---|---:|---:|---:|---:|---:|---:|
""" + "\n".join(table) + f"""

## Что показал sensitivity oracle

Joint nonlinear SwiGLU sensitivity сильно concentrated по individual weights: top 1% weights несут `{f(oracle['weight_mass_fraction']['0.01'])}` доли sensitivity mass, top 5% — `{f(oracle['weight_mass_fraction']['0.05'])}`, top 10% — `{f(oracle['weight_mass_fraction']['0.1'])}`. Но group-level concentration слабее: top 5% groups — `{f(oracle['group_mass_fraction']['0.05'])}`, top 20% groups — `{f(oracle['group_mass_fraction']['0.2'])}`. Поэтому selective group residual не может использовать большую часть weight-level concentration без дорогого position overhead.

Input covariance directions concentrated: top 1% directions несут `{f(oracle['directions']['0.01'])}` covariance mass, top 5% — `{f(oracle['directions']['0.05'])}`. Log Pearson correlation joint-vs-diagonal sensitivity составляет `{f(oracle['log_pearson']['joint_vs_diag'])}`, то есть nonlinear SwiGLU ranking заметно отличается от diagonal Hessian ranking. Joint-vs-independent-full/local-covariance-proxy correlation составляет только `{f(oracle['log_pearson']['joint_vs_fullcov'])}`; top-5 weight mass для diagonal/fullcov/joint равен `{f(oracle['methods']['diagonal_hessian']['top5_weight_mass'])}`/`{f(oracle['methods']['local_full_covariance_proxy']['top5_weight_mass'])}`/`{f(oracle['methods']['joint_nonlinear_swiglu']['top5_weight_mass'])}`. Следовательно, nonlinear down-projection gain — необходимая часть sensitivity model; input covariance сохраняет часть top-weight signal, но воспроизводит joint ranking только частично.

Empirical oracle perturbation diagnostic на validation slots использует одинаковый additive 1% global-RMS noise и меняет только выбранные positions. Active relative-L2: joint top5 `{f(oracle.get('perturbation',{}).get('joint_top5pct',{}).get('active_mean'))}`, diagonal top5 `{f(oracle.get('perturbation',{}).get('diag_top5pct',{}).get('active_mean'))}`, fullcov top5 `{f(oracle.get('perturbation',{}).get('fullcov_top5pct',{}).get('active_mean'))}`, random5 `{f(oracle.get('perturbation',{}).get('random5pct',{}).get('active_mean'))}`, joint bottom5 `{f(oracle.get('perturbation',{}).get('joint_bottom5pct',{}).get('active_mean'))}`. Это direct functional-error evidence, что joint nonlinear ranking лучше identifies damaging weights, но не deployable codec.

Measured selective-residual comparison при одинаковом base и почти одинаковых bytes:

- joint selector: partial mean `{f(res5['validation_partial_mixture_mean'])}` при `{f(res5['effective_bits_per_original_parameter'])}` bits;
- diagonal selector: `{f(diag5['validation_partial_mixture_mean'])}` при `{f(diag5['effective_bits_per_original_parameter'])}` bits;
- random selector: `{f(rand5['validation_partial_mixture_mean'])}` при `{f(rand5['effective_bits_per_original_parameter'])}` bits.

Joint sensitivity действительно лучше random/diagonal diagnostic, но improvement мал и не приближает candidate к quality gate.

## Fused decode feasibility

- **Scalar affine:** dequantization можно fuse в inner product как multiply-add в registers; dense BF16 reconstruction не требуется. Однако Huffman decode sequential и является unmeasured CPU overhead.
- **RHT:** inverse dense transform не нужен, если применить transform к input. Gate/up transform переиспользуется между experts; down transform выполняется per active expert. Дополнительные `O(n log n)` FLOPs малы относительно dense MACs, но не нулевые.
- **VQ:** centroid lookup можно fuse в matmul. Поскольку scaling диагонален по input columns, `W_hat[:,j]=C[:,r(j)]/s_j` эквивалентно умножению input vector on `1/s_j` один раз per token/expert перед lookup-matmul; per-weight inverse multiply и dense BF16 reconstruction не требуются. Codebook и column scales малы/shared. Sequential entropy index decode — главный runtime риск.
- **Residual:** bitmap/q8 correction можно fuse с base decode; extra memory traffic небольшой при 1–5% selected groups.

Ни один runtime kernel не реализован; это feasibility analysis, не throughput evidence.
"""
    (RES / "CODEC_DESIGN.md").write_text(codec_md)

    # Decision report
    best_strict = strict
    decision = f"""# DECISION — Phase 6 sensitivity-aware entropy-constrained expert coding

## Verdict

**NO-GO для tested bounded CPU implementation. INCONCLUSIVE для exact official QuIP#/AQLM/VPTQ-style pipelines. BLOCKED для representative MoE/domain PASS из-за insufficient coverage.**

## Количественный итог

Strict low-bit region около ≤1.12 effective bits/original parameter не сохраняет routed expert functions:

- лучший measured strict candidate `{best_strict['method']}`: `{f(best_strict['effective_bits_per_original_parameter'])}` bits, validation partial mixture mean `{f(best_strict['validation_partial_mixture_mean'])}`, p90 `{f(best_strict['validation_partial_mixture_p90'])}`, full-top8 mean `{f(best_strict['validation_full_mixture_mean'])}` на только `{best_strict['validation_fullmixture_rows']}` rows; reserved test подтверждает catastrophic scale: partial mean `{f(best_strict['test_partial_mixture_mean'])}`, full-top8 mean `{f(best_strict['test_full_mixture_mean'])}` на `{best_strict['test_fullmixture_rows']}` rows;
- `vq_d8_k16` при `{f(vq05['effective_bits_per_original_parameter'])}` bits: partial mean `{f(vq05['validation_partial_mixture_mean'])}`;
- `vq_d8_k16_resid_joint5pct` около 0.90 bits (`{f(rr('vq_d8_k16_resid_joint5pct')['effective_bits_per_original_parameter'])}`): partial mean `{f(rr('vq_d8_k16_resid_joint5pct')['validation_partial_mixture_mean'])}`;
- `vq_d4_k16` при `{f(vq1['effective_bits_per_original_parameter'])}` bits: partial mean `{f(vq1['validation_partial_mixture_mean'])}`;
- `vq_d4_k16_resid_joint2pct` около 1.12 bits (`{f(rr('vq_d4_k16_resid_joint2pct')['effective_bits_per_original_parameter'])}`): partial mean `{f(rr('vq_d4_k16_resid_joint2pct')['validation_partial_mixture_mean'])}`;
- даже `vq_d4_k256` при `{f(vq2['effective_bits_per_original_parameter'])}` bits: partial mean `{f(vq2['validation_partial_mixture_mean'])}`, p90 `{f(vq2['validation_partial_mixture_p90'])}`, full-top8 mean `{f(vq2['validation_full_mixture_mean'])}` на `{vq2['validation_fullmixture_rows']}` rows.

Quality gate был mean ≤0.05 и p90 ≤0.10. Даже почти 2-bit VQ остаётся примерно в 9 раз хуже mean gate и не является evidence качества. Поэтому negative result не зависит от нехватки нескольких процентов quality.

**PROJECTED full-E256 storage context** (используя Phase 4 theoretical metadata-free 1-bit E256 baseline 4,026,531,840 bytes): best strict candidate `{best_strict['method']}` соответствовал бы примерно `{int(4026531840*float(best_strict['effective_bits_per_original_parameter'])):,}` bytes против strict expert budget 4,508,783,104 bytes. То есть strict expert-only byte budget сам по себе почти достижим, но measured routed quality catastrophic. Для conservative complete-model Phase 4 floor 1,738,903,048 bytes это всё равно слишком много; это не end-to-end validation и не полный checkpoint size.

## Сравнение representation choices

- Shared sensitivity-scaled VQ намного лучше scalar affine при comparable/smaller bytes: `vq_d4_k64` дает partial mean `{f(rr('vq_d4_k64')['validation_partial_mixture_mean'])}` при `{f(rr('vq_d4_k64')['effective_bits_per_original_parameter'])}` bits, тогда как scalar uniform2 дает `{f(scalar2['validation_partial_mixture_mean'])}` при `{f(scalar2['effective_bits_per_original_parameter'])}` bits.
- Controlled VQ ablation при одинаковом scale-metadata overhead: sensitivity-scaled `vq_d4_k16` partial mean `{f(rr('vq_d4_k16')['validation_partial_mixture_mean'])}` при `{f(rr('vq_d4_k16')['effective_bits_per_original_parameter'])}` bits против unscaled `vq_d4_k16_noscale` `{f(rr('vq_d4_k16_noscale')['validation_partial_mixture_mean'])}` при `{f(rr('vq_d4_k16_noscale')['effective_bits_per_original_parameter'])}` bits. Scaling уменьшает entropy rate, но не улучшает quality сам по себе.
- RHT улучшает scalar2 с `{f(scalar2['validation_partial_mixture_mean'])}` до `{f(rht2['validation_partial_mixture_mean'])}` при почти одинаковых bytes, но ошибка остаётся catastrophic.
- Mixed precision внутри matrices не образует competitive Pareto point в tested scalar form: low bit groups dominated by catastrophic binary endpoint error, а entropy/scale overhead делает resulting bits хуже nominal target.
- Selective q8 residual улучшает VQ base (`vq_d4_k16` partial `{f(vq1['validation_partial_mixture_mean'])}` → joint5 `{f(res5['validation_partial_mixture_mean'])}`), но недостаточно и увеличивает size до `{f(res5['effective_bits_per_original_parameter'])}` bits.

## Sensitivity oracle вывод

Functional sensitivity действительно неuniform: top 5% weights содержат `{f(oracle['weight_mass_fraction']['0.05'])}` joint sensitivity mass. Empirical perturbation validation diagnostic подтверждает ranking: joint top5 error `{f(oracle.get('perturbation',{}).get('joint_top5pct',{}).get('active_mean'))}` против random `{f(oracle.get('perturbation',{}).get('random5pct',{}).get('active_mean'))}` и joint bottom5 `{f(oracle.get('perturbation',{}).get('joint_bottom5pct',{}).get('active_mean'))}`; diagonal/fullcov значения — `{f(oracle.get('perturbation',{}).get('diag_top5pct',{}).get('active_mean'))}`/`{f(oracle.get('perturbation',{}).get('fullcov_top5pct',{}).get('active_mean'))}`. Однако storage-feasible group selection видит только top 5% groups с `{f(oracle['group_mass_fraction']['0.05'])}` mass. Joint residual selector лучше random (`{f(res5['validation_partial_mixture_mean'])}` vs `{f(rand5['validation_partial_mixture_mean'])}`), но эффект мал. Это означает, что sensitivity-aware selection полезна как diagnostic/second-order refinement, но сама по себе не решает sub-1.2-bit expert coding.

## Domain/frequency coverage

Frequency coverage insufficient для representative claim: validation median slots/expert `{cov['experts']['validation']['median']}`, only `{cov['experts']['validation']['ge32']}/32` experts имеют ≥32 validation slots; full-top8 rows всего `{best_strict['validation_fullmixture_rows']}`. Domain coverage тоже limited: validation содержит только `{cov['domains']['validation'].get('python',0)}` python rows, `{cov['domains']['validation'].get('math',0)}` math rows и `{cov['domains']['validation'].get('javascript',0)}` javascript rows. Domain-specific active errors для best selective candidate catastrophic во всех sufficiently represented domains, но separated domain regression verdict — **BLOCKED**, не PASS.

## Leakage/evidence audit

- calibration/validation/test exact row overlap = 0;
- validation/test не использовались для training/allocation/tuning;
- BF16 expert weights являются reference;
- activation distribution — SURROGATE relative to full BF16 teacher;
- quantized metrics measured after recoding; Phase 6 CSV не наследует BF16 `fullcovered_mixture_p90` или другие quantized metrics.

## Что не доказано

Это не доказательство невозможности всех algorithms. Не реализованы exact official QuIP# E8 lattice/LDLQ, AQLM additive beam search/joint block optimization, learned entropy-constrained VQ и full inverse-Hessian VPTQ. Они могут улучшить rate-distortion, но должны быть проверены экспериментально с физическими bytes и routed functional error.

## GO/NO-GO ответ

**Можно ли сохранить высокочувствительную часть функции и агрессивно кодировать остальную для practical ≤1.12 bits/param?** В tested bounded implementation — **нет**. Наиболее перспективное направление — sensitivity/hessian-aware vector quantization plus selective residual и fused entropy decoding, но текущий rate-distortion frontier остаётся catastrophic даже около 2 bits/param.

## Воспроизведение

```bash
# Если data/phase5_activation_dump_test отсутствует, сначала подготовьте capture.
# Скрипт требует локальный llama.cpp checkout с activation hook patch и external
# model shards; веса не коммитятся. Пути переопределяются LLAMA_CPP_ROOT/MODEL_FIRST/NGRAM_BF16/OUT_DIR/CORPUS.
# OUT_DIR для нового capture должен отсутствовать или быть пустым; script не удаляет старые captures.
# Capture пишет capture_manifest.json и копии corpus/domain labels; runner читает их
# и проверяет sha256. Для non-default OUT_DIR передайте тот же путь через --activation-dump.
# Custom corpus требует sidecar <corpus>.domains с одной меткой на строку либо --domain-labels.
# Tokenizer-compatible JSON автоматически кешируется из pinned HF revision, если --tokenizer не задан.
experiments/phase6/entropy_expert_coding/capture_mixed_activations.sh
PYTHONPATH=src:. python3 experiments/phase6/entropy_expert_coding/run_phase6_screen.py --experts 32
python3 experiments/phase6/entropy_expert_coding/make_phase6_deliverables.py
PYTHONPATH=src:. python3 -m pytest -q tests/test_phase6_entropy_expert_coding.py
```

Packaged activation corpus sha256: `2787edf528c0db8647bb5967a74ae70fa31a36689508052125b76212c8cfa4eb`.

Raw artifacts: `results/phase6/entropy_expert_coding/phase6_raw.json`, `RATE_DISTORTION.csv`, `SENSITIVITY_ORACLE.json`, `PHYSICAL_STORAGE.json`.
"""
    (RES / "DECISION.md").write_text(decision)
    print("deliverables written")


if __name__ == "__main__":
    main()
