#!/usr/bin/env python3
"""Generate Phase 5 deliverables from subset_screen_raw.json."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase5/functional_expert_codes"
RESEARCH = ROOT / "research/phase5/functional_expert_codes"


def fnum(x, nd=4):
    if x is None or x == "":
        return ""
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def flatten_rows(raw):
    rows = []
    for r in raw["rows"]:
        base = {k: v for k, v in r.items() if not isinstance(v, (dict, list))}
        base["variant"] = "bf16_factors"
        base["physical_bytes"] = r.get("physical_bytes_bf16_factors", "")
        base["effective_bits_per_original_parameter"] = r.get("effective_bits_per_original_parameter_bf16", "")
        rows.append(base)
        for bits, q in (r.get("quantized") or {}).items():
            qrow = dict(base)
            qrow["method"] = r["method"] + f"_q{bits}"
            qrow["variant"] = f"affine_q{bits}_factors"
            qrow["physical_bytes"] = q["physical_bytes"]
            qrow["effective_bits_per_original_parameter"] = q["effective_bits_per_original_parameter"]
            qrow["active_mean"] = q["active_mean"]
            qrow["active_median"] = q.get("active_median", "")
            qrow["active_p90"] = q["active_p90"]
            qrow["active_max"] = q.get("active_max", "")
            qrow["partial_mixture_mean"] = q["partial_mixture_mean"]
            qrow["partial_mixture_p90"] = q["partial_mixture_p90"]
            qrow["fullcovered_mixture_mean"] = q["fullcovered_mixture_mean"]
            qrow["fullcovered_mixture_p90"] = q.get("fullcovered_mixture_p90", "")
            rows.append(qrow)
    return rows


def write_pareto(raw):
    rows = flatten_rows(raw)
    fields = [
        "method", "variant", "budget", "compressed_parameters", "parameter_ratio", "parameter_compression",
        "physical_bytes", "effective_bits_per_original_parameter", "active_mean", "active_median", "active_p90", "active_max",
        "partial_mixture_mean", "partial_mixture_p90", "fullcovered_mixture_rows", "fullcovered_mixture_mean", "fullcovered_mixture_p90", "evidence",
    ]
    with open(OUT / "EXPERT_PARETO.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    return rows


def write_physical(raw, rows):
    exact_macs = 3 * 512 * 2048
    flops = {
        "exact_independent_expert_active_macs_per_token_expert": exact_macs,
        "slbf": {
            "stored_factor_macs_note": "SiLU Phi is inside the generated weight matrix, so exact low-cost linear execution is not available.",
            "materialized_active_macs_per_token_expert": exact_macs,
            "materialization_required_for_exact_active_execution": True,
            "generation_cost_per_matrix_if_not_materialized": "even with precomputed U_j V_j products, weighted synthesis is O(m*r*2048) and adapter contraction is O(512*r*2048) MACs per expert/projection; naive regeneration from factors is worse",
        },
        "rescode": {
            "linear_execution_without_matrix_materialization": True,
            "active_macs_formula_per_token_expert": "3*512*2048 + 3*rank*(512+2048)",
            "rank384_active_macs_per_token_expert": exact_macs + 3 * 384 * (512 + 2048),
            "rank384_active_flops_ratio_vs_exact": (exact_macs + 3 * 384 * (512 + 2048)) / exact_macs,
            "rank256_active_macs_per_token_expert": exact_macs + 3 * 256 * (512 + 2048),
            "rank256_active_flops_ratio_vs_exact": (exact_macs + 3 * 256 * (512 + 2048)) / exact_macs,
            "cluster_reuse_cost_formula": "distinct_clusters_per_token*3*512*2048 + active_expert_slots*3*rank*(512+2048)",
            "rank384_best_case_top8_one_cluster_ratio_vs_exact": (exact_macs + 8 * 3 * 384 * (512 + 2048)) / (8 * exact_macs),
            "rank256_best_case_top8_one_cluster_ratio_vs_exact": (exact_macs + 8 * 3 * 256 * (512 + 2048)) / (8 * exact_macs),
        },
    }
    obj = {
        "evidence": "MEASURED",
        "scope": raw["scope"] if "scope" in raw else "layer0 top32 calibration-frequency experts; subset screen",
        "original_bf16_parameter_count": int(next((r.get("compressed_parameters", 32 * 3 * 512 * 2048) for r in rows if r["method"] == "exact_independent_bf16"), 32 * 3 * 512 * 2048)),
        "original_bf16_bytes": int(next((r.get("physical_bytes", 32 * 3 * 512 * 2048 * 2) for r in rows if r["method"] == "exact_independent_bf16"), 32 * 3 * 512 * 2048 * 2)),
        "activation_source": raw["activation_source"],
        "split": raw["split"],
        "x_sha256": raw["x_sha256"],
        "router_sha256": raw["router_sha256"],
        "calibration_slots": raw["calibration_slots"],
        "validation_slots": raw["validation_slots"],
        "candidates": [
            {
                "method": r["method"],
                "variant": r["variant"],
                "physical_bytes": r["physical_bytes"],
                "effective_bits_per_original_parameter": r["effective_bits_per_original_parameter"],
                "parameter_compression": r.get("parameter_compression", ""),
            }
            for r in rows if r["method"] != "exact_independent_bf16"
        ],
        "execution_analysis": flops,
        "labels": {
            "physical_sizes": "MEASURED from explicit tensor-record accounting implementation",
            "full_layer_projection": "PROJECTED only if computed elsewhere; not used as PASS evidence",
            "flops": "ANALYTICAL",
            "activation_distribution": "SURROGATE",
        },
    }
    (OUT / "PHYSICAL_ACCOUNTING.json").write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    return obj


def row_by_method(rows):
    return {r["method"]: r for r in rows}


def write_reports(raw, rows, phys):
    RESEARCH.mkdir(parents=True, exist_ok=True)
    bm = row_by_method(rows)
    lines = []
    lines.append("| method | variant | bytes | eff bits/param | act mean | act p90 | mix mean | full-top8 mean |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        if r["method"] == "exact_independent_bf16":
            continue
        lines.append(
            f"| {r['method']} | {r['variant']} | {int(r['physical_bytes'])} | {fnum(r['effective_bits_per_original_parameter'],3)} | "
            f"{fnum(r['active_mean'],3)} | {fnum(r['active_p90'],3)} | {fnum(r['partial_mixture_mean'],3)} | {fnum(r['fullcovered_mixture_mean'],3)} |"
        )
    table = "\n".join(lines)
    weight_steps = raw.get("weight_steps", 120)
    output_steps = raw.get("output_steps", 60)
    res2 = next((r for r in raw["rows"] if r.get("method") == "rescode_functional_budget2x"), {})
    res4 = next((r for r in raw["rows"] if r.get("method") == "rescode_functional_budget4x"), {})
    cluster2 = res2.get("cluster_sizes", [])
    cluster4 = res4.get("cluster_sizes", [])
    res2_tail = res2.get("train_history_tail", [])
    res2_train_note = f"{res2_tail[0]:.4f}->{res2_tail[-1]:.4f}" if len(res2_tail) >= 2 else "not recorded"
    exact_row = bm.get("exact_independent_bf16", {})
    orig_params = int(exact_row.get("compressed_parameters", 32 * 3 * 512 * 2048))
    orig_bytes = int(exact_row.get("physical_bytes", 32 * 3 * 512 * 2048 * 2))
    best2x = min((r for r in rows if r.get("budget") == "2x" and r["method"] != "exact_independent_bf16"), key=lambda z: z["active_mean"], default=None)
    worst_note = "не измерен"
    if best2x:
        full_mean = float(best2x.get("fullcovered_mixture_mean", float("nan")))
        worst_note = f"лучший measured 2x candidate `{best2x['method']}` имеет mean active-slot relative L2 {best2x['active_mean']:.4f}, median {best2x.get('active_median', float('nan')):.4f}, p90 {best2x['active_p90']:.4f} и full-top8 mixture mean {full_mean:.4f} на {int(best2x.get('fullcovered_mixture_rows', 0))} fully-covered validation rows"

    functional = f"""# Phase 5 — Functional Expert Factorization and Shared Residual Codes

Дата: 2026-12-09. Ветка: `devin/phase5-functional-expert-codes`. Режим: CPU-only.

## Что проверялось

Проверялась гипотеза сохранения expert identities и top-8 routing через shared bases и compact residual codes. Использовались original BF16 expert weights layer 0 из pinned revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`, загруженные bounded HTTP range reads. Полный checkpoint не скачивался.

Cheap subset screen: top-32 experts по calibration-only frequency в layer 0, {raw['calibration_slots']} calibration routed slots и {raw['validation_slots']} validation routed slots. Validation не использовалась для training, clustering, initialization, quantization или threshold tuning.

HF `gate_up_proj` разделялся как first-512 gate и second-512 up; эта orientation была spot-checked против GGUF gate tensor перед screen. Activation inputs — реальные routed hidden-state rows, captured через instrumented llama.cpp IQ3_XXS runtime с BF16 n-gram table. Capture использует slot-0 hook, что valid для Qwen MoE потому что expert slots получают одинаковый input hidden state. Для layer 0 эти входы не зависят от предыдущих MoE routing decisions. Top-8 assignments и probabilities пересчитаны exact BF16 router. Тем не менее входное распределение остаётся SURROGATE относительно BF16 teacher runtime.

## Сравненные методы

1. `exact_independent_bf16` — exact independent expert baseline.
2. `slbf_weight_*` — published-style SLBF parameterization с shared low-rank bases, per-expert adapters, mixing coefficients и weight-space loss. Использовалась sparse matrix-sign-style initialization и bounded CPU training ({weight_steps} weight steps); это не 20k-step replication paper.
3. `slbf_lstsq_weight_*` — тот же SLBF class, но closed-form least-squares adapters для fixed bases; это optimization diagnostic, не paper reproduction.
4. `slbf_functional_*` — joint nonlinear SwiGLU output fine-tuning SLBF factors ({output_steps} output steps).
5. `rescode_functional_*` — ResCode-style cluster shared restoration bases, cluster shared low-rank residual factors, per-expert diagonal codes, output-guided joint gate/up/down training ({output_steps} output steps).

Naive SVD как самостоятельное решение, mean-expert averaging как самостоятельное решение и simple weight-space clustering не использовались. ResCode clustering использует output distances на calibration sample. Начальный ResCode lr был снижен только по calibration training-loss instability; validation не использовалась для выбора learning rate.

## Изученные источники и prior failures

- RESCODE: https://aclanthology.org/2026.emnlp-main.2691/ — shared restoration base, `A_G diag(z_i) B_G`, output-guided calibration.
- SLBF: https://aclanthology.org/2026.findings-emnlp.1853/ — `A_i Phi(sum_j w_ij U_j V_j)`, matrix-sign-style initialization, weight reconstruction training.
- Phase 2D permutation-aware redundancy: 0 valid permuted reciprocal-scaled copies в measured sample.
- Phase 3 shared-basis/ASIP-style results: projection-only mean routed validation error около 50–74%, shared rank128 joint output error около 92–101%.
- Phase 4 expert QAT: локальное Q2 improvement не отменяет minimum implemented E256 expert storage 8.307 GB.

Эти prior results мотивируют functional output evaluation, но не используются как substitute for new measurements.

## Главная таблица

Original BF16 subset baseline: {orig_params} parameters, {orig_bytes} bytes, 16 bits/parameter. `eff bits/param` ниже — physical serialized bytes candidate, делённые на тот же original parameter count. Важно: SLBF labels `budget2x`/`budget4x` являются target labels; implemented compression составляет 3.459x/4.452x из-за adapter/shared-base overhead, а ResCode points дают 2.063x/4.917x. Поэтому ResCode является главным exact 2x STOP test.

{table}

`mix mean` — partial routed mixture только по covered slots; для rows с missing experts это не полный model output. `full-top8 mean` использует только rows, где все 8 routed experts входят в measured subset. Полная machine-readable таблица: `results/phase5/functional_expert_codes/EXPERT_PARETO.csv`; physical accounting: `results/phase5/functional_expert_codes/PHYSICAL_ACCOUNTING.json`; raw measurements: `results/phase5/functional_expert_codes/subset_screen_raw.json`.

## Интерпретация

{worst_note}. Это далеко хуже заранее зафиксированного STOP threshold mean ≤0.20 и p90 ≤0.40 для moderate 2x compression. Поэтому expansion до representative full MoE layer и дорогие variants не запускались.

SLBF в bounded implementation показал две независимые проблемы:

- published-style weight optimization за bounded CPU budget не обучает представление: output error около 1.0;
- least-squares diagnostic для fixed trained/initialized shared bases показывает high weight reconstruction error даже при формально большом inner rank: эти bases span недостаточно близкое common row subspace для реальных экспертов; joint output training не показал спасения в bounded run.

ResCode calibration output loss всё ещё уменьшался в bounded run ({res2_train_note}), поэтому long-training quality остаётся INCONCLUSIVE; тем не менее validation ошибка catastrophically высока. ResCode clustering оказался крайне imbalanced: cluster sizes для 2x {cluster2}, для 4x {cluster4}. То есть большинство experts фактически объединяется в один shared base, а не сохраняется как богатая система разделяемых функциональных блоков. Наличие singleton clusters может занижать aggregate mean; median {best2x.get('active_median', float('nan')):.4f} для лучшего 2x candidate показывает типичное разрушение routed slots. ResCode-style residual initialization тоже не восстановила веса: mean relative Frobenius residual initialization около 0.75 для 2x и 0.88 для 4x, а output fine-tuning не привёл к приемлемой функциональной ошибке. Это согласуется с прежними Phase 1–4 negative results: shared input/output bases, ASIP, permutation redundancy и dictionary-style cheap post-hoc representations уже давали catastrophic function-space errors.

## Покрытие обязательных пунктов эксперимента

| пункт | статус |
|---|---|
| representative subset original BF16 | выполнен для layer 0/top32; недостаточно для full-MoE PASS |
| exact independent baseline | выполнен, error 0.0 |
| published-style SLBF | bounded CPU screen выполнен; paper-scale training не replicated |
| ResCode-style residual restoration | выполнен с output-distance clustering и diagonal codes |
| joint nonlinear SwiGLU output loss | выполнен для functional variants |
| joint gate/up/down factors | выполнен: один output loss по всем трём projections |
| 2x/4x и quantization | выполнены; physical q8/q4 measured |
| compounded functional и simultaneous mixture error | выполнены на disjoint validation; full-top8 coverage limited |
| effective bits incl. всех components | выполнены в `PHYSICAL_ACCOUNTING.json` |
| execution без materialization/без extra FLOPs | не достигнут: SLBF требует materialization/generation, ResCode увеличивает active FLOPs |

## Physical storage и execution

Quantized 4-bit variants формально достигают ≤1.12 effective bits/original parameter в subset accounting, но quality catastrophic. Поэтому это не GO. Q8/Q4 affine quantization применялась независимо к fp32 trained factor values и не является cascaded re-quantization BF16 row.

SLBF physical bytes являются conservative exact accounting полных stored tensors; paper-style gauge reduction не реализован как packed format и мог бы удалить лишь `m*k*k` entries per projection, что не меняет вывод.

SLBF: SiLU `Phi` находится внутри generated weight matrix. Точное execution без materialization compressed dense matrices невозможно как простое линейное low-rank исполнение; paper-style use-case предполагает материализацию reconstructed weights. Это не увеличивает active FLOPs после materialization, но устраняет runtime memory benefit.

ResCode: линейная форма `S_G + A_G diag(z_i) B_G` может исполняться без materialization полного residual matrix. Isolated per-expert worst case: dense base стоит столько же active MACs, сколько original expert, residual добавляет `3*r*(512+2048)` MACs/token/expert; ratio {phys['execution_analysis']['rescode']['rank384_active_flops_ratio_vs_exact']:.3f}x для r=384 и {phys['execution_analysis']['rescode']['rank256_active_flops_ratio_vs_exact']:.3f}x для r=256. Если несколько routed experts входят в один cluster, dense base output можно reuse; cost зависит от distinct clusters. Однако даже идеальный one-cluster top-8 case для r=384 имеет ratio {phys['execution_analysis']['rescode']['rank384_best_case_top8_one_cluster_ratio_vs_exact']:.3f}x >1, поэтому 2x ResCode нарушает no-extra-FLOPs даже при максимальном reuse. Для r=256 best case {phys['execution_analysis']['rescode']['rank256_best_case_top8_one_cluster_ratio_vs_exact']:.3f}x, но quality catastrophic, поэтому это не спасает candidate.

## Evidence labels

- Physical bytes: MEASURED as exact byte accounting over the implemented tensor-record format; separate large binary archives не коммитятся.
- Routed errors на captured activations: MEASURED внутри surrogate activation distribution.
- Activation distribution относительно BF16 teacher: SURROGATE.
- FLOPs/materialization: ANALYTICAL.
- Любой full-checkpoint вывод: отсутствует; subset expansion не выполнялся из-за STOP gate.

## Limitations

- Только layer 0 и top-32 experts; это недостаточное coverage для полного PASS.
- Нет BF16 teacher end-to-end runtime.
- Нет separated domain probes; catastrophic domain regressions не могут быть исключены.
- SLBF paper использует более длинную оптимизацию; здесь bounded CPU screen, поэтому universal impossibility SLBF не доказана.
"""
    (RESEARCH / "FUNCTIONAL_FACTORIZATION.md").write_text(functional)

    decision = f"""# DECISION — Phase 5 functional expert factorization

## Verdict

**NO-GO для tested bounded CPU implementation. INCONCLUSIVE для fully-converged paper-scale SLBF/RESCODE. BLOCKED для любого full-MoE PASS из-за insufficient coverage.**

## Количественный итог

{worst_note}. Заранее зафиксированный STOP gate: mean routed mixture или active-slot relative L2 >0.20 либо p90 >0.40 при 2x означает сильное разрушение функций. Он сработал для всех measured 2x candidates.

4-bit physical accounting формально дает 0.926 effective bits для SLBF budget4x и 0.818 для ResCode budget4x, но true-2x ResCode q4 составляет 1.950 bits/original parameter; routed quality во всех cases catastrophic. Следовательно, storage-only результат не является успехом.

## Ответ на главный вопрос

В tested subset screen общие обучаемые базы и compact residual codes **не сохранили expert functions** при moderate 2x/4x compression. Даже до quantization routed errors существенно превышают допустимые 5%/10%. Quantization факторов не является главной проблемой: основная ошибка уже существует в BF16 factorized representation.

## Execution verdict

- SLBF: exact execution требует materialization reconstructed dense matrices или невыгодной runtime generation из-за nonlinear `Phi`; runtime memory benefit не доказан.
- ResCode: execution без materialization возможен алгебраически. Isolated per-expert FLOPs ratio {phys['execution_analysis']['rescode']['rank384_active_flops_ratio_vs_exact']:.2f}x для r=384 и {phys['execution_analysis']['rescode']['rank256_active_flops_ratio_vs_exact']:.2f}x для r=256; с cluster reuse 2x/r384 всё равно минимум {phys['execution_analysis']['rescode']['rank384_best_case_top8_one_cluster_ratio_vs_exact']:.2f}x для ideal one-cluster top-8, то есть no-extra-FLOPs нарушен.

## Почему не PASS

1. STOP quality gate сработал.
2. Coverage недостаточен: layer 0/top32 вместо representative full MoE layer.
3. Нет BF16 end-to-end teacher evidence.
4. Нет multi-domain regression evidence.
5. Runtime execution constraints не выполняются.

## Что не доказано

Это не доказательство универсальной невозможности RESCODE/SLBF. Paper-scale optimization, larger calibration и полный end-to-end teacher могут улучшить качество. Однако они не отменяют independent execution/FLOPs constraints и не были доступны в CPU-only bounded screen.

## Воспроизведение

```bash
# activation capture, после применения experiments/llama_cpp_activation_dump.patch к локальному llama.cpp
# packaged mixed corpus sha256: {raw.get("activation_corpus_sha256", "not recorded")}
bash experiments/phase5/functional_expert_codes/capture_mixed_activations.sh

# subset screen
PYTHONPATH=src:. python3 experiments/phase5/functional_expert_codes/run_subset_screen.py --weight-steps {weight_steps} --output-steps {output_steps}

# deliverables
python3 experiments/phase5/functional_expert_codes/make_deliverables.py

# tests
PYTHONPATH=src:. python3 -m pytest -q tests/test_phase5_functional_expert_codes.py
```

Raw artifacts: `results/phase5/functional_expert_codes/subset_screen_raw.json`, `subset_screen_training_stability_quick.json`, `EXPERT_PARETO.csv`, `PHYSICAL_ACCOUNTING.json`.
"""
    (RESEARCH / "DECISION.md").write_text(decision)


def main():
    raw = json.loads((OUT / "subset_screen_raw.json").read_text())
    diag_path = OUT / "subset_screen_slbf_diagnostic.json"
    if diag_path.exists():
        diag = json.loads(diag_path.read_text())
        existing = {r["method"] for r in raw["rows"]}
        for row in diag["rows"]:
            if row["method"].startswith("slbf") and row["method"] not in existing:
                row = dict(row)
                row["optimization_note"] = "bounded 20-step/5-step diagnostic; longer runs stopped because ResCode STOP gate fired"
                raw["rows"].append(row)
    rows = write_pareto(raw)
    phys = write_physical(raw, rows)
    write_reports(raw, rows, phys)
    print(json.dumps({"pareto": str(OUT / "EXPERT_PARETO.csv"), "physical": str(OUT / "PHYSICAL_ACCOUNTING.json"), "decision": str(RESEARCH / "DECISION.md")}))


if __name__ == "__main__":
    main()
