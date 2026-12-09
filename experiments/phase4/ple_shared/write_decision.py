#!/usr/bin/env python3
"""Generate the final Russian DECISION.md from consolidated measurements."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results" / "phase4" / "ple_shared"
OUT = ROOT / "research" / "phase4" / "ple_shared" / "DECISION.md"


def gb(x):
    return f"{float(x) / 1e9:.3f}"


def num(x, n=3):
    if x is None or x == "":
        return "—"
    return f"{float(x):.{n}f}"


def pct(x):
    return "—" if x is None else f"{float(x):.2f}%"


def main() -> None:
    final = json.loads((RES / "FINAL_RESULTS.json").read_text())
    ds = json.loads((RES / "dataset_manifest.json").read_text())
    additive = final["additive"]
    strict = final["multihash_strict"]
    scaled = final["multihash_collision_scaled"]
    e2e = final["endtoend"]
    phys = final.get("multihash_physical_artifact", {})
    rt = final.get("multihash_runtime", {})
    corr = final["corrective"]

    md = []
    md.append("# Phase 4 Agent 4 — Shared Compositional PLE Representations: DECISION")
    md.append("")
    md.append("## Вердикт")
    md.append("")
    md.append("**NO-GO для проверенных post-hoc shared compositional PLE representations.**")
    md.append("")
    md.append("Ответ на главный вопрос: **в рамках проверенных bounded методов мы не можем отказаться от независимого хранения каждой PLE row и перейти к compact shared representation без разрушения качества.** Это не универсальная математическая теорема невозможности: не выполнялись full fine-tuning, exact DCCL-CARVQ и обучение на миллионах/всех rows. Но оба исследованных post-hoc направления провалили заранее зафиксированные gates.")
    md.append("")
    md.append("Количественное основание:")
    md.append("")
    md.append("- лучший size-compliant additive candidate `M16/K512` занимает **2.882 GB**, но validation frequency-weighted relative L2 **0.606** вместо gate `<=0.33`;")
    md.append("- лучший reconstruction-only additive grid point `M16/K1024` улучшается только до **0.524** при уже превышающем gate размере **3.204 GB**;")
    md.append("- reduced-width corrective decoder `m=1/2/4` почти не исправляет базовый `M8/K256`: weighted error остаётся **0.820–0.823**;")
    md.append("- strict multi-hash почти идеально запоминает calibration rows (`train weighted error 0.0017` для 1GB/H8), но unseen validation rows имеют mean relative error **1.010**;")
    md.append("- collision-pressure diagnostic для реального full-table масштаба даёт validation weighted error **0.979** при 1GB/H8 и **0.964** даже при 2.5GB/H4;")
    md.append("- controlled end-to-end additive `M16/K512` имеет max domain mean KLD **" + num(e2e["additive_m16_k512"]["max_domain_kld"]) + "** и mean domain KLD **" + num(e2e["additive_m16_k512"]["mean_domain_kld"]) + "**, то есть не проходит strong gate `max<=0.05, mean<=0.03`;")
    md.append("- multi-hash end-to-end катастрофичен на general domains: max domain mean KLD **" + num(e2e["multihash_strict_calibration_b1000m_h8"]["max_domain_kld"]) + "**.")
    md.append("")
    md.append("## Evidence labels и teacher limitation")
    md.append("")
    md.append("- **MEASURED:** reconstruction на реальных BF16 PLE rows, serialization roundtrips, CPU decode microbenchmarks, controlled llama.cpp PPL/KL patch evaluation, serialized 1GB multi-hash artifact random-access probe.")
    md.append("- **PROJECTED:** полные additive/multi-hash artifact sizes для всех 160,003,584 rows, если полный artifact не был сериализован.")
    md.append("- **ANALYTICAL:** slot/count/byte accounting formulas.")
    md.append("- **SURROGATE:** end-to-end substrate `IQ3_XXS core + exact/patched BF16 PLE`; это controlled comparison, но не полная BF16 модель.")
    md.append("")
    md.append("Полный BF16 inference недоступен без скачивания 105.842 GiB checkpoint. Локальный BF16 PLE artifact проверен byte-exact против pinned HF revision на случайных 64 rows, но core остаётся quantized surrogate. Поэтому никакой результат здесь нельзя называть доказательством сохранения качества полной BF16 Qwen4.")
    if final.get("cache_budget"):
        cb = final["cache_budget"]
        md.append(f"Локальный Phase 4 cache/artifacts/logits на момент consolidation: **{cb['total_bytes']:,} bytes** из бюджета {cb['budget_bytes']:,} bytes; веса и cache не коммитятся.")
    md.append("")
    md.append("## Данные и leakage audit")
    md.append("")
    md.append("Calibration — первая половина каждого domain probe; validation — вторая половина. Exact validation text needles в calibration не найдены ни для одного домена. Естественное повторение n-gram rows измерено отдельно:")
    md.append("")
    md.append("| domain | validation unique rows | fraction seen in calibration |")
    md.append("|---|---:|---:|")
    for d in sorted(ds["domains"]):
        ro = ds["domains"][d]["row_overlap"]
        md.append(f"| {d} | {ro['validation_unique_rows']} | {100*ro['validation_seen_fraction']:.2f}% |")
    md.append(f"| **union** | **{ds['overlap']['union']['validation_unique_rows']}** | **{100*ds['overlap']['union']['validation_seen_fraction']:.2f}%** |")
    md.append("")
    md.append("Structured JSON повторяем и поэтому не является general-domain evidence: 77.5% его validation rows уже встречались в calibration. Результаты unseen rows анализировались отдельно.")
    md.append("")
    md.append("## Track A — additive dictionary / residual additive quantization")
    md.append("")
    md.append("Implementation: usage-weighted kmeans initialization, greedy residual assignment, optional weighted backfitting, bitpacked per-row codes, exact byte accounting. Validation rows encode greedy against frozen original BF16 row vectors; validation text/frequencies не использовались для обучения codebooks.")
    md.append("")
    md.append("| config | physical PLE GB | validation weighted rel-L2 | p90 | unseen mean | decode rows/s | Gate S1 |")
    md.append("|---|---:|---:|---:|---:|---:|---|")
    for name in ["additive_m16_k512", "additive_m16_k1024", "additive_m8_k1024", "additive_m8_k256"]:
        c = additive[name]
        md.append(f"| {name} | {gb(c['physical']['physical_ple_bytes'])} | {num(c['validation']['overall']['weighted_mean'])} | {num(c['validation']['overall']['p90'])} | {num(c['validation']['unseen_in_calibration']['mean'])} | {int(c['decode_rows_per_s']):,} | {'pass' if c['gate_s1_pass'] else 'FAIL'} |")
    md.append("")
    md.append("Все конфигурации проходят roundtrip и decode-throughput часть gate, но проваливают reconstruction quality. Компактные конфигурации хуже: `M8/K256` имеет weighted error 0.823. Structured JSON выглядит лучше других доменов только из-за повторяемости, но не спасает general rows.")
    md.append("")
    md.append("### Reduced-width corrective decoder")
    md.append("")
    md.append("| config | physical GB | effective bytes/row excluding shared | validation weighted rel-L2 | correction rows/s |")
    md.append("|---|---:|---:|---:|---:|")
    for name in ["corrective_additive_m8_k256_z1", "corrective_additive_m8_k256_z2", "corrective_additive_m8_k256_z4"]:
        c = corr[name]
        md.append(f"| {name} | {gb(c['physical']['physical_ple_bytes'])} | {num(c['physical']['effective_bytes_per_row_excluding_shared'],1)} | {num(c['validation']['overall']['weighted_mean'])} | {int(c['correction_rows_per_s']):,} |")
    md.append("")
    md.append("Corrective decoder не даёт практически значимого исправления: даже z4 снижает weighted error лишь с 0.82305 до 0.81965, одновременно увеличивая physical size до 2.561 GB. Per-row FP16 latents полностью включены в byte accounting. Это не exact DCCL-CARVQ, а bounded reduced-width CARVQ-style diagnostic; тем не менее локальный neural decoder в таком бюджете не показал спасительного эффекта.")
    md.append("")
    md.append("## Track B — deterministic multi-hash shared tables")
    md.append("")
    md.append("Implementation: deterministic splitmix64 hash assignment, `H` BF16 shared tables, reconstruction как сумма `H` slot vectors без per-row indices/metadata. Обучение — weighted least squares только по calibration rows. Исходная PLE row-addressing semantics не менялась: splitmix64 используется только внутри compression representation. Strict full-budget layout является collision-optimistic, потому что calibration union содержит только 78,783 unique rows из 160,003,584 возможных. Поэтому дополнительно сделан scaled-collision diagnostic, где slots масштабируются пропорционально `calibration_rows/TOTAL_ROWS`; он не является artifact candidate, а показывает interference при полном row inventory.")
    md.append("")
    md.append("| diagnostic | budget/config | physical bytes used in diagnostic | train weighted err | validation weighted err | unseen mean |")
    md.append("|---|---|---:|---:|---:|---:|")
    for c in sorted(strict.values(), key=lambda x: (x["budget_request_bytes"], x["hashes"])):
        label = f"{c['budget_request_bytes']/1e9:.1f}GB/H{c['hashes']}"
        md.append(f"| collision-optimistic strict | {label} | {c['physical']['physical_ple_bytes']:,} | {num(c['train_calibration_error']['weighted_mean'])} | {num(c['validation']['overall']['weighted_mean'])} | {num(c['validation']['unseen_in_calibration']['mean'])} |")
    for c in sorted(scaled.values(), key=lambda x: (x["budget_request_bytes"], x["hashes"])):
        label = f"{c['budget_request_bytes']/1e9:.1f}GB/H{c['hashes']}"
        md.append(f"| collision-scaled diagnostic | {label} | {c['physical']['physical_ple_bytes']:,} | {num(c['train_calibration_error']['weighted_mean'])} | {num(c['validation']['overall']['weighted_mean'])} | {num(c['validation']['unseen_in_calibration']['mean'])} |")
    md.append("")
    md.append("Strict training error обманчиво мал, потому что большие таблицы почти не имеют collisions на маленьком calibration subset. Даже в этом благоприятном режиме unseen rows восстанавливаются примерно как ноль (`mean relative error ~=1`). При масштабированном collision pressure обучение разрушает и calibration rows. Это прямое опровержение гипотезы, что deterministic multi-hash может быть compact general replacement без per-row metadata.")
    md.append("")
    md.append("### Serialized random-access artifact")
    md.append("")
    if phys:
        md.append(f"Для strict 1GB/H8 был физически сериализован dense artifact ровно **{phys['physical_bytes']:,} bytes** ({phys['physical_decimal_gb']:.3f} GB): 512-byte header + BF16 table. Random-access probe читал только `H x 256 bytes` на logical row без full-table decompression. Roundtrip exact: `{phys['roundtrip_exact']}`; mean latency **{phys['random_access_mean_latency_us']:.2f} us/row**, **{phys['random_access_rows_per_s']:.0f} rows/s**. Artifact удалён после verification для соблюдения cache budget; SHA256 сохранён в `multihash_physical_artifact.json`.")
        md.append("")
    if rt:
        md.append(f"Vectorized in-RAM decode benchmark той же таблицы: **{rt['random_rows_per_s']:.0f} random rows/s**, effective bandwidth около **{rt['random_effective_bytes_per_s']/1e6:.0f} MB/s**; hot rows **{rt['hot_rows_per_s']:.0f} rows/s**. Cache hit rate напрямую не измерен: hardware perf counters недоступны на VM. Это microbenchmark decode path, не integrated production runtime.")
        md.append("")
    md.append("## Physical storage formats и random-access decoder")
    md.append("")
    md.append("### Additive layout (PROJECTED full-table artifact)")
    md.append("")
    md.append("1. 64-byte alignment/header;")
    md.append("2. `M` shared BF16 codebooks, каждая `K x 128`, contiguous;")
    md.append("3. fixed-offset per-row codes: row `r` начинается на `header + codebook_bytes + r * ceil(M*log2(K)/8)`;")
    md.append("4. codes packed row-major little-endian bitstream без дополнительного per-row metadata; row ID является implicit address;")
    md.append("5. decode: bounded read индексов одной row, затем сумма `M` codebook vectors.")
    md.append("")
    md.append("Полный artifact не строился из-за negative screen; packed/unpacked roundtrip и vectorized decode проверены на validation rows. Поэтому полный размер — точный PROJECTED accounting, а не MEASURED serialized full artifact.")
    md.append("")
    md.append("### Multi-hash layout (MEASURED для 1GB/H8)")
    md.append("")
    md.append("1. 512-byte header `Q4PLEMH1` с width/hash-count/slot-count;")
    md.append("2. dense BF16 shared tables contiguous; slot `s` читается по fixed offset `header + s*256` без per-row indices;")
    md.append("3. row reconstruction: `H` deterministic splitmix64 lookups и сумма `H` vectors;")
    md.append("4. полная таблица никогда не decompress'ится при startup.")
    md.append("")
    md.append("## Controlled end-to-end PPL/KL evaluation")
    md.append("")
    md.append("Методика: rows для ровно двух 256-token chunks каждого validation probe временно patch'ились в local BF16 PLE GGUF, после чего `llama-perplexity --kl-divergence` сравнивал patched logits с exact BF16-PLE baseline на том же IQ3_XXS core. После каждого run original bytes восстанавливались; все candidate runs имеют `restored_exact_original_rows=true`. Это **MEASURED controlled surrogate**, не end-to-end validation полной BF16 модели и не compressed-runtime implementation.")
    md.append("")
    md.append("### Aggregate")
    md.append("")
    md.append("| method | physical PLE GB | mean domain KLD | max domain KLD | min top-1 agreement |")
    md.append("|---|---:|---:|---:|---:|")
    physical_lookup = {
        "bf16_exact": 40960917696,
        "scalar1_rms": 2880064640,
        "scalar2_rms": 5440121984,
        "scalar_affine_row4": 10880243776,
        "additive_m16_k512": 2882161728,
        "multihash_strict_calibration_b1000m_h8": 1000000000,
    }
    for method in ["scalar1_rms", "scalar2_rms", "scalar_affine_row4", "additive_m16_k512", "multihash_strict_calibration_b1000m_h8"]:
        if method in e2e:
            md.append(f"| {method} | {gb(physical_lookup[method])} | {num(e2e[method]['mean_domain_kld'])} | {num(e2e[method]['max_domain_kld'])} | {pct(e2e[method]['min_same_top_p_pct'])} |")
    md.append("")
    md.append("Примечание: llama.cpp называет метрику `Same top p`, но в коде это exact top-1 agreement (`imax == imax_base`). Отдельный nucleus top-p overlap этим binary не вычисляется; вероятностные изменения дополнительно видны через KL, ΔNLL и RMS Δp в raw CSV/JSON.")
    md.append("")
    rss_values = [v.get("max_child_peak_rss_bytes") for v in e2e.values() if v.get("max_child_peak_rss_bytes")]
    if rss_values:
        md.append(f"Controlled patch evaluation RSS upper-level monitor достигал примерно **{max(rss_values)/1024**3:.1f} GiB** из-за mmap/core+BF16 PLE surrogate substrate; peak VRAM **0 MiB**, потому что все runs CPU-only. Mean wall time на probe обычно около 30–45 секунд и включает model load/inference; это не compressed-format loading time.")
        md.append("")
    md.append("### Per-domain results")
    md.append("")
    md.append("| domain | baseline PPL | method | PPL | mean ΔNLL | mean KLD | p90 KLD | max KLD | top-1 agreement |")
    md.append("|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for domain in ["english", "russian", "polish", "math", "python", "javascript", "json_tool"]:
        basep = e2e["bf16_exact"]["domains"][domain]["ppl"]
        for method in ["scalar1_rms", "scalar2_rms", "scalar_affine_row4", "additive_m16_k512", "multihash_strict_calibration_b1000m_h8"]:
            if method not in e2e or domain not in e2e[method]["domains"]:
                continue
            r = e2e[method]["domains"][domain]
            md.append(f"| {domain} | {num(basep,4)} | {method} | {num(r['ppl'],4)} | {num(r['delta_nll_mean'],4)} | {num(r['mean_kld'],4)} | {num(r['p90_kld'],4)} | {num(r['max_kld'],4)} | {pct(r['same_top_p_pct'])} |")
    md.append("")
    md.append("Ключевое наблюдение: additive не даёт качественного преимущества над scalar1 при почти одинаковом physical budget. На natural-language доменах он даже хуже scalar1, хотя иногда лучше на Python/JavaScript. Multi-hash имеет обманчиво маленький JSON KLD из-за повторяемых seen rows, но catastrophic на Russian/Polish/Math и существенно хуже на English/Python/JavaScript. PPL иногда немного уменьшается после quantization noise; это не улучшение модели, потому что KL и token-probability distribution изменились.")
    md.append("")
    crb = final.get("controlled_runtime_benchmark", {})
    if crb.get("stdout_json"):
        md.append("### Controlled substrate speed benchmark")
        md.append("")
        md.append("| test | n_prompt | n_gen | avg tokens/s |")
        md.append("|---|---:|---:|---:|")
        for row in crb["stdout_json"]:
            label = "prefill" if row.get("n_prompt", 0) else "decode"
            md.append(f"| {label} | {row.get('n_prompt', '—')} | {row.get('n_gen', '—')} | {row.get('avg_ts', row.get('tokens_per_second', '—'))} |")
        md.append("")
        md.append("Это baseline controlled substrate speed, не compressed-format runtime и не RX570 measurement. Одна repetition без warmup; wall time benchmark " + num(crb.get("wall_time_s"), 1) + " s, RSS monitor около " + num(crb.get("peak_rss_bytes_after_children", 0) / 1024**3, 1) + " GiB.")
        md.append("")
    md.append("## Сравнение со scalar baselines")
    md.append("")
    md.append("| baseline | bytes/row | physical PLE GB | validation weighted rel-L2 | назначение |")
    md.append("|---|---:|---:|---:|---|")
    for r in final.get("scalar_baselines", []):
        md.append(f"| {r['method']} | {r['bytes_per_row_before_table_alignment']} | {gb(r['physical_ple_bytes'])} | {num(r['validation_weighted_mean'])} | reconstruction reference |")
    md.append("")
    md.append("Scalar affine row4 воспроизводит Phase 3 reconstruction около 0.099 и остаётся качественным reference, но занимает 10.880 GB только за PLE. Zstd64 Scalar4 из Phase 3 — projected 9.514 GiB с тем же decoded output; он не реализовывался заново в Phase 4. Usage-aware hybrid exact+sparse из Phase 3 prior-art был предложенным направлением, но validated implementation/results для него не найдены в разрешённых read-only ветках; ближайший Phase 3 adaptive exact-hot hybrid почти не уменьшал размер относительно zstd64 scalar4 (63.86 vs 63.85 B/row) и потому не является compact baseline. Эти references слишком велики для RAM<=2GiB, но показывают rate region, где качество ещё умеренное.")
    md.append("")
    md.append("## Сравнение с Phase 3")
    md.append("")
    if "scalar_affine_row4" in e2e:
        md.append("В Phase 4 controlled probes `scalar_affine_row4` воспроизвёл Phase 3 quality region: mean/max domain KLD **" + num(e2e["scalar_affine_row4"]["mean_domain_kld"]) + "/" + num(e2e["scalar_affine_row4"]["max_domain_kld"]) + "**, min top-1 **" + pct(e2e["scalar_affine_row4"]["min_same_top_p_pct"]) + "**. Это controlled-surrogate evidence и одновременно проверка методики patch evaluation.")
        md.append("")
    md.append("1. Phase 3 `scalar_affine_row4`: 68 bytes/row, 10.133 GiB fixed layout, mean KLD примерно 0.018–0.050 по доменам. Это намного лучше любого shared candidate, но физически не решает 10GB complete-model target.")
    md.append("2. Phase 3 compositional ridge/ELM уже был NO-GO; Phase 4 подтверждает более general negative result: shared additive dictionaries тоже не дают enough fine-grained row information при 8–20 bytes/row.")
    md.append("3. Phase 3 frequency/exact retention провалился из-за 84% singleton heldout rows. Phase 4 multi-hash подтверждает related problem: compact shared representations либо запоминают calibration, либо разрушаются collisions/unseen rows.")
    md.append("4. Phase 3 structural expert compression лучший strict-size E128 имел mean PPL ratio 1.840 и сам по себе был NO-GO. Даже гипотетически идеальный 1GB PLE дал бы около 10.214GB core+PLE до runtime metadata и не исправил бы E128 quality; E160 quality лучше, но core уже 10.795GB без PLE.")
    md.append("5. Текущий controlled surrogate core IQ3_XXS занимает 15.538GB, а BF16 PLE artifact — 40.961GB. Поэтому PLE-only compression никогда не смешивается здесь с complete-model size: все таблицы выше являются PLE-only.")
    md.append("")
    md.append("## Gate evaluation")
    md.append("")
    md.append("| gate | result | quantitative reason |")
    md.append("|---|---|---|")
    md.append(f"| S1 reconstruction | FAIL | best size-compliant weighted rel-L2 {num(additive['additive_m16_k512']['validation']['overall']['weighted_mean'])} > 0.33; unseen {num(additive['additive_m16_k512']['validation']['unseen_in_calibration']['mean'])} > 0.50 |")
    md.append(f"| E1 strong end-to-end | FAIL | additive max domain KLD {num(e2e['additive_m16_k512']['max_domain_kld'])} > 0.05; mean {num(e2e['additive_m16_k512']['mean_domain_kld'])} > 0.03 |")
    comp = final["gates"].get("additive_m16_k512_vs_scalar1", {})
    if comp:
        md.append(f"| E2 limited positive vs scalar1 | FAIL | additive/scalar1 mean-KLD ratio {num(comp['mean_kld_ratio'])} > 0.5; additive не лучше по max domain и/или top-1 |")
    md.append("| multi-hash quality | FAIL | unseen mean error около 1.01; scaled collisions validation error 0.964–0.979; end-to-end max KLD " + num(e2e["multihash_strict_calibration_b1000m_h8"]["max_domain_kld"]) + " |")
    md.append("| random access | PASS technically, insufficient | bounded random access реализован, но quality fail делает это бесполезным |")
    md.append("")
    md.append("Плановое отклонение: хотя ни один candidate не прошёл Gate S1, bounded end-to-end runs всё же были выполнены как negative confirmation и для прямого сравнения со scalar baselines. Это не смягчает gates: end-to-end подтвердил NO-GO.")
    md.append("")
    md.append("## Опровергнутые гипотезы")
    md.append("")
    md.append("1. **Additive shared codebooks могут заменить per-row scalar information при 8–20 bytes/row** — опровергнуто в проверенном bounded post-hoc screen: reconstruction и end-to-end quality недостаточны.")
    md.append("2. **Reduced-width neural decoder может восстановить missing row detail из compact latent** — не подтверждено для m=1/2/4; улучшение меньше 0.004 weighted relative error.")
    md.append("3. **Deterministic multi-hash shared tables обобщаются на unseen n-grams** — опровергнуто: unseen error около 1.0, то есть реконструкция не лучше нулевой по относительной норме.")
    md.append("4. **Маленькая calibration error означает малую full-table error** — опровергнуто collision-scaled diagnostic.")
    md.append("5. **Reconstruction L2 достаточен для выбора codec** — снова опровергнуто: scalar1 и additive имеют похожий weighted rel-L2 около 0.6, но domain KLD различается; поэтому нужен PPL/KL.")
    md.append("")
    md.append("## Что может заслуживать продолжения")
    md.append("")
    md.append("Только training-aware направления, а не текущий post-hoc codec:")
    md.append("")
    md.append("- end-to-end fine-tuning shared representation вместе с downstream weights на высококачественном teacher;")
    md.append("- learned transform/sparse coding с downstream Jacobian или distillation objective, а не plain L2;")
    md.append("- значительно большие offline codebooks и non-greedy additive optimization как контрольный эксперимент, но текущий margin до gate слишком велик, чтобы считать это приоритетом.")
    if "scalar2_rms" in e2e:
        md.append("- вне shared-representation scope scalar2 выглядит как полезная reference point для future entropy/mixed-precision work: mean/max domain KLD " + num(e2e["scalar2_rms"]["mean_domain_kld"]) + "/" + num(e2e["scalar2_rms"]["max_domain_kld"]) + " при 5.440GB. Это не GO — размер всё ещё слишком велик, substrate surrogate и max KLD выше strict gate — но показывает, что functional quality может быть лучше, чем предсказывает raw relative L2.")
    md.append("")
    md.append("Не рекомендуется продолжать deterministic multi-hash без per-row correction: collisions и unseen rows являются структурной проблемой, а добавление per-row metadata уничтожает size advantage.")
    md.append("")
    md.append("## Точные ограничения")
    md.append("")
    md.append("1. Нет full BF16 teacher inference; controlled runtime использует IQ3_XXS core.")
    md.append("2. Calibration union только 78,783 unique rows; это bounded screen, не full-table training.")
    md.append("3. Additive full artifact не сериализован на все 160M rows; physical size — exact projected accounting, а packed roundtrip проверен на validation rows.")
    md.append("4. Multi-hash strict artifact сериализован полностью для 1GB/H8, но strict training является collision-optimistic; collision-scaled diagnostic — не deployable artifact.")
    md.append("5. Integrated compressed-runtime prefill/decode speed не измерялся, потому что compressed formats не встроены в llama.cpp; patch evaluation materializes BF16 rows. Поэтому model loading time, peak RSS и wall time относятся к surrogate substrate, а не к production compressed runtime.")
    md.append("6. Long-context evaluation не выполнялась: корректный BF16 long-context baseline недоступен, а короткий controlled screen уже даёт NO-GO.")
    md.append("7. Nucleus top-p agreement отдельно не доступен в использованном llama.cpp output; top-1 agreement измерен.")
    md.append("8. RX570/Polaris performance не оценивалась; все measurements относятся к Devin Cloud CPU VM.")
    md.append("")
    md.append("## Воспроизведение")
    md.append("")
    md.append("Из корня repository на ветке `devin/phase4-ple-shared`:")
    md.append("")
    md.append("```bash")
    md.append("python3 experiments/phase4/ple_shared/verify_teacher.py")
    md.append("python3 experiments/phase4/ple_shared/build_dataset.py")
    md.append("python3 experiments/phase4/ple_shared/eval_scalar_baselines.py")
    md.append("python3 experiments/phase4/ple_shared/train_additive.py")
    md.append("python3 experiments/phase4/ple_shared/train_corrective.py --latents 1,2,4")
    md.append("python3 experiments/phase4/ple_shared/consolidate_corrective.py")
    md.append("python3 experiments/phase4/ple_shared/train_multihash.py")
    md.append("python3 experiments/phase4/ple_shared/train_multihash.py --scale-slots-to-train-rows --label collision_scaled")
    md.append("python3 experiments/phase4/ple_shared/benchmark_multihash_runtime.py")
    md.append("python3 experiments/phase4/ple_shared/build_multihash_artifact.py")
    md.append("python3 experiments/phase4/ple_shared/run_endtoend_suite.py")
    md.append("python3 experiments/phase4/ple_shared/make_final_results.py")
    md.append("python3 experiments/phase4/ple_shared/write_decision.py")
    md.append("PYTHONPATH=src python3 -m pytest -q")
    md.append("```")
    md.append("")
    md.append("Primary seed: `20261209`. Pinned model revision: `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`. Все команды CPU-only; scripts explicitly set `CUDA_VISIBLE_DEVICES=\"\"` там, где используется torch.")
    md.append("")
    md.append("## Итоговый ответ")
    md.append("")
    md.append("**NO-GO.** Shared compositional representations в проверенном post-hoc виде не позволяют отказаться от independent PLE row storage без разрушения quality. Они technically поддерживают bounded random access и существенно уменьшают physical storage, но качество либо хуже/не лучше scalar1 при том же бюджете, либо катастрофично из-за unseen rows и collisions. Единственное разумное продолжение — training-aware compression с downstream adaptation; текущий путь post-hoc shared dictionaries/multi-hash не является основой для production runtime.")

    OUT.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"written": str(OUT), "lines": len(md)}))


if __name__ == "__main__":
    main()
