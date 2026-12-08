#!/usr/bin/env python3
"""Generate final Russian Phase 3 CPU2 deliverables from raw measurements."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "phase3" / "cpu2"
OUT = ROOT / "research" / "phase3" / "cpu2"
TOTAL_ROWS = 160_003_584


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def fnum(x, digits=4):
    if x in (None, "", "nan"):
        return ""
    return f"{float(x):.{digits}f}"


def load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else {}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = (
        read_csv(RAW / "ple_compression_results.csv")
        + read_csv(RAW / "ple_compression_extended.csv")
        + read_csv(RAW / "ple_compression_highcard_sparse.csv")
        + read_csv(RAW / "ple_compression_rotation.csv")
        + read_csv(RAW / "ple_compression_scalar.csv")
        + read_csv(RAW / "ple_compression_scalar_clipped.csv")
        + read_csv(RAW / "ple_compression_scalar_codebook.csv")
        + read_csv(RAW / "ple_compression_adaptive_scalar.csv")
        + read_csv(RAW / "ple_retention_results.csv")
        + read_csv(RAW / "ple_compositional_results.csv")
        + read_csv(RAW / "ple_importance_retention_results.csv")
        + read_csv(RAW / "ple_random_retention_results.csv")
    )
    # Lossless bounded-block zstd rows inherit quality exactly from their scalar base method.
    entropy_est = load_json(RAW / "scalar_entropy_estimate.json")
    if entropy_est:
        base_rows = {r["method"]: r for r in rows}
        for rec in entropy_est.get("records", []):
            base_name = rec["method"].removeprefix("entropy_")
            base = base_rows.get(base_name)
            if not base:
                continue
            for block in (16, 64):
                key = f"zstd_block{block}_payload_bytes_per_row"
                if key not in rec:
                    continue
                er = dict(base)
                er["method"] = f"zstd{block}_" + base_name
                er["family"] = "lossless bounded-block entropy-coded scalar quantization"
                er["bytes_per_row"] = rec[key]
                cb = float(er.get("codebook_bytes") or 0.0)
                total = TOTAL_ROWS * float(rec[key]) + cb
                er["total_bytes"] = total
                er["total_gib"] = total / 1024**3
                er["compression_vs_bf16"] = (TOTAL_ROWS * 256.0) / total
                er["random_access_model"] = f"bounded_block{block}_decode_with_offset_table"
                er["notes"] = f"lossless zstd block coding of {base_name}; quality identical to base; uint64 block offsets included"
                rows.append(er)
        # Compose the strongest measured lossless pieces: zstd64 scalar4 cold records,
        # exact BF16 recurrent rows, and their sorted hot-row index. Quality is exactly
        # adaptive_scalar4_recurrent_exact because both transforms are lossless.
        zrec = next((x for x in entropy_est.get("records", []) if x.get("method") == "entropy_scalar_affine_row4"), None)
        adaptive = base_rows.get("adaptive_scalar4_recurrent_exact")
        adaptive_meta = load_json(RAW / "adaptive_scalar_metadata.json")
        if zrec and adaptive and adaptive_meta:
            nhot = int(adaptive_meta["recurrent_rows_count_gt1"])
            cold_bpr = float(zrec["zstd_block64_payload_bytes_per_row"])
            total = (TOTAL_ROWS - nhot) * cold_bpr + nhot * (256.0 + 4.0)
            er = dict(adaptive)
            er["method"] = "zstd64_adaptive_scalar4_recurrent_exact"
            er["family"] = "hybrid bounded-block entropy coding + adaptive precision"
            er["bytes_per_row"] = total / TOTAL_ROWS
            er["total_bytes"] = total
            er["total_gib"] = total / 1024**3
            er["compression_vs_bf16"] = (TOTAL_ROWS * 256.0) / total
            er["codebook_bytes"] = 0.0
            er["random_access_model"] = "bounded_block64_cold_partition_plus_exact_hot_partition"
            er["notes"] = f"composed measurement: zstd64 scalar4 cold partition plus {nhot} exact BF16 recurrent rows and u32 sorted hot index; quality identical to adaptive_scalar4_recurrent_exact"
            rows.append(er)

    # End-to-end fields are available only for selected gated candidates.
    e2e = {}
    method_names = sorted({r["method"] for r in rows} | {"bf16_exact"}, key=len, reverse=True)
    for p in (RAW / "endtoend").glob("*.json"):
        x = load_json(p)
        method = x.get("method")
        if not method:
            for candidate in method_names:
                suffix = "_" + candidate + ".json"
                if p.name.endswith(suffix):
                    method = candidate
                    break
        if not method:
            continue
        suffix = "_" + method + ".json"
        domain = p.name[:-len(suffix)] if p.name.endswith(suffix) else p.stem
        e2e.setdefault(method, {})[domain] = x

    e2e_domains = ("math", "code_python", "code_javascript", "multilingual_polish", "multilingual_russian", "structured_json", "english")
    e2e_metrics = ("ppl", "delta_nll", "mean_kld", "median_kld", "p90_kld", "max_kld", "rms_delta_p_pct", "same_top_p_pct")
    result_fields = [
        "method", "family", "bytes_per_row", "total_bytes", "total_gib", "compression_vs_bf16",
        "projected_ram_residency_bytes", "projected_ram_residency_gib",
        "codebook_bytes", "residual_bytes_per_row", "random_access_model",
        "relative_l2_mean", "weighted_relative_mean", "projection_relative_mean",
        "frequency_weighted_projection", "cold_unseen_calibration_rel_mean", "hot_calibration_rel_mean",
        "domain_math_projerr", "domain_code_python_projerr", "domain_code_javascript_projerr",
        "domain_multilingual_polish_projerr", "domain_multilingual_russian_projerr", "domain_structured_json_projerr",
    ] + [f"e2e_{d}_{m}" for d in e2e_domains for m in e2e_metrics] + ["notes"]
    merged = []
    for r in rows:
        r = dict(r)
        total_bytes = float(r.get("total_bytes") or 0.0)
        r["projected_ram_residency_bytes"] = total_bytes
        r["projected_ram_residency_gib"] = total_bytes / 1024**3
        metric_name = r["method"]
        if metric_name.startswith(("zstd16_", "zstd64_")):
            metric_name = metric_name.split("_", 1)[1]
        for domain in e2e_domains:
            x = e2e.get(metric_name, {}).get(domain, {})
            for src, dst in [("ppl", "ppl"), ("delta_nll_mean", "delta_nll"), ("mean_kld", "mean_kld"), ("median_kld", "median_kld"), ("p90_kld", "p90_kld"), ("max_kld", "max_kld"), ("rms_delta_p_pct", "rms_delta_p_pct"), ("same_top_p_pct", "same_top_p_pct")]:
                r[f"e2e_{domain}_{dst}"] = x.get(src, "")
        merged.append(r)
    with (OUT / "PLE_RESULTS.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=result_fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(merged)

    bench_rows = []
    def bench(benchmark, scope, metric, value, unit, environment, notes=""):
        bench_rows.append({"benchmark": benchmark, "scope": scope, "metric": metric, "value": value, "unit": unit, "environment": environment, "notes": notes})

    env_cpu = "Devin cloud VM Xeon AVX2, CPU-only; не целевая Ryzen/RX570 машина"
    for r in read_csv(RAW / "random_access_decode.csv"):
        # The checksum column is embedded in bytes_per_row because the source is a compact benchmark artifact; parse only stable fields.
        bench("in_memory_decode", r["method"], "decode_tokens_per_s", r["decode_tokens_per_s"], "tokens/s", env_cpu, "16 rows per token; synthetic data-independent decode")
        bench("in_memory_decode", r["method"], "ns_per_component", r["ns_per_component"], "ns/component", env_cpu, "")
    disk = load_json(RAW / "random_disk_read.json")
    for x in disk.get("results", []):
        bench("random_storage_read", f"{x['read_bytes']}B", "us_per_read", x["us_per_read"], "us", disk.get("environment", env_cpu), "single-thread pread after DONTNEED; page/IO granularity visible")
    entropy = load_json(RAW / "bf16_entropy_estimate.json")
    for key in ("bf16_low_byte_entropy_bits", "bf16_high_byte_entropy_bits", "order0_entropy_bytes_per_row", "conditional_entropy_bytes_per_row"):
        if key in entropy:
            unit = "bits/component" if key.endswith("_bits") else "bytes/row"
            bench("bf16_entropy", "sampled_real_rows", key, entropy[key], unit, "21,783 traced BF16 rows", "")
    structure = load_json(RAW / "row_structure_stats.json")
    comp_meta = load_json(RAW / "compositional_metrics.json")
    comp_metrics = comp_meta.get("metrics", {})
    for key, val in structure.get("pca_energy", {}).items():
        bench("row_structure", "PCA", f"energy_top_{key}", val, "fraction", "21,783 traced BF16 rows", "")
    for key in ("exact_duplicates", "nearest_neighbor_relative_distance_mean", "nearest_neighbor_relative_distance_p10"):
        if key in structure:
            bench("row_structure", "sampled_real_rows", key, structure[key], "count/fraction", "21,783 traced BF16 rows", "")
    coverage = load_json(RAW / "trace_coverage.json")
    for key in ("heldout_rows_seen_in_calibration_fraction", "heldout_accesses_seen_in_calibration_fraction", "calibration_singleton_fraction", "heldout_singleton_fraction"):
        if key in coverage:
            bench("lookup_trace_coverage", "six_domain_split", key, coverage[key], "fraction", "real tokenizer + PLE hash traces", "")
    adaptive_meta_bench = load_json(RAW / "adaptive_scalar_metadata.json")
    for domain, x in sorted(adaptive_meta_bench.get("heldout_token_hot_coverage", {}).items()):
        for key in ("mean_hot_fraction_among_16_rows", "tokens_halfhot_fraction", "tokens_allhot_fraction"):
            bench("adaptive_hot_coverage", domain, key, x.get(key, ""), "fraction", "recurrent calibration rows count>1; heldout token rows", "")
    probes = load_json(RAW / "endtoend_probe_metadata.json")
    probes.update(load_json(RAW / "english_probe_metadata.json"))
    for domain, x in sorted(probes.items()):
        bench("endtoend_probe_integrity", domain, "tokens", x.get("tokens", ""), "tokens", "exact tokenizer roundtrip check", "")
        bench("endtoend_probe_integrity", domain, "reencode_same", x.get("same", ""), "bool", "exact tokenizer roundtrip check", "")
    rd = load_json(RAW / "gaussian_rate_distortion_estimate.json")
    for x in rd.get("curve", []):
        bench("gaussian_rate_distortion", f"relative_l2_{x['relative_l2']:.4f}", "bytes_per_row", x["gaussian_rate_bytes_per_row"], "bytes/row", "measured covariance, Gaussian surrogate", rd.get("note", ""))

    time_log = RAW / "endtoend" / "time_scaled_pq4_sparse8.txt"
    if time_log.exists():
        txt = time_log.read_text()
        import re
        m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", txt)
        if m:
            bench("endtoend_cpu_memory", "scaled_pq4_sparse8/math", "max_rss", int(m.group(1)) / 1024**2, "GiB", "llama.cpp CPU AVX2, mmap-backed IQ3_XXS core + BF16 PLE", "GNU time wrapper; зависит от page cache/mmap residency")
    sha_file = RAW / "ple_sha256.txt"
    if sha_file.exists():
        parts = sha_file.read_text().strip().split()
        if parts:
            bench("artifact_integrity", "BF16 PLE GGUF", "sha256", parts[0], "hex", "local runtime artifact after exact-row restore", "не является официальным remote checksum")

    for method, domains in sorted(e2e.items()):
        for domain, x in sorted(domains.items()):
            for metric in ("ppl", "delta_nll_mean", "mean_kld", "median_kld", "p90_kld", "max_kld", "rms_delta_p_pct", "same_top_p_pct", "wall_time_s"):
                if metric in x:
                    unit = {"ppl": "perplexity", "delta_nll_mean": "nats/token", "mean_kld": "nats/token", "wall_time_s": "s"}.get(metric, "value")
                    bench("endtoend_cpu", f"{method}/{domain}", metric, x[metric], unit, "llama.cpp CPU AVX2, ISTA IQ3_XXS core + patched BF16 PLE; 512-token probe, 2x256 chunks", "constant core; только PLE rows изменены; llama.cpp оценивает вторую половину каждого chunk, всего 256 scored positions")

    with (OUT / "PLE_BENCHMARKS.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["benchmark", "scope", "metric", "value", "unit", "environment", "notes"], lineterminator="\n")
        w.writeheader()
        w.writerows(bench_rows)

    by = {r["method"]: r for r in merged}
    def mval(name, col, digits=4):
        return fnum(by.get(name, {}).get(col, ""), digits)
    best = by.get("scaled_pq4_sparse8", {})
    spq8 = by.get("scaled_pq8_k256", {})
    zbf = by.get("zstd_bf16_exact_block64", {})
    ext_count = len(read_csv(RAW / "ple_compression_extended.csv"))
    sparse_hc_count = len(read_csv(RAW / "ple_compression_highcard_sparse.csv"))
    rotation_count = len(read_csv(RAW / "ple_compression_rotation.csv"))

    methods_md = f"""# Phase 3 CPU2: методы сжатия PLE и random-access layout

## Проверенная структура PLE

Проверен оригинальный checkpoint `Qwen/Qwen4-35B-A3B`, revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`, через HTTP range reads и safetensors headers. Полный BF16 checkpoint не скачивался.

| Свойство | Измеренное значение |
|---|---:|
| shard count (`split_ngram_parts`) | 128 |
| shape каждого shard | 1,250,028 x 128 |
| dtype | BF16 |
| физические rows | 160,003,584 |
| bytes/row | 256 |
| logical payload | 40,960,917,504 bytes |
| head count | 16 = 2 n-gram sizes x 8 heads |
| сумма logical head vocab sizes | 160,003,086 |
| padding tail | 498 rows |

Глобальный row id отображается как `shard = row // 1_250_028`, `local = row % 1_250_028`. Hash semantics и addressing не изменялись. auxiliary tensors `key_proj` (8192x2048), `value_proj` (2048x2048), `conv1d`, offsets и vocab sizes прочитаны из checkpoint и использованы для sensitivity metrics.

## Lookup traces и split

Использованы реальные tokenizer lookup traces для шести доменов: math, Python, JavaScript, Polish, Russian и structured JSON. Каждый файл разделён пополам: первая половина calibration, вторая heldout. Fitting sample: 12,288 уникальных calibration rows. Evaluation sample: 9,177 heldout rows, стратифицированных по доменам. Всего через HTTP range reads получено 21,783 реальные BF16 rows.

Важное свойство lookup distribution: только {coverage.get('heldout_rows_seen_in_calibration_fraction', 0):.4f} heldout rows уже встречались в calibration; по accesses покрытие {coverage.get('heldout_accesses_seen_in_calibration_fraction', 0):.4f}. Доля singleton rows: calibration {coverage.get('calibration_singleton_fraction', 0):.4f}, heldout {coverage.get('heldout_singleton_fraction', 0):.4f}. Поэтому frequency-only adaptive precision заранее не знает большинство будущих rows.

## Исследованные методы

1. **Product Quantization (`pq8`, `pq4`, high-cardinality variants)**: фиксированный bit-aligned индекс для каждого субвектора; random access по fixed offset.
2. **Scaled PQ**: тот же PQ плюс BF16 RMS scale на строку.
3. **Residual Vector Quantization (`rvq2/4/8`, high-cardinality variants)**: аддитивные full-width stages; fixed bit offset.
4. **Scaled RVQ / multi-stage codebooks**: RMS scale плюс несколько residual stages.
5. **Sparse residual correction**: base PQ/RVQ плюс fixed top-k residual entries `(u8 coordinate, BF16 value)`, без variable-length decoding.
6. **Adaptive precision**: low-bit hot/cold screen с row directory плюс frequency-adaptive scalar4: recurrent calibration rows (`count > 1`) exact BF16 или scalar6, остальные scalar4; sorted hot-row index учтён в bytes.
7. **Entropy coding**: zstd level 19 для BF16 rows, PQ index streams и high-bit scalar index streams в bounded blocks (16/64/256 rows) с block offset table; не требуется декомпрессия всей таблицы.
8. **Joint encoding repeated/similar rows**: exact duplicate scan и full-row VQ (`rowvq_k256/k1024`).
9. **Sensitivity-whitened PQ**: quantization в координатах whitening по key/value projection Gram matrix.
10. **Orthogonal rotation PQ**: random rotation и PCA-balanced permutation перед high-cardinality PQ; inverse dense transform при decode ({rotation_count} records).
11. **Hybrid methods**: scaled PQ base + sparse correction, PQ+RVQ residual hybrids, high-cardinality codebooks и high-cardinality PQ+sparse residuals ({ext_count + sparse_hc_count} дополнительных records).
12. **High-bit scalar quantization**: symmetric/asymmetric uniform scalar quantization 3–6 bits/component, row-wise affine zero/scale и group-wise affine variants. Это принципиально отличается от старых 1/2-bit PLE screens.
13. **Non-uniform scalar codebooks**: глобальные BF16 1-D KMeans codebooks в row-affine или mean/RMS normalized units; fixed bit width сохраняет random access.
14. **Clipping + sparse scalar correction**: quantile clipping для row range плюс fixed sparse correction; fixed physical size сохраняет addressing.

## Метрики качества

Cosine similarity не использовалась как критерий. Для всех методов на одних и тех же rows измерены:

- relative L2 row reconstruction error;
- projection-energy weighted error через Gram matrix реальных `key_proj`/`value_proj`;
- frequency-weighted projection error по реальному heldout lookup trace;
- отдельная ошибка для rows, не виденных в calibration;
- domain-specific projection error для math/code/multilingual/JSON;
- для gated candidates — end-to-end NLL/PPL и KL divergence через CPU llama.cpp после patching только используемых rows.

## Random-access свойства

Fixed-length PQ/RVQ/sparse/scalar formats сохраняют direct row addressing. Для high-cardinality PQ+sparse hybrid физический layout должен быть row-interleaved: 40 bytes packed 10-bit PQ indices + 2 bytes BF16 scale + 8 bytes sparse coordinates + 16 bytes BF16 sparse values = 66 bytes contiguous на row; split arrays означали бы несколько независимых random reads и не используются как целевой storage layout. High-bit scalar row4/row5 formats — contiguous bit-packed indices плюс BF16 zero/scale, без directories. Entropy variants допускают только bounded block decode, не full-table decompress. Frequency-adaptive scalar format использует две fixed-width partitions и sorted uint32 hot-row index; стоимость index включена в bytes. Decode microbenchmark компилирован с AVX2/FMA и без AVX512. Storage latency измерена отдельно: compressed row size не убирает страничную granularity случайного чтения.

## Воспроизведение

- `experiments/phase3_ple_compression.py` — основной screen;
- `experiments/phase3_extended_rvq.py` — high-cardinality/multi-stage extension;
- `experiments/phase3_highcard_sparse.py` — high-cardinality PQ + sparse residual hybrids;
- `experiments/phase3_rotation_pq.py` — random/PCA-balanced orthogonal rotation PQ;
- `experiments/phase3_scalar_highbit.py`, `experiments/phase3_scalar_codebook.py`, `experiments/phase3_scalar_clipped.py`, `experiments/phase3_scalar_entropy.py`, `experiments/phase3_adaptive_scalar.py` — high-bit/non-uniform/adaptive scalar codecs и entropy measurements;
- `experiments/phase3_prepare_endtoend_probes.py` — exact 512-token heldout probe generation;
- `experiments/phase3_endtoend_eval.py` — CPU llama.cpp patching/NLL/KL;
- `benchmarks/phase3_ple_random_access.c` — decode microbenchmark;
- raw artifacts: `results/phase3/cpu2/`.

End-to-end runtime — CPU-only llama.cpp commit `8b8662c3707ca0b23bfb8ff69096d34e089e8b3d`, ISTA IQ3_XXS core + BF16 PLE GGUF. Это controlled surrogate: core quantization одинакова во всех сравнениях, меняются только PLE rows. Абсолютный PPL не является BF16 reference полного checkpoint. Сами compressed formats не интегрированы в llama.cpp; их latency проверена отдельным fixed-layout AVX2 decode microbenchmark, а RAM residency в CSV является logical projection.
"""
    methods_md += """
## Zero/deletion/compositional continuation

Добавлены controlled experiments без изменения hash semantics и без decompressing full table:

1. **Zero-PLE ablation**: все rows заменены нулями только внутри rows, реально используемых exact 512-token probe; original bytes restored byte-exactly. Это измеряет sensitivity logits/NLL к PLE, а не является compressed candidate.
2. **Uniform random retention**: deterministic mixed-row-id retention для 50/25/10/1% таблицы; storage считает exact BF16 payload плюс sparse sorted row ids или bitmap+blocked-rank metadata, выбирая более дешёвый random-access representation.
3. **Importance-aware retention**: score = projection-energy percentile + calibration frequency + domain breadth, где breadth — число calibration domains, содержащих row хотя бы раз; English включён в scoring calibration. Frequency не используется как единственная метрика. Thresholds калибруются на 4,096 uniform random table rows, прочитанных из локального BF16 PLE GGUF; heldout quality не участвует в выборе threshold.
4. **Frequency-tiered retention**: recurrent calibration rows exact, singleton calibration rows scalar4, unseen rows zero; sparse partition ids учтены.
5. **Domain-aware retention**: calibration rows каждого домена сохраняются exact, остальные rows zero. Помимо шести исходных доменов добавлен маленький WikiText-2 English probe (`english_2048.txt`, exact 512 heldout tokens), потому что в исходных artifacts не было generic English text.
6. **Compositional replacement**: редкие n-gram rows предсказываются из existing token embeddings. Token embedding сжимается seeded random projection до 32 dims; bigram feature `[z0,z1,z0*z1]`, trigram feature `[z0,z1,z2,z0*z1,z0*z2,z1*z2]`; ridge linear и 512-hidden ELM обучаются только на calibration contexts. Дополнительно проверены head-aware variants: one-hot head input для ELM и one-hot×context interactions для linear ridge, потому что один n-gram context адресует 8 разных heads. Serialized BF16 decoder weights учтены; random projection regenerates from seed и не хранится как table payload.
7. **End-to-end teacher comparison**: BF16 baseline logits/NLL собраны на тех же exact probes; compressed/retention/compositional variants сравниваются через mean/median/p90/max KL, delta NLL/PPL, RMS token-probability change и same-top-p percentage. Каждый probe исполняется как two 256-token chunks; llama.cpp оценивает каждый chunk как independent sequence с нулевой начальной position, поэтому row selection для patching независимо сбрасывает n-gram history на каждом chunk boundary. Scored positions — вторая половина каждого chunk.

Новые reproducible scripts: `phase3_prepare_english_probe.py`, `phase3_retention.py`, `phase3_importance_retention.py`, `phase3_random_retention.py`, `phase3_compositional.py`; patch runner остаётся `phase3_endtoend_eval.py`.
"""
    (OUT / "PLE_METHODS.md").write_text(methods_md, encoding="utf-8")

    def em(method: str, domain: str, metric: str = "mean_kld", digits: int = 3) -> str:
        return fnum(e2e.get(method, {}).get(domain, {}).get(metric, ""), digits)

    def cm(ngram: str, method: str, key: str = "unseen_relative_l2_mean", digits: int = 3) -> str:
        return fnum(comp_metrics.get(ngram, {}).get(method, {}).get(key, ""), digits)

    decision_md = f"""# Phase 3 CPU2 DECISION

## Verdict

**Нюансированный verdict: для codec-only вопроса — conditional YES; для исходного RAM <= 2 GiB target — NO-GO.**

- Если «сохранить качество» означает statistically indistinguishable или почти нулевой KL, ответ **нет**: даже лучший measured codec сохраняет хвосты distribution change.
- Если допустим инженерный уровень изменения около mean KLD 0.03–0.05 nats/token и RMS token-probability change несколько процентов, ответ **да**: scalar affine row4 уменьшает PLE в 3.76x с direct fixed-offset random access, а lossless bounded-block zstd variant — примерно в 4.01x с тем же decoded output.
- Для исходного бюджета RAM <= 2 GiB ответ всё равно **нет**: quality-preserving область начинается около 64–68 bytes/row, а бюджет допускает только 13.4 bytes/row на всю PLE table.

## Zero-PLE, deletion/retention и compositional replacement

Полный Pareto frontier вынесен в `PLE_PARETO.md`. Ключевой результат новых controlled end-to-end experiments: удаление rows не является конкурентоспособным способом уменьшения PLE. Даже exact BF16 retention 50% таблицы занимает около 19.09 GiB и даёт mean KLD {em('retain50pct_combined_exact','math')} nats/token на math, {em('retain50pct_combined_exact','multilingual_russian')} на Russian и {em('retain50pct_combined_exact','english')} на English. Uniform scalar4 занимает почти вдвое меньше — 10.13 GiB fixed-layout или 9.51 GiB bounded zstd projection — и одновременно даёт намного меньший KLD: {em('scalar_affine_row4','math')}/{em('scalar_affine_row4','multilingual_russian')}/{em('scalar_affine_row4','english')} на тех же доменах. Поэтому retention-dominated точки лежат строго хуже Pareto frontier.

Frequency/domain sparse retention ещё хуже: calibration union exact retention примерно 17.9 MiB физического sparse storage разрушает math (KLD около {em('retain_calib_union_exact','math')}), Russian (около {em('retain_calib_union_exact','multilingual_russian')}) и English (около {em('retain_englishplus_union_exact','english')} для english-plus union), потому что большинство heldout n-gram rows не встречались в calibration. Frequency-tiered `exact recurrent + scalar4 singleton + zero unseen` даёт math KLD около {em('tier_recurrent_exact_calibsingle_scalar4_zero_unseen','math')}, Russian {em('tier_recurrent_exact_calibsingle_scalar4_zero_unseen','multilingual_russian')} и English {em('tier_recurrent_exact_calibsingle_scalar4_zero_unseen','english')}. Это NO-GO для general-purpose quality. Structured JSON является исключением только потому, что PLE для этого узкого домена слабо влияет на logits: даже zero-PLE там имеет KLD {em('zero_ple','structured_json')}, а retention/tiered variants — {em('tier_recurrent_exact_calibsingle_scalar4_zero_unseen','structured_json')}.

Domain-aware same-domain retention не решает проблему даже при exact BF16 rows:

| retained calibration domain | same-domain heldout KLD | interpretation |
|---|---:|---|
| math | {em('retain_math_calib_exact','math')} | rare math n-grams не покрыты |
| Python | {em('retain_code_python_calib_exact','code_python')} | degradation остаётся большим |
| JavaScript | {em('retain_code_javascript_calib_exact','code_javascript')} | лучше других natural domains, но намного хуже scalar4 {em('scalar_affine_row4','code_javascript')} |
| Polish | {em('retain_multilingual_polish_calib_exact','multilingual_polish')} | catastrophic |
| Russian | {em('retain_multilingual_russian_calib_exact','multilingual_russian')} | catastrophic |
| English WikiText-2 | {em('retain_english_calib_exact','english')} | catastrophic |
| structured JSON | {em('retain_structured_json_calib_exact','structured_json')} | узкий repetitive domain; не generalizes |

Причина структурная: только {coverage.get('heldout_rows_seen_in_calibration_fraction', 0) * 100:.2f}% heldout unique rows встречаются в calibration, а {coverage.get('heldout_singleton_fraction', 0) * 100:.2f}% heldout unique rows — singleton. Domain identity сама по себе не задаёт reusable cluster rows: русский/польский/математический heldout почти полностью состоит из новых n-gram contexts. Поэтому нельзя удалять «холодные» rows без потери редких языковых, математических и программных паттернов.

Compositional replacement редких rows через compressed token embeddings + ridge/ELM не проходит quality gate. У head-aware linear ridge unseen-context relative L2 равен {cm('2','head_linear_ridge')} для bigram и {cm('3','head_linear_ridge')} для trigram, то есть хуже simple mean predictor, хотя seen-context error снижается до {cm('2','head_linear_ridge','seen_relative_l2_mean')}/{cm('3','head_linear_ridge','seen_relative_l2_mean')}. Это указывает на memorization calibration pairs без compositional generalization. Head-aware end-to-end variant немного лучше head-blind baseline, но всё равно разрушен: math KLD {em('compositional_head_linear_ridge','math')} вместо {em('compositional_linear_ridge','math')}, Russian {em('compositional_head_linear_ridge','multilingual_russian')} вместо {em('compositional_linear_ridge','multilingual_russian')}, English {em('compositional_head_linear_ridge','english')} вместо {em('compositional_linear_ridge','english')}; для сравнения scalar4 даёт {em('scalar_affine_row4','math')}/{em('scalar_affine_row4','multilingual_russian')}/{em('scalar_affine_row4','english')}. Он выглядит приемлемым только на structured JSON (head-aware KLD {em('compositional_head_linear_ridge','structured_json')}), где baseline sensitivity к PLE низкая. Дополнительное structural ограничение: {comp_meta.get('runtime_probe_collision_rows', 0)} из {comp_meta.get('runtime_probe_unique_rows', 0)} runtime-probe rows адресуются более чем одним distinct head/context, а row-patch может хранить только одно context-dependent prediction на row; следовательно, end-to-end compositional measurement является approximation даже до вопроса о hash-collision semantics. Поэтому compositional replacement в проверенном виде — NO-GO.

Прямые ответы на deletion fractions:

| удалено PLE | retained exact storage | math KLD | Russian KLD | English KLD | verdict |
|---:|---:|---:|---:|---:|---|
| 50% | 19.09 GiB | {em('retain50pct_combined_exact','math')} | {em('retain50pct_combined_exact','multilingual_russian')} | {em('retain50pct_combined_exact','english')} | NO-GO для strict quality; хуже и дороже scalar4 |
| 75% | 9.56 GiB | {em('retain25pct_combined_exact','math')} | {em('retain25pct_combined_exact','multilingual_russian')} | {em('retain25pct_combined_exact','english')} | NO-GO |
| 90% | 3.83 GiB | {em('retain10pct_combined_exact','math')} | {em('retain10pct_combined_exact','multilingual_russian')} | {em('retain10pct_combined_exact','english')} | NO-GO |
| 99% | 0.39 GiB | {em('retain1pct_combined_exact','math')} | {em('retain1pct_combined_exact','multilingual_russian')} | {em('retain1pct_combined_exact','english')} | NO-GO, почти zero ablation |

Эти значения относятся к combined importance-aware retention (projection sensitivity + calibration frequency + domain breadth). Random uniform retention хуже или сопоставим; sparse frequency/domain-only retention не спасает редкие языковые/математические паттерны.

## Лучший measured random-access кандидат

`scalar_affine_row4`: row-wise affine zero/scale, uniform 4 bits/component, contiguous 68-byte record на строку. Hash semantics и addressing не меняются.

| metric | value |
|---|---:|
| bytes/row | {mval('scalar_affine_row4','bytes_per_row',2)} |
| compression vs BF16 | {mval('scalar_affine_row4','compression_vs_bf16',2)}x |
| PLE-only logical size | {mval('scalar_affine_row4','total_gib',3)} GiB |
| relative L2 | {mval('scalar_affine_row4','relative_l2_mean',4)} |
| frequency-weighted projection error | {mval('scalar_affine_row4','frequency_weighted_projection',4)} |
| math mean KLD | {e2e.get('scalar_affine_row4',{}).get('math',{}).get('mean_kld','')} |
| Python mean KLD | {e2e.get('scalar_affine_row4',{}).get('code_python',{}).get('mean_kld','')} |
| JavaScript mean KLD | {e2e.get('scalar_affine_row4',{}).get('code_javascript',{}).get('mean_kld','')} |
| Polish mean KLD | {e2e.get('scalar_affine_row4',{}).get('multilingual_polish',{}).get('mean_kld','')} |
| Russian mean KLD | {e2e.get('scalar_affine_row4',{}).get('multilingual_russian',{}).get('mean_kld','')} |
| structured JSON mean KLD | {e2e.get('scalar_affine_row4',{}).get('structured_json',{}).get('mean_kld','')} |
| math median / p90 / max KLD | {e2e.get('scalar_affine_row4',{}).get('math',{}).get('median_kld','')} / {e2e.get('scalar_affine_row4',{}).get('math',{}).get('p90_kld','')} / {e2e.get('scalar_affine_row4',{}).get('math',{}).get('max_kld','')} |
| math RMS token-probability change | {e2e.get('scalar_affine_row4',{}).get('math',{}).get('rms_delta_p_pct','')}% |
| Russian same-top-p | {e2e.get('scalar_affine_row4',{}).get('multilingual_russian',{}).get('same_top_p_pct','')}% |

PPL почти не меняется и иногда улучшается: math BF16 {em('bf16_exact','math','ppl',4)} -> scalar4 {em('scalar_affine_row4','math','ppl',4)}, Python {em('bf16_exact','code_python','ppl',4)} -> {em('scalar_affine_row4','code_python','ppl',4)}, Russian {em('bf16_exact','multilingual_russian','ppl',4)} -> {em('scalar_affine_row4','multilingual_russian','ppl',4)}. Это **не доказательство улучшения модели**: KL и RMS delta p показывают, что next-token distribution изменилась. Поэтому PPL здесь использован только как NLL measurement, а не как самостоятельный quality proof.

## Самый компактный quality-equivalent вариант

`zstd64_scalar_affine_row4` — lossless bounded-block entropy coding тех же scalar4 indices:

1. rows хранятся независимыми zstd blocks по 64 rows;
2. uint64 block offset table учтён в byte accounting;
3. lookup decompresses только один bounded block, а не всю таблицу;
4. decoded output bit-exactly совпадает с `scalar_affine_row4`, поэтому NLL/KL идентичны.

Projected size: {mval('zstd64_scalar_affine_row4','bytes_per_row',2)} bytes/row, {mval('zstd64_scalar_affine_row4','compression_vs_bf16',2)}x, {mval('zstd64_scalar_affine_row4','total_gib',3)} GiB PLE-only. Это measured zstd ratio на heldout sample, не готовая llama.cpp implementation.

Adaptive exact-hot hybrid `zstd64_adaptive_scalar4_recurrent_exact` занимает почти столько же — {mval('zstd64_adaptive_scalar4_recurrent_exact','bytes_per_row',2)} bytes/row. Его end-to-end эффект маленький и mixed: math mean KLD {em('adaptive_scalar4_recurrent_exact','math')} против {em('scalar_affine_row4','math')} у uniform scalar4, English {em('adaptive_scalar4_recurrent_exact','english')} против {em('scalar_affine_row4','english')}, но Russian {em('adaptive_scalar4_recurrent_exact','multilingual_russian')} против {em('scalar_affine_row4','multilingual_russian')}. Поэтому uniform scalar4 остаётся более простым recommended baseline, а adaptive hybrid — только Pareto-adjacent alternative с более сложным two-part decoder. Frequency-weighted projection error падает с {mval('scalar_affine_row4','frequency_weighted_projection',4)} до {mval('adaptive_scalar4_recurrent_exact','frequency_weighted_projection',4)}, но recurrent exact rows составляют в среднем только {adaptive_meta.get('heldout_token_hot_coverage',{}).get('math',{}).get('mean_hot_fraction_among_16_rows',0):.4f} из 16 rows/token на math и {adaptive_meta.get('heldout_token_hot_coverage',{}).get('multilingual_russian',{}).get('mean_hot_fraction_among_16_rows',0):.4f} на Russian; большинство parallel head rows остаются quantized cold rows.

Более агрессивный `scalar_affine_row3` занимает 52 bytes/row fixed-layout или measured zstd64 projection около 51.24 bytes/row (7.63–7.75 GiB). На English/Russian/Polish/JSON его mean KLD остаётся заметно ниже math degradation, но math mean KLD вырастает до {em('scalar_affine_row3','math')} против {em('scalar_affine_row4','math')} у scalar4. Поэтому минимальный measured размер зависит от quality gate: около **9.51 GiB** для строгого engineering gate 0.03–0.05 nats/token и около **7.63 GiB** только если math degradation около 0.1 nats/token признаётся приемлемой. Ниже этого measured general-purpose candidates либо удаляют слишком много rows, либо разрушают rare/domain tails.

## Почему более сильное сжатие разрушает качество

### 1. Exact/entropy coding BF16 не даёт several-fold

Measured zstd BF16 block compression: {mval('zstd_bf16_exact_block64','bytes_per_row',2)} bytes/row вместо 256, то есть только {mval('zstd_bf16_exact_block64','compression_vs_bf16',2)}x. Order-0 entropy estimate — {entropy.get('order0_entropy_bytes_per_row', 0):.2f} bytes/row. Нижний мантиссный байт BF16 почти случаен: {entropy.get('bf16_low_byte_entropy_bits', 0):.4f} bits/component из 8. Lossless compression не является путём к 3–4x.

### 2. Duplicate/similar-row redundancy отсутствует

В 21,783 реальных traced rows exact duplicates: {structure.get('exact_duplicates', 0)}. PCA energy: top-32 только {structure.get('pca_energy',{}).get('32',0):.4f}, top-64 только {structure.get('pca_energy',{}).get('64',0):.4f}. Mean nearest-neighbor relative distance {structure.get('nearest_neighbor_relative_distance_mean',0):.4f}. Поэтому full-row sharing и row-level VQ дают relative error около 0.96.

### 3. PQ/RVQ/multi-stage/rotation уступают scalar quantization

`scaled_pq4_k4096` при 50 bytes/row имеет relative error {mval('scaled_pq4_k4096','relative_l2_mean',4)}; `scaled_pq4_k1024` при 42 bytes/row — {mval('scaled_pq4_k1024','relative_l2_mean',4)}. Это лучше старых small-codebook methods, но хуже scalar affine row3/4. Sparse correction улучшает row error, но при одинаковых ~66–68 bytes/row `scaled_pq4_k1024_sparse8` имеет math mean KLD {e2e.get('scaled_pq4_k1024_sparse8',{}).get('math',{}).get('mean_kld','')}, а uniform scalar4 — {e2e.get('scalar_affine_row4',{}).get('math',{}).get('mean_kld','')}. RVQ остаётся catastrophic в компактном диапазоне: `scaled_rvq4_k1024` при 7 bytes/row имеет relative error {mval('scaled_rvq4_k1024','relative_l2_mean',4)}. Rotation и PCA-balanced permutation не помогают: `scaled_rotpq4_k1024` — {mval('scaled_rotpq4_k1024','relative_l2_mean',4)}, `scaled_pcabalpq4_k1024` — {mval('scaled_pcabalpq4_k1024','relative_l2_mean',4)}.

### 4. Non-uniform scalar codebooks улучшают L2, но не end-to-end KL

`scalar_cb_affine_row4` снижает relative L2 с {mval('scalar_affine_row4','relative_l2_mean',4)} до {mval('scalar_cb_affine_row4','relative_l2_mean',4)}, но math mean KLD ухудшается до {e2e.get('scalar_cb_affine_row4',{}).get('math',{}).get('mean_kld','')} против {e2e.get('scalar_affine_row4',{}).get('math',{}).get('mean_kld','')} у uniform scalar4. Это прямое подтверждение, что row reconstruction error или cosine-like proxy нельзя использовать как единственный критерий качества.

### 5. RAM <= 2 GiB находится в catastrophic rate region

Для RAM <= 2 GiB только на PLE нужно максимум `2 GiB / 160,003,584 rows = 13.4 bytes/row`. Все measured methods в этом диапазоне имеют catastrophic reconstruction/projection errors: например `sensitivity_pq8_k256` при 16 bytes/row уже имеет relative error {mval('sensitivity_pq8_k256','relative_l2_mean',4)}, а adaptive low-bit variants около 11.25 bytes/row — около 0.88. Quality-preserving scalar4 область — 64–68 bytes/row, то есть 9.5–10.1 GiB только для PLE, до core/runtime/KV.

## Математическое ограничение

Gaussian reverse-waterfilling surrogate по measured covariance требует примерно 52.99 bytes/row уже для relative L2 = 0.1. Это не universal proof для не-Gaussian rows, но measured scalar4 находится рядом с этой областью: 68 bytes/row fixed, relative L2 = {mval('scalar_affine_row4','relative_l2_mean',4)}; zstd64 снижает storage до 63.85 bytes/row без изменения output. Следовательно, practical codec уже близок к информационному rate-distortion massif: дальнейшее several-fold уменьшение ниже ~50 bytes/row должно увеличивать distortion выше уровня, который уже даёт measurable KL tails. Measured scalar3 подтверждает это: 52 bytes/row, relative error {mval('scalar_affine_row3','relative_l2_mean',4)}, math mean KLD {e2e.get('scalar_affine_row3',{}).get('math',{}).get('mean_kld','')} вместо {e2e.get('scalar_affine_row4',{}).get('math',{}).get('mean_kld','')}.

Отдельное exact-coding ограничение жёстче: почти случайный low mantissa byte требует порядка 128 bytes/row даже при идеально предсказуемом high byte. Универсальной математической теоремы невозможности approximate compression нет, но measured covariance + entropy + отсутствие duplicates объясняют, почему post-hoc codecs упираются в 60–70 bytes/row.

## Random access и latency

Direct fixed-layout scalar4 decode — {next((r['decode_tokens_per_s'] for r in read_csv(RAW / 'random_access_decode.csv') if r['method'] == 'scalar_affine_row4_interleaved'), '')} tokens/s на AVX2 VM microbenchmark; scalar codebook variant — {next((r['decode_tokens_per_s'] for r in read_csv(RAW / 'random_access_decode.csv') if r['method'] == 'scalar_cb_affine_row4_interleaved'), '')} tokens/s. Это намного выше 100 tokens/s, поэтому decode compute не bottleneck. Для zstd64 measured Python-wrapper decode bounded 64-row block занял около 8.66 us; даже pessimistic 16 independent blocks/token остаются выше 100 tokens/s, хотя production C implementation не писалась.

Storage latency отдельно: случайные reads на VM около 85–91 us почти не зависят от 32/256/4096 bytes из-за page/IO granularity. Compressed bytes помогают RAM residency и bandwidth, но не устраняют random-page access pattern.

## Что остаётся непроверенным

1. Training-aware или fine-tuned PLE compression, где downstream weights адаптируются к quantization noise.
2. Намного большие offline codebooks, обученные на миллионах строк, включая non-greedy residual optimization.
3. Structured sparsity или learned transform coding с downstream Jacobian, а не projection surrogate.
4. Полная compressed-storage implementation в llama.cpp не писалась: random access проверен fixed-layout accounting и AVX2 decode microbenchmark, а end-to-end patch использовал BF16 GGUF как controlled substrate.
5. End-to-end probes ограничены exact 512 heldout tokens на домен и двумя 256-token chunks; llama.cpp оценивает вторую половину каждого chunk, то есть 256 scored positions per probe. Этого достаточно для controlled comparison и обнаружения KL/RMS changes, но это не long-context benchmark и не full-probe scoring of every position.
6. Zstd+adaptive hybrid — byte-accounted composition measured components, не отдельно реализованный storage engine.

## Итоговый ответ

**PLE можно сократить примерно в 3.76x fixed-layout или около 4.01x bounded-block entropy hybrid с быстрым random access и умеренным, но clearly measurable distribution change.** Это не является строгим сохранением качества: mean KLD для scalar4 доходит до {em('scalar_affine_row4','english')} nats/token на English и {em('scalar_affine_row4','multilingual_polish')} на Polish, RMS probability change — несколько процентов, а rare-token tails остаются. В serialized checkpoint это экономит примерно 28.01 GiB для fixed scalar4 или 28.63 GiB для measured zstd64 scalar4 projection — около 27.05% полного checkpoint payload. Relaxed scalar3 frontier экономит около 30.51 GiB, но с math KLD {em('scalar_affine_row3','math')}. Для исходного RAM <= 2 GiB target такой путь недостаточен; поэтому практический verdict для исходных constraints — **NO-GO**, несмотря на то что codec-only результат существенно лучше прежних 1/2-bit выводов.
"""
    (OUT / "DECISION.md").write_text(decision_md, encoding="utf-8")

    def kld(method: str, domain: str):
        qmethod = method
        if qmethod.startswith(("zstd16_", "zstd64_")):
            qmethod = qmethod.split("_", 1)[1]
        return e2e.get(qmethod, {}).get(domain, {}).get("mean_kld")

    pareto_methods = [
        "zero_ple",
        "compositional_linear_ridge",
        "compositional_head_linear_ridge",
        "retain1pct_combined_exact",
        "random_retain1_exact",
        "retain10pct_combined_exact",
        "random_retain10_exact",
        "retain25pct_combined_exact",
        "random_retain25_exact",
        "zstd64_scalar_affine_row3",
        "scalar_affine_row3",
        "zstd64_scalar_affine_row4",
        "scalar_affine_row4",
        "zstd64_adaptive_scalar4_recurrent_exact",
        "scalar_affine_row5",
        "scalar_affine_row6",
        "retain50pct_combined_exact",
        "random_retain50_exact",
    ]
    domain_order = ("math", "multilingual_russian", "english", "structured_json")
    orig_gib = TOTAL_ROWS * 256.0 / 1024**3
    checkpoint_gib = 105.84157323092222
    inv_path = ROOT / "results" / "model_inventory.json"
    if inv_path.exists():
        checkpoint_gib = float(load_json(inv_path).get("checkpoint_payload_gib", checkpoint_gib))
    pareto_rows = []
    for method in pareto_methods:
        r = by.get(method)
        if not r:
            continue
        vals = [kld(method, d) for d in domain_order]
        nums = [float(x) for x in vals if x not in (None, "")]
        if len(nums) != len(domain_order):
            continue
        total_gib = float(r.get("total_gib") or 0.0)
        pareto_rows.append({
            "method": method,
            "gib": total_gib,
            "klds": vals,
            "max_kld": max(nums),
            "savings_gib": orig_gib - total_gib,
        })
    pareto_rows.sort(key=lambda x: (x["gib"], x["max_kld"]))
    frontier = []
    bestq = float("inf")
    for x in pareto_rows:
        if x["max_kld"] < bestq - 1e-12:
            frontier.append(x)
            bestq = x["max_kld"]

    def cell(v, digits=3):
        return "" if v in (None, "") else f"{float(v):.{digits}f}"

    lines = [
        "# PLE storage-quality Pareto frontier",
        "",
        "Качество здесь — teacher mean KLD на exact 512-token heldout probes при неизменном core; агрегируется вторая половина каждого 256-token chunk. `max KLD` — максимум среди четырёх controlled domains: math, Russian, English, structured JSON. Это conservative scalar, а не claim единственной acceptable threshold.",
        "",
        "| method | PLE GiB | saved GiB vs BF16 PLE | math KLD | Russian KLD | English KLD | JSON KLD | max KLD | Pareto? |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    frontier_set = {x["method"] for x in frontier}
    for x in pareto_rows:
        lines.append(
            f"| `{x['method']}` | {x['gib']:.4f} | {x['savings_gib']:.3f} | "
            + " | ".join(cell(v) for v in x["klds"])
            + f" | {x['max_kld']:.3f} | {'yes' if x['method'] in frontier_set else 'no'} |"
        )
    lines += [
        "",
        "## Интерпретация frontier",
        "",
        "1. `zero_ple` и compositional replacement почти бесплатны по storage, но general-domain quality разрушена. Они остаются на формальном frontier только потому, что у них экстремально маленький размер; это не quality success.",
        "2. Exact retention 50/75/90/99% не попадает в практический frontier: scalar4 одновременно занимает меньше или сопоставимо и даёт на порядок меньший KL на math/Russian/English.",
        "3. При relaxed gate, допускающем math KLD около 0.1 nats/token, минимальный measured general-purpose вариант — `zstd64_scalar_affine_row3` около 7.64 GiB. При более строгом gate около 0.03–0.05 nats/token минимальный measured вариант — `zstd64_scalar_affine_row4` около 9.51 GiB.",
        "4. Если требуется statistically indistinguishable quality, ни один measured post-hoc вариант не проходит gate: даже scalar4 имеет measurable KL/RMS probability changes.",
        "",
        "## Экономия в полном checkpoint",
        "",
        f"BF16 logical PLE table занимает {orig_gib:.3f} GiB. Полный checkpoint payload inventory — {checkpoint_gib:.3f} GiB. Поэтому `scalar_affine_row4` fixed-layout экономит {orig_gib - float(by.get('scalar_affine_row4', {}).get('total_gib', 0.0)):.3f} GiB, а `zstd64_scalar_affine_row4` projection экономит {orig_gib - float(by.get('zstd64_scalar_affine_row4', {}).get('total_gib', 0.0)):.3f} GiB ({(orig_gib - float(by.get('zstd64_scalar_affine_row4', {}).get('total_gib', 0.0))) / checkpoint_gib * 100:.2f}% полного checkpoint payload). Это реальная экономия serialized bytes при замене PLE table; runtime RAM дополнительно зависит от core, page cache, KV и decoder implementation.",
        "",
        "Ограничения: zstd bytes/row измерены на heldout sample order и являются projection для полной таблицы; retention thresholds для importance-aware variants калиброваны на 4,096 uniform random rows, поэтому физический процент полной таблицы является sample-estimated, а не результатом полного scan 160M rows. Quality measurements являются exact end-to-end measurements на controlled probes.",
    ]
    (OUT / "PLE_PARETO.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"results": len(merged), "benchmarks": len(bench_rows), "out": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
