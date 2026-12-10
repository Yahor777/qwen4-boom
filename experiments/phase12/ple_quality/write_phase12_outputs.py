#!/usr/bin/env python3
"""Copy Phase12 outputs into research/ and write decision/handoff/reproduction docs."""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

from phase12_common import OUT, P11_RESEARCH, RESEARCH, ROOT, json_dump, sha256_file, write_csv

NON_PLE_COMPONENT_BYTES = 1_855_525_376 + 902_822_144 + 11_006_560 + 3_653_793_520 + 801_484_032
TEN_GB = 10_000_000_000


def readcsv(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open()))


def num(row: dict, key: str) -> float:
    return float(row[key])


def main() -> None:
    RESEARCH.mkdir(parents=True, exist_ok=True)
    quality = readcsv(OUT / "PLE_QUALITY_CURVE.csv")
    adaptive = readcsv(OUT / "ADAPTIVE_ROW_PARETO.csv") + readcsv(OUT / "ADAPTIVE_MULTILEVEL_PARETO.csv")
    lossless = readcsv(OUT / "LOSSLESS_COMPRESSION_AUDIT.csv")
    for r in lossless:
        r["sample_population"] = "phase5_bounded_teacher_unique_rows_frequency_biased"
    random_lossless = readcsv(OUT / "LOSSLESS_RANDOM_ROWS.csv")
    lookup = readcsv(OUT / "LOOKUP_BENCHMARK.csv")
    mmap_lookup = {r["codec"]: float(r["random_warm_ns_per_lookup"]) for r in lookup if r["compressed_block_rows"] == "0"}
    b64_lookup = {r["codec"]: float(r["random_warm_ns_per_lookup"]) for r in lookup if r["compressed_block_rows"] == "64"}
    for r in quality:
        codec = r["codec"]
        mmap_ns = mmap_lookup.get(codec)
        b64_ns = b64_lookup.get(codec)
        r["lookup_uncompressed_mmap_random_warm_ns"] = mmap_ns
        r["lookup_block64_zstd_random_warm_ns"] = b64_ns
        if mmap_ns is not None:
            r["decode_plus_uncompressed_mmap_ns_per_row_cpu_reference_estimate"] = float(r["decode_ns_per_row_cpu_reference"]) + mmap_ns
        else:
            r["decode_plus_uncompressed_mmap_ns_per_row_cpu_reference_estimate"] = None
        r["lookup_latency_evidence"] = "MEASURED bounded CPU mmap/block-zstd lookup plus Python reference decode; sum is component-wise estimate, not production kernel or full-table storage evidence"

    write_csv(RESEARCH / "PLE_QUALITY_CURVE.csv", quality)
    write_csv(RESEARCH / "PLE_PARETO.csv", adaptive)
    write_csv(RESEARCH / "LOSSLESS_COMPRESSION_AUDIT.csv", lossless + random_lossless)
    write_csv(RESEARCH / "LOOKUP_BENCHMARK.csv", lookup)

    q = {r["codec"]: r for r in quality}
    pvq = q["pvq17_m17"]
    scalar2 = q["scalar_lloyd2_rms"]
    scalar1 = q["scalar_lloyd1_rms"]
    scalar3 = q["scalar_lloyd3_rms"]
    scalar4 = q["scalar_lloyd4_rms"]
    iq4 = q["gguf_iq4_nl"]
    q8 = q["gguf_q8_0"]
    h33 = q["pvq33_h33"]

    uniform_bytes = int(num(pvq, "total_bytes_exact_direct_projection"))
    total_uniform = NON_PLE_COMPONENT_BYTES + uniform_bytes
    scalar2_bytes = int(num(scalar2, "total_bytes_exact_direct_projection"))
    total_scalar2 = NON_PLE_COMPONENT_BYTES + scalar2_bytes
    h33_bytes = int(num(h33, "total_bytes_exact_direct_projection"))
    total_h33 = NON_PLE_COMPONENT_BYTES + h33_bytes
    scalar3_bytes = int(num(scalar3, "total_bytes_exact_direct_projection"))
    total_scalar3 = NON_PLE_COMPONENT_BYTES + scalar3_bytes

    adaptive_candidates = [
        r for r in adaptive
        if r.get("fits_uniform_pvq17_budget") == "True"
        and not str(r.get("selector", "")).startswith(("uniform_", "all_"))
    ]
    best_adaptive = min(adaptive_candidates, key=lambda r: float(r["validation_output_mean"])) if adaptive_candidates else None
    binary_l13 = [r for r in adaptive if r.get("config") == "binary_l13_h33"]
    best_binary_l13 = min(binary_l13, key=lambda r: float(r["validation_output_mean"])) if binary_l13 else None
    binary_x9 = [r for r in adaptive if r.get("selector") in {"random_control", "calibration_frequency", "own_error_gain", "frequency_times_gain", "causal_head_frequency_gain", "causal_head_gain", "metric_gain", "causal_head_metric_gain", "causal_head_frequency_metric_gain"} and "config" not in r]
    best_binary_x9 = min(binary_x9, key=lambda r: float(r["validation_output_mean"])) if binary_x9 else None

    def lookup_row(codec: str, block: str) -> dict:
        return next(r for r in lookup if r["codec"] == codec and r["compressed_block_rows"] == block)

    def us(x: str | float) -> float:
        return float(x) / 1000.0

    mmap_vals = [float(r["random_warm_ns_per_lookup"]) / 1000.0 for r in lookup if r["compressed_block_rows"] == "0"]
    mmap_min, mmap_max = min(mmap_vals), max(mmap_vals)
    pvq64 = lookup_row("pvq17_m17", "64")
    pvq256 = lookup_row("pvq17_m17", "256")
    s2_64 = lookup_row("scalar_lloyd2_rms", "64")
    s2_256 = lookup_row("scalar_lloyd2_rms", "256")
    iq64 = lookup_row("gguf_iq4_nl", "64")
    iq256 = lookup_row("gguf_iq4_nl", "256")
    q8_64 = lookup_row("gguf_q8_0", "64")
    q8_256 = lookup_row("gguf_q8_0", "256")
    def decode_plus_mmap_us(codec: str) -> float:
        return float(q[codec]["decode_ns_per_row_cpu_reference"]) / 1000.0 + us(lookup_row(codec, "0")["real_validation_ns_per_lookup"])

    decode_mmap = {codec: decode_plus_mmap_us(codec) for codec in q}
    worst_decode_mmap_us = max(decode_mmap.values())
    worst_decode_mmap_codec = max(decode_mmap, key=decode_mmap.get)
    serial_decode_rows_per_s = 1_000_000.0 / worst_decode_mmap_us
    pvq_decode_mmap_us = decode_mmap["pvq17_m17"]

    sparse = P11_RESEARCH / "PLE_RC1_BOUNDED_SPARSE.bin"
    vectors = P11_RESEARCH / "PLE_RC1_TEST_VECTORS.npz"
    codebooks = P11_RESEARCH / "PLE_RC1_CODEBOOKS_BF16.npz"
    control_vectors = RESEARCH / "SCALAR2_CONTROL_TEST_VECTORS.npz"
    artifact_hashes = {
        "phase11_bounded_sparse_bin": sha256_file(sparse),
        "phase11_test_vectors_npz": sha256_file(vectors),
        "phase11_codebooks_npz": sha256_file(codebooks),
        "scalar2_control_test_vectors_npz": sha256_file(control_vectors),
        "pr40_quality_matrix_csv": sha256_file(RESEARCH / "input_evidence" / "PR40_QUALITY_MATRIX.csv"),
        "external_gguf_inventory_json": sha256_file(RESEARCH / "input_evidence" / "EXTERNAL_GGUF_INVENTORY.json"),
    }

    candidate = {
        "schema": "qwen4boom.phase12.ple-candidate.v1",
        "decision": "BEST_COMPACT_CANDIDATE_QUALITY_NO_GO__CONTROL_OVER_BUDGET",
        "best_compact_candidate": {
            "codec": "uniform_pvq17_m17",
            "exact_direct_projection_bytes": uniform_bytes,
            "complete_model_projection_bytes_with_rc1_components": total_uniform,
            "margin_to_10gb_bytes": TEN_GB - total_uniform,
            "validation_output_mean": num(pvq, "validation_output_mean"),
            "validation_majority_unseen_output_mean": num(pvq, "validation_majority_unseen_output_mean"),
            "controlled_mean_kl_all_rows": None,
            "controlled_mean_domain_kl": None,
            "controlled_worst_domain_mean_kl": None,
            "controlled_ppl_ratio": None,
            "controlled_downstream_status": "NOT_MEASURED for uniform PVQ17; do not extrapolate from Scalar1",
            "nearest_measured_control_scalar1": {
                "mean_domain_kl_controlled": num(scalar1, "mean_domain_kl_controlled"),
                "mean_kl_all_rows_controlled": num(scalar1, "mean_kl_controlled"),
                "worst_domain_mean_kl_controlled": num(scalar1, "worst_domain_mean_kl_controlled"),
                "ppl_ratio_controlled": num(scalar1, "ppl_ratio_controlled"),
                "note": "PR40 compressed_ple_only arm is Scalar1 quantized K+V, not PVQ17",
            },
            "quality_gate_status": "NOT_APPROVED: uniform PVQ17 downstream KLD/PPL unmeasured and Phase10/11 intermediate output-improvement gate failed; nearest Scalar1 surrogate control already fails KLD gates but is not a PVQ17 measurement",
            "production_artifact": {
                "bounded_sparse_file": "research/phase11/working_model_rc1/PLE_RC1_BOUNDED_SPARSE.bin",
                "sha256": artifact_hashes["phase11_bounded_sparse_bin"],
                "rows": 43024,
                "bytes": sparse.stat().st_size,
                "test_vectors": "research/phase11/working_model_rc1/PLE_RC1_TEST_VECTORS.npz",
                "test_vectors_sha256": artifact_hashes["phase11_test_vectors_npz"],
                "streaming_encoder": "experiments/phase11/working_model_rc1/streaming_encoder.py",
                "streaming_builder": "experiments/phase11/working_model_rc1/streaming_builder.py",
                "decoder": "experiments/phase11/working_model_rc1/ple_rc1_format.py",
                "limitation": "bounded artifact only; full table absent on VM, but deterministic streaming builder exists",
            },
        },
        "quality_intermediate_candidate": {
            "codec": "uniform_pvq33_h33",
            "exact_direct_projection_bytes": int(num(h33, "total_bytes_exact_direct_projection")),
            "complete_model_projection_bytes_with_rc1_components": NON_PLE_COMPONENT_BYTES + int(num(h33, "total_bytes_exact_direct_projection")),
            "over_10gb_bytes": NON_PLE_COMPONENT_BYTES + int(num(h33, "total_bytes_exact_direct_projection")) - TEN_GB,
            "validation_output_mean": num(h33, "validation_output_mean"),
            "validation_majority_unseen_output_mean": num(h33, "validation_majority_unseen_output_mean"),
            "status": "INTERMEDIATE_QUALITY_REFERENCE_ONLY: smaller and locally better than scalar2, still far above the PLE budget and not quality-approved",
            "decoder": "experiments/phase12/ple_quality/ple_codecs.py plus Phase11 PLENC1-compatible pack/unpack helpers",
        },
        "control_candidate": {
            "codec": "scalar_lloyd2_rms",
            "exact_direct_projection_bytes": scalar2_bytes,
            "complete_model_projection_bytes_with_rc1_components": total_scalar2,
            "over_10gb_bytes": total_scalar2 - TEN_GB,
            "validation_output_mean": num(scalar2, "validation_output_mean"),
            "validation_majority_unseen_output_mean": num(scalar2, "validation_majority_unseen_output_mean"),
            "validation_ppl_wikitext": num(scalar2, "validation_ppl_wikitext"),
            "heldout_ppl_wikitext": num(scalar2, "heldout_ppl_wikitext"),
            "heldout_ppl_relative_increase_vs_bf16": 7.5805 / 7.4901 - 1.0,
            "status": "QUALITY_CONTROL_ONLY: better local error and measured narrow-corpus PPL, but physically over budget and controlled KLD unmeasured",
            "test_vectors": "research/phase12/ple_quality/SCALAR2_CONTROL_TEST_VECTORS.npz",
            "test_vectors_sha256": artifact_hashes["scalar2_control_test_vectors_npz"],
            "decoder": "experiments/phase12/ple_quality/ple_codecs.py",
        },
        "quality_reference_points": {
            "gguf_iq4_nl": {"bytes": int(num(iq4, "total_bytes_exact_direct_projection")), "validation_output_mean": num(iq4, "validation_output_mean"), "validation_ppl_wikitext": num(iq4, "validation_ppl_wikitext")},
            "gguf_q8_0": {"bytes": int(num(q8, "total_bytes_exact_direct_projection")), "validation_output_mean": num(q8, "validation_output_mean")},
            "pvq33_h33": {"bytes": int(num(h33, "total_bytes_exact_direct_projection")), "validation_output_mean": num(h33, "validation_output_mean")},
        },
        "adaptive_result": "NO-GO: best measured equal-byte row-adaptive configuration remains worse than uniform PVQ17",
        "lossless_result": "NO-GO for meaningful savings: representative random-row PVQ17 zstd ratio >=1.00; other quantized formats save only about 2-5% payload before index overhead and less after it; BF16 compresses but remains huge",
        "non_ple_component_bytes_rc1_reference": NON_PLE_COMPONENT_BYTES,
        "available_ple_budget_bytes_before_margin": TEN_GB - NON_PLE_COMPONENT_BYTES,
    }
    json_dump(RESEARCH / "PLE_CANDIDATE.json", candidate)

    gpu_tasks = {
        "schema": "qwen4boom.phase12.gpu-tasks.v1",
        "priority_order": [
            {
                "id": "P12_GPU1_HIGH_RATE_QUALITY_CURVE",
                "priority": 1,
                "task": "Measure controlled teacher-forced KLD/PPL/top1 for exact numerical dequantization of gguf_q8_0, gguf_iq4_nl, gguf_q4_0, scalar_lloyd4_rms, scalar_lloyd3_rms, scalar_lloyd2_rms and pvq33_h33 on the same aligned multi-domain corpus used in PR40.",
                "reason": "establish the real size→KLD/PPL boundary instead of extrapolating local Value error",
                "max_gpu_jobs": 7,
                "forbid": "no retraining, no validation/test tuning, no nearly identical codec sweep",
            },
            {
                "id": "P12_GPU2_BEST_COMPACT_VS_CONTROL",
                "priority": 2,
                "task": "Measure uniform PVQ17 exact PLENC1 semantics against scalar_lloyd2_rms control with identical prompts, core, seed and domain split; include rare/unseen multilingual, math, python, javascript and json_tool strata.",
                "bounded_sparse_artifact_sha256": artifact_hashes["phase11_bounded_sparse_bin"],
                "test_vectors_sha256": artifact_hashes["phase11_test_vectors_npz"],
                "reason": "verify whether scalar2's narrow WikiText PPL advantage survives controlled multi-domain KLD measurement",
            },
            {
                "id": "P12_GPU3_NEAR_SIZE_NEGATIVE_CONTROL",
                "priority": 3,
                "task": "Use existing PR40 scalar_lloyd1_rms controlled measurement as a negative control; run a random-row-allocation negative control only if GPU budget remains.",
                "reason": "separate codec value from bitrate alone",
            },
            {
                "id": "P12_GPU4_NO_ADAPTIVE_PRIORITY",
                "priority": 4,
                "task": "Do not spend GPU on Phase12 adaptive row allocation unless a new CPU result first beats uniform PVQ17 at strictly equal physical bytes.",
                "reason": "best measured adaptive configuration is still worse locally and has no downstream evidence",
            },
        ],
        "common_requirements": {
            "core_reference": "controlled_iq3xxs_core_exact_bf16_ple_surrogate plus, if available, full-BF16 reference",
            "metrics": ["mean domain KLD", "worst-domain mean KLD", "PPL ratio", "top1", "hidden layer propagation", "lookup latency"],
            "evidence_boundary": "T4 or cloud GPU is not RX570 speed evidence; surrogate KLD is not integrated codec/autoregressive/full-model proof",
            "artifact_handoff": "use exact row ids and quantized payload semantics from research/phase12/ple_quality/PLE_CANDIDATE.json and Phase11 test vectors",
        },
    }
    json_dump(RESEARCH / "GPU_TASKS.json", gpu_tasks)

    local_inputs = {}
    for key, rel in [
        ("phase5_teacher_activations_npz", "data/phase5/ple_compensation/teacher_activations_s256_all.npz"),
        ("phase6_random_rows_npz", "data/phase6_random_rows.npz"),
    ]:
        path = ROOT / rel
        if path.exists():
            local_inputs[key] = {"path": rel, "bytes": path.stat().st_size, "sha256": sha256_file(path), "committed": False}
    hashes = {"artifacts": artifact_hashes, "local_uncommitted_inputs": local_inputs, "non_ple_component_bytes_rc1_reference": NON_PLE_COMPONENT_BYTES}
    json_dump(RESEARCH / "SOURCE_HASHES.json", hashes)

    codec_spec = """# Phase 12 — bounded PLE codec specification

## Canonical row model

Physical PLE rows are width128 BF16 values. A token uses16 rows/heads, concatenated to width2048. Head-local table sizes are the canonical `PLE_HEAD_VOCAB_SIZES`; row-id hashing/collision behaviour is the pre-existing Qwen PLE addressing semantics and is not changed by any codec here. Downstream exact evaluation must use key projection, grouped RMSNorm gate, sigmoid/signed-square-root gate semantics and causal depthwise convolution from the Phase9/Phase11 reference; `ple_out` is only the PLE delta.

## scalar_lloyd{1,2,3,4}_rms diagnostic control format

Per row:

1. compute RMS scale `sqrt(mean(x^2)+1e-20)` in float32;
2. round scale to BF16 round-to-nearest-even and store its16 bits little-endian in payload bytes0..1;
3. normalize `x/scale` and choose the nearest frozen Lloyd center using midpoint boundaries;
4. bit-pack indices little-endian after the scale;
5. decode as BF16-round(`center[idx] * scale`).

Frozen centers are in `results/phase2/ngram_quantization_screen.json` during experiments and reproduced through `experiments/phase12/ple_quality/ple_codecs.py`. `SCALAR2_CONTROL_TEST_VECTORS.npz` is the exact handoff vector set.

## GGUF-compatible references

- Q8_0: independent32-value blocks; fp16 scale `amax/127`; signed int8 round-away-from-zero; row payload136 bytes.
- Q4_0: independent32-value blocks; fp16 scale `max/-8`; packed low/high nibbles with the llama.cpp ordering; row payload72 bytes.
- IQ4_NL: nonlinear lattice `[-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113]`, independent32-value blocks and fp16 scale; row payload72 bytes. The Python implementation follows llama.cpp scale-search semantics but is a numerical reference, not bit-certified against the C implementation.

## PVQ17 production candidate

Uniform PVQ17 uses the Phase11 PLENC1-compatible direct layout, exact deterministic encoder/builder and BF16 codebooks. Use `research/phase11/working_model_rc1/FORMAT_SPEC.md`, `ple_rc1_format.py`, `streaming_encoder.py`, `streaming_builder.py` and `PLE_RC1_TEST_VECTORS.npz`. It is the only production-format candidate here; scalar/GGUF rows in this phase are diagnostic/evaluation references unless Agent1 chooses standard GGUF despite the size penalty.
"""
    (RESEARCH / "CODEC_SPEC.md").write_text(codec_spec, encoding="utf-8")

    decision = f"""# Phase 12 — PLE quality-first breakthrough: DECISION

## Вердикт

**NO-GO для quality-first compact PLE в пределах ≤10GB complete model.** Реальная граница качества теперь измерена лучше, но она показывает противоположное breakthrough: форматы с малой локальной функциональной ошибкой физически слишком велики, компактный uniform PVQ17 не имеет downstream proof и уже провалил intermediate local gate, а ближайший measured Scalar1 surrogate катастрофически проваливает KLD. End-to-end GO не заявляется.

## Измеренная size→quality граница

| codec | exact direct PLE bytes | validation output mean | unseen mean | downstream evidence |
|---|---:|---:|---:|---|
| BF16 exact | 40,960,819,200 | 0.000000 | 0.000000 | reference; controlled surrogate KLD≈8.69e-7 |
| GGUF Q8_0 | 21,760,446,464 | 0.003448 | 0.003509 | controlled KLD NOT_MEASURED |
| GGUF IQ4_NL | 11,520,262,144 | 0.049125 | 0.050092 | WikiText validation PPL 4.4142 vs BF16 4.4655, narrow/noisy |
| GGUF Q4_0 | 11,520,262,144 | 0.055479 | 0.056609 | controlled KLD NOT_MEASURED |
| scalar Lloyd4 RMS | 10,560,311,296 | 0.062461 | 0.063672 | controlled KLD NOT_MEASURED |
| scalar Lloyd3 RMS | 8,000,266,240 | 0.119774 | 0.121985 | controlled KLD NOT_MEASURED |
| scalar Lloyd2 RMS | 5,440,196,608 | 0.225580 | 0.229172 | WikiText validation/heldout PPL 4.5161/7.5805 vs BF16 4.4655/7.4901 |
| PVQ33 H33 | 5,281,255,424 | 0.203177 | 0.218247 | controlled KLD NOT_MEASURED |
| scalar Lloyd1 RMS | 2,880,155,648 | 0.426284 | 0.430549 | controlled surrogate mean-domain KLD **0.099275** (ALL-token micro **0.081655**), worst-domain **0.196873**, PPL ratio **1.012420**; WikiText validation/heldout PPL 4.5926/7.7626 |
| **uniform PVQ17** | **2,721,198,080** | **0.373953** | **0.398287** | controlled downstream KLD/PPL **NOT_MEASURED**; local intermediate gate failed in Phase10/11 |
| PVQ13 L13 | 2,080,407,552 | 0.454993 | 0.471766 | controlled KLD NOT_MEASURED |
| PVQ9 X9 | 1,440,198,656 | 0.559258 | 0.574012 | controlled KLD NOT_MEASURED |

Это не просто Value-vector error: метрика output mean вычислена через exact decomposed PLE forward (key projection, gate, grouped normalization и causal convolution) на bounded real teacher activations. Но downstream KLD/PPL заполнены только там, где существуют реальные прошлые measurements. Отсутствующие ячейки не экстраполировались. Byte column — exact custom direct-layout projection; external HF GGUF metadata даёт фактические ngram-only sizes **40,960,917,696** BF16 и **21,760,487,616** Q8_0 bytes. IQ4_NL quantization здесь — GGUF-compatible Python numerical reference, не bit-certified against llama.cpp.

Multilingual rows действительно хуже compact formats: для uniform PVQ17 validation output mean Russian/Polish **0.408345/0.404108** против English **0.379406**; для scalar2 — **0.236387/0.235171** против English **0.227611**. Поэтому rare multilingual evidence explicitly included in `PLE_QUALITY_CURVE.csv`/`PLE_PARETO.csv`, но не использовалась для fitting.

## Budget tradeoff

При RC1 non-PLE components **7,224,631,632 bytes** доступный PLE budget до decimal 10GB равен **2,775,368,368 bytes**. Uniform PVQ17 занимает **2,721,198,080 bytes** и оставляет только **54,170,288 bytes** margin, но не quality-approved: downstream не измерен, а local intermediate gate провален. `scalar_lloyd2_rms` требует **5,440,196,608 bytes** PLE и даёт complete projection **12,664,828,240 bytes**, то есть **2,664,828,240 bytes over 10GB**. Ближайший более качественный custom intermediate `uniform_pvq33_h33` занимает **{h33_bytes:,} bytes** PLE и даёт complete projection **{total_h33:,} bytes** (**{total_h33 - TEN_GB:,} over**), но validation output mean всё ещё **{float(h33['validation_output_mean']):.6f}**; scalar3 при **{scalar3_bytes:,} bytes** PLE даёт complete projection **{total_scalar3:,} bytes**. IQ4_NL/Q4 требуют **11.52GB только для PLE**, Q8 — **21.76GB**. Поэтому качественные high-rate форматы нельзя честно назвать путём к ≤10GB без новых breakthrough вне PLE.

## Обратимая компрессия

Реальные block-zstd archives с exact roundtrip были построены для bounded rows; дополнительно измерены frozen stratified random rows (1024/head), чтобы не переоценивать compressibility из-за frequency-selected teacher rows.

Ключевые random-row ratios block256:

| quantized representation | zstd/raw ratio | вывод |
|---|---:|---|
| PVQ17 M17 | **1.0023** | нет savings; high-entropy indices |
| scalar Lloyd2 | 0.9675 | около3.2% payload savings до index overhead |
| scalar Lloyd4 | 0.9577 | около4.2% |
| Q4_0 | 0.9541 | около4.6% |
| IQ4_NL | 0.9848 | около1.5% |
| Q8_0 | 0.9669 | около3.3% |
| BF16 exact | 0.7795 | большой ratio, но итог всё равно около32GB |

Exact duplicate rows negligible: например PVQ17 имеет только59 duplicate payloads из43,024 bounded rows. Codeword entropy почти максимальна: PVQ17 **7.9996/8 bits**, scalar2 **1.915/2**, Q4 **3.775/4**, Q8 **7.692/8**. Exact row dictionary with indices занимает **1.058–1.116×** raw payload для compact formats, то есть compact dictionary не даёт savings. XOR/delta encoding ухудшает compression почти во всех quantized formats. Frequency-biased bounded PVQ17 показывал ratio0.937, но random-row PVQ17 ratio≥1.0 доказывает, что это нельзя использовать как full-table estimate.

Даже если использовать random-row ratios и не считать row-id/head arrays в canonically ordered full table, block256 scaling estimates остаются не breakthrough: PVQ17 **{int(float(lookup_row('pvq17_m17','256')['compressed_total_physical_model_bytes_bounded_scaling_estimate'])):,} bytes** против raw projection **{int(float(lookup_row('pvq17_m17','256')['total_physical_model_bytes_projection'])):,}**, scalar2 **{int(float(lookup_row('scalar_lloyd2_rms','256')['compressed_total_physical_model_bytes_bounded_scaling_estimate'])):,}** против **{int(float(lookup_row('scalar_lloyd2_rms','256')['total_physical_model_bytes_projection'])):,}**, Q4 **{int(float(lookup_row('gguf_q4_0','256')['compressed_total_physical_model_bytes_bounded_scaling_estimate'])):,}** против **{int(float(lookup_row('gguf_q4_0','256')['total_physical_model_bytes_projection'])):,}**. То есть после random-access index overhead savings либо отрицательные, либо порядка3–5%, а compact formats всё равно не решают quality/size conflict. **Направление lossless compression закрыто для значимого breakthrough.**

## Lookup/access

CPU bounded benchmark показывает, что uncompressed mmap row fetch около **{mmap_min:.2f}–{mmap_max:.2f}µs/row** в Python reference. Для практически relevant formats block64/block256 zstd random access: PVQ17 **{us(pvq64['random_warm_ns_per_lookup']):.2f}/{us(pvq256['random_warm_ns_per_lookup']):.2f}µs**, scalar2 **{us(s2_64['random_warm_ns_per_lookup']):.2f}/{us(s2_256['random_warm_ns_per_lookup']):.2f}µs**, IQ4 **{us(iq64['random_warm_ns_per_lookup']):.2f}/{us(iq256['random_warm_ns_per_lookup']):.2f}µs**, Q8 **{us(q8_64['random_warm_ns_per_lookup']):.2f}/{us(q8_256['random_warm_ns_per_lookup']):.2f}µs**. Но эти compressed reads не дают meaningful savings, поэтому более relevant operational accounting — uncompressed mmap plus decode: uniform PVQ17 **{pvq_decode_mmap_us:.2f}µs/row**, worst measured codec `{worst_decode_mmap_codec}` **{worst_decode_mmap_us:.2f}µs/row**, то есть около{serial_decode_rows_per_s:,.0f} rows/s даже в serial Python reference. Это всё ещё примерно{serial_decode_rows_per_s / 1600:.1f}× выше1600 rows/s, необходимых для100 tok/s при16 rows/token. Hot cache capacity4096 дал только **{float(pvq64['hot_cache_hit_rate_validation_stream']):.2%}** hit rate на validation stream, поэтому cache не следует считать гарантированным latency fix. PLE lookup не является главным bottleneck при таком conservative accounting; main cost — physical storage size и downstream quality, хотя production kernel всё равно должен быть оптимизирован. mmap/CPU lazy loading не является compression и не уменьшает total physical model size.

## Adaptive representation

Новый row-level adaptive screen не повторяет failed Phase11 per-head equal-byte allocation. Он тестировал binary X9/H33, L13/H33 и three-level L13/M17/H33/X9/M17/H33 с calibration frequency, calibration causal head weights, row-local encoding gain и calibration-Gram metric gain. Все варианты проиграли uniform PVQ17 при exact conservative byte accounting:

- лучший valid близкий вариант `{best_adaptive.get('config', 'binary_x9_h33') if best_adaptive else 'none'} + {best_adaptive['selector'] if best_adaptive else 'none'}`: output mean **{float(best_adaptive['validation_output_mean']):.6f}** против uniform **{float(pvq['validation_output_mean']):.6f}**, unseen **{float(best_adaptive['validation_majority_unseen_output_mean']):.6f}** против **{float(pvq['validation_majority_unseen_output_mean']):.6f}**;
- лучший binary `L13/H33` selector `{best_binary_l13['selector'] if best_binary_l13 else 'none'}`: **{float(best_binary_l13['validation_output_mean']):.6f}** output mean, всё ещё хуже uniform;
- лучший binary X9/H33 selector `{best_binary_x9['selector'] if best_binary_x9 else 'none'}`: **{float(best_binary_x9['validation_output_mean']):.6f}** output mean;
- frequency-only и own-error selectors заметно хуже и вредят unseen rows; Gram-metric gain иногда немного улучшает causal allocation, но не меняет ordering против uniform.

Следовательно adaptive allocation **не показал реального выигрыша относительно uniform baseline** и не должен тратить GPU.

## Финальное решение

1. Передать Agent1/Agent4 **uniform PVQ17** как лучший compact candidate и **scalar_lloyd2_rms** как quality control.
2. Не объявлять GO: PVQ17 downstream KLD/PPL **не измерены**, а его intermediate local gate провален; ближайший Scalar1 surrogate имеет controlled mean-domain/worst-domain KLD **0.099275/0.196873** хуже gates0.03/0.05. Scalar2 over budget и тоже не имеет controlled multi-domain KLD.
3. Приоритет GPU — измерить high-rate quality curve (Q8/IQ4/Q4/scalar4/scalar3/scalar2/H33), а не множество failed codecs.
4. Не повторять e16 adapter: новых информативных student hidden/logit данных нет, а старый результат был только1.42% local improvement.
5. Если quality-first модель требует >2.7GB PLE, это надо решать как explicit cross-component budget tradeoff с Agent1/Agent2, а не скрывать в PLE accounting.

Основные машинные данные: `PLE_QUALITY_CURVE.csv`, `PLE_PARETO.csv`, `LOSSLESS_COMPRESSION_AUDIT.csv`, `LOOKUP_BENCHMARK.csv`, `PLE_CANDIDATE.json`, `GPU_TASKS.json`.
"""
    (RESEARCH / "DECISION.md").write_text(decision, encoding="utf-8")

    handoff = f"""# Phase 12 — HANDOFF for Agent1/Agent4

## Один лучший compact candidate

`uniform_pvq17_m17`:

- exact direct projection: **2,721,198,080 bytes**;
- complete projection with RC1 non-PLE components: **9,945,829,712 bytes**;
- bounded production artifact: `research/phase11/working_model_rc1/PLE_RC1_BOUNDED_SPARSE.bin`, SHA256 `{artifact_hashes['phase11_bounded_sparse_bin']}`;
- exact test vectors: `research/phase11/working_model_rc1/PLE_RC1_TEST_VECTORS.npz`, SHA256 `{artifact_hashes['phase11_test_vectors_npz']}`;
- decoder: `experiments/phase11/working_model_rc1/ple_rc1_format.py`;
- streaming builder/encoder: `experiments/phase11/working_model_rc1/streaming_builder.py`, `streaming_encoder.py`;
- controlled downstream KLD/PPL для PVQ17: **NOT_MEASURED**;
- nearest measured Scalar1 surrogate control: mean-domain/worst-domain KLD **0.099275/0.196873** (ALL-token micro mean **0.081655**) — quality fail, но это не PVQ17 measurement;

## Один control

`scalar_lloyd2_rms`:

- exact direct projection: **5,440,196,608 bytes**;
- complete projection: **12,664,828,240 bytes**, over budget by **2,664,828,240 bytes**;
- validation output mean **0.225580**;
- measured narrow WikiText validation/heldout PPL **4.5161/7.5805** vs BF16 **4.4655/7.4901**;
- controlled multi-domain KLD **NOT_MEASURED**;
- exact control vectors: `SCALAR2_CONTROL_TEST_VECTORS.npz`, SHA256 `{artifact_hashes['scalar2_control_test_vectors_npz']}`;
- diagnostic CPU decoder/encoder: `experiments/phase12/ple_quality/ple_codecs.py`; production packer not built because this control is physically over budget.

## GPU priority

См. `GPU_TASKS.json`. Сначала high-rate quality curve, затем compact-vs-control. Не тратить GPU на adaptive rows: локально не побеждает uniform PVQ17.

## Integration warning

Bounded sparse artifact не является full production table. Full build должен идти через streaming encoder/builder из canonical BF16 rows и после этого не обращаться к teacher/original PLE. PLENC1 использовать только с Agent1-compatible loader; иначе standard GGUF форматы предпочтительнее, но они слишком велики.
"""
    (RESEARCH / "HANDOFF.md").write_text(handoff, encoding="utf-8")

    reproduce = """# Phase 12 — REPRODUCE

CPU-only reproduction from the repository root:

```bash
export PYTHONPATH=experiments/phase12/ple_quality:experiments/phase11/working_model_rc1:experiments/phase10/value_metric_ple:experiments/phase9/context_gated_ple:experiments/phase8/ple_deployment:experiments
python3 experiments/phase12/ple_quality/build_quality_curve.py
python3 experiments/phase12/ple_quality/lossless_compression_audit.py
python3 experiments/phase12/ple_quality/random_rows_lossless_audit.py
python3 experiments/phase12/ple_quality/lookup_benchmark.py
python3 experiments/phase12/ple_quality/adaptive_row_screen.py
python3 experiments/phase12/ple_quality/adaptive_multilevel_screen.py
python3 experiments/phase12/ple_quality/build_control_test_vectors.py
python3 experiments/phase12/ple_quality/write_phase12_outputs.py
python3 experiments/phase12/ple_quality/validate_phase12_results.py
```

Large uncommitted input prerequisites for full regeneration:

- `data/phase5/ple_compensation/teacher_activations_s256_all.npz` (411,733,234 bytes in this run, SHA256 `4e5d3277d899517ee84628c425c62c747c1dd6d2a6b7ac689cbee8d4cc72a9d8`), produced by the Phase5 teacher-cache workflow;
- `data/phase6_random_rows.npz` (4,325,874 bytes in this run, SHA256 `f9eead65de9f75a1b2bb166b91f5e5a80be736fc51c92ec5b0a70fc974069b68`), produced by `experiments/phase6/ple_sensitive_coding/fetch_random_rows.py`.

They are intentionally not committed because of size/generated-artifact policy. The committed-artifact validator and tests do not require regenerating them; full numerical regeneration does.

Notes:

- GPU was not used in this phase.
- Full original BF16 PLE is absent on this VM; full-table byte totals are exact layout projections, not claims of existing full files.
- The bounded frequency-selected teacher rows are real model rows, but lossless-compression ratios can be optimistically biased; therefore `random_rows_lossless_audit.py` is the representative check.
- Validation usage statistics were not used to fit selectors, quotas, thresholds or codebooks in Phase12. Row-local encoding error is used only as encoder-side information about that row's own original values.
- `input_evidence/PR40_QUALITY_MATRIX.csv` is copied evidence from the parallel Phase11 working-model branch; it is not newly reproduced GPU measurement in this CPU phase.
"""
    (RESEARCH / "REPRODUCE.md").write_text(reproduce, encoding="utf-8")
    print(json.dumps({"event": "phase12_outputs_written", "path": str(RESEARCH)}, sort_keys=True))


if __name__ == "__main__":
    main()
