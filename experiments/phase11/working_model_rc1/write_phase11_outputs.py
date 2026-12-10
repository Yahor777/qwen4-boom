#!/usr/bin/env python3
"""Aggregate Phase11 measurements into committed research deliverables."""
from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase11_common import OUT, RESEARCH, json_dump, sha256_file  # noqa: E402
from ple_rc1_format import CONFIG_BY_NAME  # noqa: E402
from streaming_builder import direct_layout  # noqa: E402
from build_adaptive_candidates import build_assignments  # noqa: E402

PR38_BASE_TOTAL = 9_944_700_816
PR38_BASE17_FIXEDROW = 2_720_069_184
TEN_GB = 10_000_000_000
AGENT1_CONTRACT = {
    "schema_version": "qwen4-boom.rc1-contract.v1",
    "pr": 41,
    "branch": "devin/phase11-runtime-integration",
    "inspected_revision": "10a8e64cff9f71e986bcfd668f7fae87e850e713",
    "path": "research/phase11/working_model_rc1/RC1_CONTRACT.json",
    "git_blob": "7e092363a91c4d25e2d0bdbe168785e0e0b5c766",
    "sha256": "8ab3c1b9bc5f29bc48f61fad5be006ae4c32053325d6447bd1037701fff9fec5",
}


def read_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open(encoding="utf-8")))


def metric_row(rows: list[dict], candidate: str, split: str = "validation", domain: str = "all", stratum: str = "all", metric: str = "output_rel") -> dict:
    hits = [r for r in rows if r["candidate"] == candidate and r["split"] == split and r["domain"] == domain and r["stratum"] == stratum and r["metric"] == metric]
    if len(hits) != 1:
        raise KeyError((candidate, split, domain, stratum, metric, len(hits)))
    return hits[0]


def nums(r: dict) -> dict:
    return {k: float(r[k]) for k in ("mean", "p90", "p99", "max")}


def copy_artifacts() -> dict[str, str]:
    RESEARCH.mkdir(parents=True, exist_ok=True)
    copies = [
        "HEAD_CAUSAL.csv",
        "HEAD_CAUSAL_SUMMARY.json",
        "PLE_PARETO.csv",
        "ADAPTIVE_LAYOUTS.json",
        "ADAPTER_RESULTS.csv",
        "ADAPTER_AUDIT.json",
        "PLE_RC1_BOUNDED_SPARSE.bin",
        "PLE_RC1_BOUNDED_SPARSE.sha256.json",
        "PLE_RC1_TEST_VECTORS.npz",
        "PLE_RC1_CODEBOOKS_BF16.npz",
        "PLE_RC1_PACK_AUDIT.json",
        "FUNCTIONAL_ADAPTER_BF16.npz",
        "PVQ_ENCODING_GRAM_BLOCKS.npz",
        "STREAMING_ENCODER_BENCH.json",
        "EXTRA_PVQ_METRICS.csv",
        "EXTRA_PVQ_AUDIT.json",
    ]
    hashes = {}
    for name in copies:
        src = OUT / name
        if not src.exists():
            raise FileNotFoundError(src)
        dst = RESEARCH / name
        shutil.copyfile(src, dst)
        hashes[name] = sha256_file(dst)
    return hashes


def main() -> None:
    artifact_hashes = copy_artifacts()
    pareto = read_csv(OUT / "PLE_PARETO.csv")
    adapters = read_csv(OUT / "ADAPTER_RESULTS.csv")
    causal = read_csv(OUT / "HEAD_CAUSAL.csv")
    causal_summary = json.loads((OUT / "HEAD_CAUSAL_SUMMARY.json").read_text())
    encoder_bench = json.loads((OUT / "STREAMING_ENCODER_BENCH.json").read_text())
    ranking = causal_summary["calibration_head_importance_ranking"]
    assignments = build_assignments(ranking)

    layout_entries = {}
    for name in ("uniform_pvq17", "causal_small13_p8", "causal_eq17", "uniform_pvq13"):
        ids = [CONFIG_BY_NAME[c][0] for c in assignments[name]]
        lay = direct_layout(ids)
        exact = 4096 + lay["metadata_len"] + lay["payload_len"]
        layout_entries[name] = {
            "head_config_ids": ids,
            "assignment": assignments[name],
            "header_bytes": 4096,
            "metadata_bytes_including_alignment": lay["metadata_len"],
            "payload_bytes_including_alignment": lay["payload_len"],
            "total_bytes_exact_logical_direct_layout": exact,
            "total_decimal_gb": exact / 1e9,
            "file_exists_on_this_vm": False,
            "evidence": "ANALYTICAL exact deterministic layout; full encoded row stream unavailable on this VM",
        }

    uniform_val = nums(metric_row(pareto, "uniform_pvq17"))
    uniform_unseen = nums(metric_row(pareto, "uniform_pvq17", stratum="majority_unseen"))
    small_val = nums(metric_row(pareto, "causal_small13_p8"))
    small_unseen = nums(metric_row(pareto, "causal_small13_p8", stratum="majority_unseen"))
    causal_eq = nums(metric_row(pareto, "causal_eq17"))
    reverse_eq = nums(metric_row(pareto, "reverse_causal_eq17"))
    uniform13 = nums(metric_row(pareto, "uniform_pvq13"))
    reverse_small = nums(metric_row(pareto, "reverse_causal_small13"))
    h33_row = metric_row(pareto, "diagnostic_uniform_h33_overbudget")
    h33 = nums(h33_row)
    c17 = nums(metric_row(pareto, "uniform_control_c17"))

    def worst_domain(candidate: str) -> tuple[str, float]:
        rs = [r for r in pareto if r["candidate"] == candidate and r["split"] == "validation" and r["stratum"] == "all" and r["metric"] == "output_rel" and r["domain"] != "all"]
        r = max(rs, key=lambda x: float(x["mean"]))
        return r["domain"], float(r["mean"])

    def adapter_row(candidate: str, adapter: str, stratum: str = "all") -> dict:
        hits = [r for r in adapters if r["candidate"] == candidate and r["adapter"] == adapter and r["split"] == "validation" and r["domain"] == "all" and r["stratum"] == stratum]
        if len(hits) != 1:
            raise KeyError((candidate, adapter, stratum))
        return hits[0]

    ae16 = adapter_row("uniform_pvq17", "e16")
    ae16u = adapter_row("uniform_pvq17", "e16", "majority_unseen")
    asmall = adapter_row("causal_small13_p8", "e16")
    anl = adapter_row("uniform_pvq17", "e16_h8_xcur_nl")
    anlu = adapter_row("uniform_pvq17", "e16_h8_xcur_nl", "majority_unseen")

    direct_uniform = layout_entries["uniform_pvq17"]["total_bytes_exact_logical_direct_layout"]
    direct_small = layout_entries["causal_small13_p8"]["total_bytes_exact_logical_direct_layout"]
    global_uniform = PR38_BASE_TOTAL - PR38_BASE17_FIXEDROW + direct_uniform
    global_small = PR38_BASE_TOTAL - PR38_BASE17_FIXEDROW + direct_small

    ledger = {
        "ledger_basis": "decimal bytes; row payloads, codebooks, scales, fixed header, per-head metadata, 4096-byte section alignment/padding and collision semantics accounted; no unavailable memory counted as free",
        "rc1_contract_reference": AGENT1_CONTRACT,
        "budget_baseline": {
            "configuration": "base17_fixedrow_minimal_qmoe_experts_bf16_gguf_dflash2",
            "source": "Agent1 RC1_CONTRACT physical_byte_budget; numerically identical to PR38 GLOBAL_BUDGET.json constants",
            "total_bytes": PR38_BASE_TOTAL,
            "base17_fixedrow_minimal_ple_bytes": PR38_BASE17_FIXEDROW,
            "quality_status": "NOT_QUALITY_APPROVED",
        },
        "direct_layouts": layout_entries,
        "bounded_sparse_packed_artifact": {
            "file": "PLE_RC1_BOUNDED_SPARSE.bin",
            "exists": True,
            "bytes": (RESEARCH / "PLE_RC1_BOUNDED_SPARSE.bin").stat().st_size,
            "sha256": artifact_hashes["PLE_RC1_BOUNDED_SPARSE.bin"],
            "rows": 43024,
            "coverage": "bounded teacher unique row-head entries only; not a production-complete table",
        },
        "complete_model_projection_with_rc1_contract_components": {
            "uniform_pvq17_direct": {
                "total_bytes": global_uniform,
                "margin_to_10gb_bytes": TEN_GB - global_uniform,
                "fits_decimal_10gb": global_uniform <= TEN_GB,
                "quality_status": "NOT_QUALITY_APPROVED",
                "evidence": "ANALYTICAL substitution of exact Phase11 direct PLE layout into Agent1 RC1 contract budget; no end-to-end quality claim",
            },
            "causal_small13_p8_direct": {
                "total_bytes": global_small,
                "margin_to_10gb_bytes": TEN_GB - global_small,
                "fits_decimal_10gb": global_small <= TEN_GB,
                "quality_status": "NOT_QUALITY_APPROVED",
                "evidence": "ANALYTICAL substitution of exact Phase11 direct PLE layout into Agent1 RC1 contract budget; no end-to-end quality claim",
            },
        },
        "diagnostic_adapter_accounting_if_deployed": {
            "parameter_bytes": int(float(ae16["adapter_param_bytes"])),
            "approx_macs_per_token": int(float(ae16["adapter_macs_per_token_approx"])),
            "reason_not_in_candidate": "small local gain only; downstream KLD/generation unmeasured and prior frozen compensation worsened downstream KLD",
            "complete_model_projection_bytes_if_added": global_uniform + int(float(ae16["adapter_param_bytes"])),
            "margin_to_10gb_bytes_if_added": TEN_GB - (global_uniform + int(float(ae16["adapter_param_bytes"])))
        },
    }
    json_dump(RESEARCH / "PHYSICAL_BYTE_LEDGER.json", ledger)

    candidate = {
        "candidate_id": "uniform_pvq17_direct_pvqc1",
        "status": "ENGINEERING_FORMAT_GO__QUALITY_NO_GO",
        "quality_approved": False,
        "production_inference_ready": False,
        "blocking_reasons": [
            "local validation output error remains 0.373953 mean / 0.398287 majority-unseen, far above near-exact functional requirement implied by PR37 oracle curve",
            "only a bounded sparse row slice is packed on this VM; full production direct file requires streaming encoded rows from the original PLE on a machine that has it",
            "downstream logits/KLD/router drift/real generation are not measured here",
        ],
        "selected_representation": "uniform PVQ block8 K256, 17 bytes/row plus exact metadata/alignment",
        "head_config_ids": layout_entries["uniform_pvq17"]["head_config_ids"],
        "validation_output": uniform_val,
        "validation_majority_unseen_output": uniform_unseen,
        "validation_worst_domain": {"domain": worst_domain("uniform_pvq17")[0], "output_mean": worst_domain("uniform_pvq17")[1]},
        "direct_layout_bytes": direct_uniform,
        "complete_model_projection_bytes_using_rc1_contract": global_uniform,
        "packed_bounded_artifact": ledger["bounded_sparse_packed_artifact"],
        "test_vectors": {"file": "PLE_RC1_TEST_VECTORS.npz", "sha256": artifact_hashes["PLE_RC1_TEST_VECTORS.npz"], "rows": 128},
        "codebooks": {"file": "PLE_RC1_CODEBOOKS_BF16.npz", "sha256": artifact_hashes["PLE_RC1_CODEBOOKS_BF16.npz"]},
        "codebook_artifact": "research/phase11/working_model_rc1/PLE_RC1_CODEBOOKS_BF16.npz",
        "encoding_gram_artifact": "research/phase11/working_model_rc1/PVQ_ENCODING_GRAM_BLOCKS.npz",
        "diagnostic_functional_adapter_not_approved": {
            "selected_by_calibration_cv": "uniform_pvq17/e16",
            "parameter_bytes": int(float(ae16["adapter_param_bytes"])),
            "approx_macs_per_token": int(float(ae16["adapter_macs_per_token_approx"])),
            "validation_all_base": float(ae16["base_output_mean"]),
            "validation_all_corrected": float(ae16["corrected_output_mean"]),
            "validation_unseen_base": float(ae16u["base_output_mean"]),
            "validation_unseen_corrected": float(ae16u["corrected_output_mean"]),
            "validation_all_relative_reduction": float(ae16["relative_reduction"]),
            "validation_unseen_relative_reduction": float(ae16u["relative_reduction"]),
        },
        "random_access_api": "decode_ple_rows(container, row_indices) in experiments/phase11/working_model_rc1/ple_rc1_format.py; direct layout is memory-mapped O(1) row access",
        "rc1_contract_reference": AGENT1_CONTRACT,
        "evidence": "MEASURED bounded local functional metrics and packed decode; ANALYTICAL full-size byte layout; NOT MEASURED downstream quality",
    }
    json_dump(RESEARCH / "PLE_CANDIDATE.json", candidate)

    source_files = [
        "analyze_head_causal.py",
        "train_extra_pvq_configs.py",
        "build_adaptive_candidates.py",
        "functional_adapter_screen.py",
        "ple_rc1_format.py",
        "pack_bounded_candidate.py",
        "streaming_encoder.py",
        "benchmark_streaming_encoder.py",
        "streaming_builder.py",
        "write_phase11_outputs.py",
        "validate_phase11_results.py",
    ]
    source_hashes = {"artifacts": artifact_hashes, "sources": {}}
    for name in source_files:
        p = Path(__file__).resolve().parent / name
        if p.exists():
            source_hashes["sources"][name] = sha256_file(p)
    json_dump(RESEARCH / "SOURCE_HASHES.json", source_hashes)

    rc1_status = {
        "status": "FOUND_AND_USED__QUALITY_BLOCKED",
        "detail": "Формальный RC1_CONTRACT Agent1 найден в PR41 и использован как источник tensor/budget/loader constraints. PR38 ledger больше не substitute: его constants numerically совпадают с physical_byte_budget контракта.",
        "contract": AGENT1_CONTRACT,
        "compatibility": {
            "little_endian": True,
            "section_alignment_bytes": 4096,
            "random_access_required": True,
            "batch_lookup_reference_api": "decode_ple_rows(container, row_indices)",
            "contract_pvq_conformance_vectors_sha256": "9260006903893493838c909a8c158b1deb279170d6cbc1992572c35fab590088",
            "contract_pvq_conformance": "MEASURED independent decode: 128/128 rows bit-exact against Phase10/Agent1 contract PVQ vectors",
            "forbidden_full_decompression": "not used by direct decoder; rows are decoded individually from mmap/container bytes",
        },
        "remaining_integration_gaps": [
            "full direct production PLE file is absent on this VM",
            "Agent1 bundle-level open_bundle/read_tensor_slice adapter is not implemented in this Agent3 branch",
            "quality remains NOT_APPROVED regardless of byte feasibility",
        ],
    }
    json_dump(RESEARCH / "RC1_CONTRACT_STATUS.json", rc1_status)

    fmt = f"""# PLE-RC1 format specification

## Статус

Формат реализован и проверен на bounded sparse artifact. Полный direct production файл на этой VM **не существует**: отсутствует полная исходная PLE/encoded row stream. Размер direct layout ниже — точный logical size воспроизводимого формата, а не claim о существующем файле.

## Общие правила

- endianness: little-endian;
- integer row ids: canonical global PLE row id `0..160003085`;
- trailing rows `160003086..160003583` unaddressed и не кодируются;
- row width: 128 BF16 values;
- heads: 16, bigram `0..7`, trigram `8..15`;
- token hashing: exact Phase8 `ple_rows_for_tokens`, uint64 wrapping multipliers `[23703573157769,20109073645365,8052911324071]`, EOS/cut token `248044`;
- collision semantics: row id является канонической post-hash identity исходной PLE. Дополнительного collision resolution в compressed format нет; duplicate row id во входном sparse/direct stream отклоняется ошибкой, overwrite запрещён;
- BF16 storage: верхние 16 бит IEEE754 float32 (`uint16`). Decode: `(uint16 << 16).view(float32)`;
- decoded row: `BF16_round(float32(scale) * float32(shape))`, где multiplication выполняется в float32 и результат округляется в BF16.

## Fixed header

Первые 4096 bytes:

| offset | type | meaning |
|---:|---|---|
| 0 | 8 bytes | magic `PLERC1\\0\\0` |
| 8 | u32 | version = 1 |
| 12 | u32 | header bytes = 4096 |
| 16 | u64 | valid row end = 160003086 |
| 24 | u64 | metadata offset |
| 32 | u64 | directory offset for sparse, 0 for direct |
| 40 | u64 | payload offset |
| 48 | u64 | logical file size |
| 56 | u64 | manifest JSON length |
| 64..127 | zero | reserved |
| 128..4095 | ASCII JSON manifest + zero padding | deterministic sorted-key compact JSON |

## Payload configs

| id | name | block | K | index bits | encoded index bytes | scale byte | payload bytes/row |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `pvq_b8_k256_exact_fullgram` / M17 | 8 | 256 | 8 | 16 | 1 | 17 |
| 2 | `pvq_b4_k256_exact_fullgram` / H33 | 4 | 256 | 8 | 32 | 1 | 33 |
| 3 | `pvq_b8_k64_exact_fullgram` / L13 | 8 | 64 | 6 | 12 | 1 | 13 |
| 4 | `pvq_b8_k16_exact_fullgram` / X9 | 8 | 16 | 4 | 8 | 1 | 9 |
| 5 | `pvq_b4_k16_exact_fullgram` / C17 | 4 | 16 | 4 | 16 | 1 | 17 |

Bit packing for 4/6-bit indices is little-endian bit order: coefficient/block index order, low bit of each integer first. The final byte is the row scale codebook index.

## Metadata region

Metadata starts at byte4096. Each head metadata block is 4096-byte aligned for Agent1 RC1 bundle-section compatibility and stores:

1. 256 BF16 scale entries =512 bytes;
2. shape codebook as BF16 bits in fixed order `(block, codeword, coordinate)`.

## Sparse bounded container

Sparse format is for the real committed bounded artifact. Directory entries are sorted by row id, fixed16 bytes:

```
u32 row_id
u64 payload_offset_within_payload_region
u8  payload_len
3 zero padding bytes
```

Lookup is binary search. Missing row id raises `KeyError`; this artifact covers only bounded teacher rows and must not be used as a complete production table.

Measured artifact: `PLE_RC1_BOUNDED_SPARSE.bin`, 43,024 rows, **{(RESEARCH / 'PLE_RC1_BOUNDED_SPARSE.bin').stat().st_size:,} bytes**, SHA256 `{artifact_hashes['PLE_RC1_BOUNDED_SPARSE.bin']}`. Independent decode mismatches: **0**.

## Direct production layout

Direct format stores fixed-size rows by head segment:

```
payload_position = payload_offset + payload_offsets[head] + local_row * payload_bytes_per_row
```

Segments and metadata blocks are 4096-byte aligned. Direct lookup is O(1), memory-mappable and does not require teacher data or original PLE after packing. Reference batch API: `decode_ple_rows(container, row_indices)`.

Exact logical sizes:

| layout | direct bytes | decimal GB |
|---|---:|---:|
| uniform M17/PVQ17 | {layout_entries['uniform_pvq17']['total_bytes_exact_logical_direct_layout']:,} | {layout_entries['uniform_pvq17']['total_decimal_gb']:.9f} |
| causal small13 p8 | {layout_entries['causal_small13_p8']['total_bytes_exact_logical_direct_layout']:,} | {layout_entries['causal_small13_p8']['total_decimal_gb']:.9f} |
| causal eq17 | {layout_entries['causal_eq17']['total_bytes_exact_logical_direct_layout']:,} | {layout_entries['causal_eq17']['total_decimal_gb']:.9f} |

`streaming_encoder.py` consumes canonical row-major raw BF16 PLE once and emits PLENC1 rows. Exactness on 1024 real bounded head0 rows: assignment/scale mismatches **0**; measured best rate **{encoder_bench["best_rows_per_second"]:.1f} rows/s**. Linear full-table projection is **{encoder_bench["projected_full_valid_rows_hours_at_best_rate"]:.2f} hours** on this VM class, marked ANALYTICAL rather than measured full-table time. `streaming_builder.py` consumes `PLENC1` encoded-row streams, rejects duplicates/truncation/trailing bytes, supports `require_complete=True`, and memory-streams rows without materializing the full table in RAM. Builder was smoke-tested on a partial direct file; complete production build is BLOCKED by absence of the full raw/encoded rows on this VM.
"""
    (RESEARCH / "FORMAT_SPEC.md").write_text(fmt, encoding="utf-8")

    decision = f"""# Phase11 — DECISION: working model RC1 / PLE functional compression

## Вердикт

**ENGINEERING FORMAT GO для bounded packed component; QUALITY NO-GO для RC1 candidate; end-to-end quality INCONCLUSIVE/BLOCKED.**

Лучший кандидат в бюджете около2.72GB — `uniform_pvq17`, не adaptive mixed-rate. Его measured validation output error: mean **{uniform_val['mean']:.6f}**, majority-unseen **{uniform_unseen['mean']:.6f}**, worst-domain Russian **{worst_domain('uniform_pvq17')[1]:.6f}**, max **{uniform_val['max']:.6f}**. Это далеко от near-complete Value residual removal, которое PR37 oracle curve показывает необходимым для quality gates. Поэтому кандидат нельзя передавать как quality-approved compressed model.

При этом deterministic format/decoder/artifact реально работают на bounded slice: 43,024 row-head entries, independent decode mismatches **0**, exact test vectors exported. Это действующий компонент формата, но не полная production memory и не доказательство качества модели.

## Что измерено causal analysis

Все 16 heads измерены exact bounded forward replacement, включая bigram/trigram groups, key/value/gate/convolution components и все120 pairwise interactions. Bigram heads важнее trigram в mean-ablation: validation group output effect **0.626105 vs 0.408473**. Но это не frequency-only proxy: использован exact causal operator; всё же importance коррелирует с magnitude/usage и не должно интерпретироваться как независимое доказательство частотной неважности.

Компонентные ablations требуют осторожной интерпретации:

- `value_zero`: output rel **1.0** by construction;
- `key_zero`: **12.201895**;
- `gate_constant_half`: также **12.201895**, потому что zero key после clamp/signed sqrt практически совпадает с constant positive gate около0.5; это не независимое доказательство эквивалентности key и gate;
- `conv_none`: **0.817992**, поэтому convolution contribution существенен и не может отбрасываться.

Pairwise interactions ненулевые, но малые относительно joint ablation: максимальный validation mean interaction около **0.0136** для пар с head0 при joint output около0.265. Полная таблица — `HEAD_CAUSAL.csv`.

## Adaptive mixed-rate результат

Causal ordering информативен, но не делает equal-2.72GB allocation лучше uniform:

| candidate | exact/logical layout | validation mean | majority-unseen | вывод |
|---|---:|---:|---:|---|
| uniform PVQ17 | {layout_entries['uniform_pvq17']['total_bytes_exact_logical_direct_layout']:,} B | **{uniform_val['mean']:.6f}** | **{uniform_unseen['mean']:.6f}** | лучший в бюджете |
| causal eq17 h2 | {layout_entries['causal_eq17']['total_bytes_exact_logical_direct_layout']:,} B | {causal_eq['mean']:.6f} | — | хуже uniform на1.70% |
| reverse causal eq17 | — | {reverse_eq['mean']:.6f} | — | сильно хуже, causal ordering не случаен |
| uniform control C17 | — | {c17['mean']:.6f} | — | хуже PVQ17 |
| causal small13 p8 | {layout_entries['causal_small13_p8']['total_bytes_exact_logical_direct_layout']:,} B | {small_val['mean']:.6f} | {small_unseen['mean']:.6f} | лучший small13, но не quality candidate |
| uniform PVQ13 | {layout_entries['uniform_pvq13']['total_bytes_exact_logical_direct_layout']:,} B | {uniform13['mean']:.6f} | — | хуже causal small13 p8 |
| reverse small13 | — | {reverse_small['mean']:.6f} | — | хуже uniform small13 |
| uniform H33 diagnostic | {int(float(h33_row['total_bytes'])):,} B exact direct | {h33['mean']:.6f} | — | вне бюджета и всё равно ошибка20% |

Интерпретация: upgrade M17→H33 уменьшает calibration value error примерно на0.198 за +16 bytes/row, а downgrade M17→L13 увеличивает error примерно на0.158 всего за −4 bytes/row. Для компенсации такой асимметрии importance ratio должен быть намного больше наблюдаемого bigram/trigram ratio (~1.35). Поэтому uniform PVQ17 побеждает при равных bytes. В small13 режиме upgrade/downgrade symmetric 4 bytes, и causal allocation действительно улучшает uniform13: **{uniform13['mean']:.6f} → {small_val['mean']:.6f}** mean и unseen до **{small_unseen['mean']:.6f}**, но абсолютная ошибка остаётся неприемлемо высокой.

## Functional adapter screen

Реализован bounded контекстно-зависимый ridge adapter с deterministic hidden/embedding projections и token-context features. Model selection и ridge lambda выбирались только calibration leave-one-domain-out CV. Лучший calibration-CV variant `uniform_pvq17/e16` имеет **278,660 parameter bytes** и около **172,032 MAC/token** по approx accounting.

Линейный контекстный вариант даёт только малое local улучшение: validation mean **{float(ae16['base_output_mean']):.6f} → {float(ae16['corrected_output_mean']):.6f}** (**{100*float(ae16['relative_reduction']):.2f}%**), majority-unseen **{float(ae16u['base_output_mean']):.6f} → {float(ae16u['corrected_output_mean']):.6f}** (**{100*float(ae16u['relative_reduction']):.2f}%**). Для `causal_small13_p8/e16`: validation **{float(asmall['base_output_mean']):.6f} → {float(asmall['corrected_output_mean']):.6f}**. Все семь доменов улучшаются незначительно, но этого совершенно недостаточно для near-exact target. Более богатый nonlinear current-token interaction variant overfits: uniform validation mean **{float(anl['base_output_mean']):.6f} → {float(anl['corrected_output_mean']):.6f}** и unseen **{float(anlu['base_output_mean']):.6f} → {float(anlu['corrected_output_mean']):.6f}** ухудшаются при **1,917,460** parameter bytes.

Adapter не включён в candidate: gain слишком мал, downstream logits/KLD/generation не измерены, а PR27 уже показал, что local rank16 correction может ухудшать downstream KLD. Совместная адаптация с MoE/backbone не выполнена: full backbone/MoE и controlled downstream objective отсутствуют на CPU VM. Это точный blocker, а не скрытое улучшение.

## Byte budget

Использован формальный `RC1_CONTRACT` Agent1 из [PR #41](https://github.com/Yahor777/qwen4-boom/pull/41), pinned SHA256 `{AGENT1_CONTRACT['sha256']}`. Его configuration `base17_fixedrow_minimal_qmoe_experts_bf16_gguf_dflash2` имеет total **9,944,700,816 bytes** и numerically совпадает с ранее использованным PR38 ledger; replacing its base17 PLE bytes **2,720,069,184** with exact Phase11 direct layout.

- uniform PVQ17 direct PLE: **{direct_uniform:,} bytes**; complete projection **{global_uniform:,} bytes**, margin **{TEN_GB-global_uniform:,}**;
- causal small13 p8 direct PLE: **{direct_small:,} bytes**; complete projection **{global_small:,} bytes**, margin **{TEN_GB-global_small:,}**.

Оба fit decimal10GB analytically, но оба **NOT_QUALITY_APPROVED**. Full direct file не существует на этой VM; существует только bounded sparse artifact плюс streaming builder.

## Внешняя Agent4/RC1 граница доказательства

Agent1 contract фиксирует measured parallel PR40 surrogate: compressed-PLE-only mean KLD **0.081654718**, compressed-MoE-only **0.063303020**, joint **0.118875629**, worst-domain joint **0.289450966** против gates **0.03/0.05**. Это **не измерение exact uniform PVQ17 candidate из этого PR** и не может заменить его controlled evaluation. Но это независимое подтверждение, что byte feasibility без quality-passed components недостаточна и что joint interaction может ухудшать, а не спасать compressed components.

## Практический вывод

1. PVQ17 — лучший measured local candidate в бюджете, но quality NO-GO.
2. Adaptive causal allocation полезен только в smaller-rate regime; при 2.72GB он проигрывает uniform.
3. Functional adapter даёт лишь 1–3% local improvement; nonlinear interaction overfits, downstream risk не оправдан, поэтому adapter не одобрен.
4. H33 за5.28GB всё ещё имеет output mean около0.203, поэтому простое увеличение scalar/PVQ rate вряд ли достигнет near-exact quality в пределах бюджета.
5. Streaming encoding exactness подтверждена на1024 real rows (mismatches0). Measured best throughput {encoder_bench["best_rows_per_second"]:.1f} rows/s; linear projection full-table encode около{encoder_bench["projected_full_valid_rows_hours_at_best_rate"]:.2f}ч на этом CPU VM, но full raw PLE отсутствует, поэтому production build не выполнен.
6. Следующий полезный шаг — не ещё один local tweak, а controlled Agent4 falsification лучшего candidate/baseline и/или принципиально другая representation с byte-exact downstream objective.
"""
    (RESEARCH / "DECISION.md").write_text(decision, encoding="utf-8")

    handoff = f"""# HANDOFF для Agent1 и Agent4

## Candidate и baseline

**Best local candidate:** `uniform_pvq17_direct_pvqc1` из `PLE_CANDIDATE.json`.
**Baseline для сравнения:** optimized Scalar1/B2 из Phase10 и equal-byte random/control rows из `PLE_PARETO.csv`; не заменять baseline адаптивным small13.

Candidate не quality-approved. Передавать его Agent1/4 только как лучший engineering/local candidate для falsification.

## Artifacts

- bounded packed artifact: `PLE_RC1_BOUNDED_SPARSE.bin`, SHA256 `{artifact_hashes['PLE_RC1_BOUNDED_SPARSE.bin']}`;
- exact test vectors: `PLE_RC1_TEST_VECTORS.npz`, SHA256 `{artifact_hashes['PLE_RC1_TEST_VECTORS.npz']}`;
- BF16 codebooks: `PLE_RC1_CODEBOOKS_BF16.npz`, SHA256 `{artifact_hashes['PLE_RC1_CODEBOOKS_BF16.npz']}`;
- format spec: `FORMAT_SPEC.md`;
- encoder: `experiments/phase11/working_model_rc1/streaming_encoder.py`;
- builder: `experiments/phase11/working_model_rc1/streaming_builder.py`;
- decoder/reference: `experiments/phase11/working_model_rc1/ple_rc1_format.py`;
- source/artifact hashes: `SOURCE_HASHES.json`.

## Agent1 integration

Использован formal `RC1_CONTRACT` Agent1 из [PR #41](https://github.com/Yahor777/qwen4-boom/pull/41), pinned SHA256 `{AGENT1_CONTRACT['sha256']}`. PLE-RC1 layout соответствует его little-endian/random-access constraints и использует 4096-byte section alignment. Reference batch row API — `decode_ple_rows(container, row_indices)`; direct decoder O(1), BF16 bit-exact, memory-mappable и не выполняет forbidden full decompression. Оставшийся integration gap: bundle-level `open_bundle/read_tensor_slice` adapter находится в стороне Agent1, а sparse artifact не является complete production table.

## Agent4 falsification protocol

1. Проверить `PLE_RC1_TEST_VECTORS.npz` независимым decoder до model evaluation; row ids/payload/decoded BF16 bits должны совпасть exactly. Дополнительно проверены Agent1/Phase10 PVQ conformance vectors SHA256 `9260006903893493838c909a8c158b1deb279170d6cbc1992572c35fab590088`: 128/128 rows bit-exact.
2. Один раз streaming-encode canonical raw BF16 PLE через `streaming_encoder.py` в PLENC1, затем собрать full direct artifact через `streaming_builder.py`. После сборки inference не должен обращаться к original PLE/teacher. Не подменять этот candidate результатами PR40: PR40 measured parallel surrogate failed gates, но не является evaluation exact uniform PVQ17 artifact из этого handoff.
3. Сравнить minimum three conditions: exact PLE, optimized Scalar1 baseline, uniform PVQ17. Optional diagnostic: causal small13 p8.
4. Измерить downstream logits KLD/PPL, router drift и real generation на document-disjoint heldout, multilingual/math/code. Не использовать validation для tuning.
5. Не объявлять GO даже при улучшении local metrics без end-to-end gates. PR37 oracle curve указывает conservative target near alpha0.9375 residual removal; uniform PVQ17 локально далёк от этого.

## Diagnostic adapter

`FUNCTIONAL_ADAPTER_BF16.npz` сохранён как diagnostic artifact. Линейный `e16` variant даёт только около1.4% validation/1.2% unseen local improvement для uniform PVQ17, а richer nonlinear interaction overfits. Не подключать adapter к RC1 без controlled Agent4 downstream evaluation; сравнивать нужно оба варианта with/without adapter.
"""
    (RESEARCH / "HANDOFF.md").write_text(handoff, encoding="utf-8")

    repro = """# REPRODUCE — Phase11 working model RC1

CPU-only. Требуется local ignored teacher cache `data/phase5/ple_compensation/teacher_activations_s256_all.npz`; полный original PLE checkpoint не используется и на VM отсутствует. Phase10 codec state является regeneration prerequisite и не committed из-за размера/intermediate status.

```bash
python3 experiments/phase10/value_metric_ple/explore_metric_vector_codebooks.py
python3 experiments/phase11/working_model_rc1/analyze_head_causal.py
python3 experiments/phase11/working_model_rc1/train_extra_pvq_configs.py
python3 experiments/phase11/working_model_rc1/build_adaptive_candidates.py
python3 experiments/phase11/working_model_rc1/functional_adapter_screen.py
python3 experiments/phase11/working_model_rc1/pack_bounded_candidate.py
python3 experiments/phase11/working_model_rc1/benchmark_streaming_encoder.py
python3 experiments/phase11/working_model_rc1/write_phase11_outputs.py
python3 experiments/phase11/working_model_rc1/validate_phase11_results.py
pytest -q tests/test_phase11_working_model_rc1.py
```

Порядок важен: causal ranking используется только как calibration-derived allocation signal; validation/test не используются для fitting selectors, thresholds, codebooks, adapter или model selection. Encoding each row использует только собственное original value. `train_extra_pvq_configs.py` также детерминированно экспортирует `PVQ_ENCODING_GRAM_BLOCKS.npz`, необходимый streaming encoder. Layout использует 4096-byte section alignment для совместимости с Agent1 `RC1_CONTRACT` из PR41.

`pack_bounded_candidate.py` создает deterministic sparse bounded artifact и exact vectors. `streaming_encoder.py` — offline one-time encoder canonical raw BF16 rows; `streaming_builder.py` — production direct builder для машины, где есть full encoded rows. Команды:

```bash
python3 experiments/phase11/working_model_rc1/streaming_encoder.py original_ple_rows.bf16 encoded_rows.plenc1 --config research/phase11/working_model_rc1/PLE_CANDIDATE.json
python3 experiments/phase11/working_model_rc1/streaming_builder.py encoded_rows.plenc1 PLE_RC1_DIRECT.bin --config research/phase11/working_model_rc1/PLE_CANDIDATE.json
```

На этой VM такие команды не выполнялись: full canonical raw BF16 PLE и full encoded rows отсутствуют. Нельзя считать analytic direct file size существующим файлом.
"""
    (RESEARCH / "REPRODUCE.md").write_text(repro, encoding="utf-8")

    print(json.dumps({"event": "phase11_outputs_written", "path": str(RESEARCH), "uniform_bytes": direct_uniform, "global_bytes": global_uniform}))


if __name__ == "__main__":
    main()
