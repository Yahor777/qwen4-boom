#!/usr/bin/env python3
"""Generate the bounded-residency allocation audit ledger from measured artifacts.

The static source findings are explicit audit inputs with file/line evidence; the
numeric runtime entries are read from executed streamed-inference prototype JSON.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

ROW_BYTES_F16_128 = 256
ATTENTION_INDEXER_LAYERS = 10


def compact_qsa_bytes(tokens: int, kpool: int = 4) -> int:
    return 2560 * (tokens + (tokens + kpool - 1) // kpool)


def double_width_qsa_bytes(tokens: int) -> int:
    return 5120 * tokens


def load(path: str | None):
    if not path:
        return None
    return json.loads(Path(path).read_text())


def prototype_summary(doc):
    if not doc:
        return None
    gguf = doc["gguf"]["provider"]
    ple = doc["lazy_runtime_stats"]["ple"]["provider"]
    return {
        "status": doc["status"],
        "wall_seconds": doc["wall_seconds"],
        "controlled_resident_bound_bytes": doc["resident_bound_bytes_prototype_controlled_allocations"],
        "linux_process_peak_rss_bytes_including_python": doc["rss_peak_bytes_linux_process"],
        "exact_token_sequence": doc["control"]["exact_token_sequence"],
        "exact_final_logits_bitwise": doc["control"]["exact_final_logits_bitwise"],
        "failure_injection": doc["failure_injection"],
        "expert_cache": doc["lazy_runtime_stats"]["expert_cache"],
        "ple_index": {k: v for k, v in doc["lazy_runtime_stats"]["ple"].items() if k != "provider"},
        "gguf_read_accounting": gguf,
        "ple_read_accounting": ple,
        "total_logical_read_bytes": gguf["logical_read_bytes"] + ple["logical_read_bytes"],
        "total_direct_read_bytes": gguf["direct_read_bytes"] + ple["direct_read_bytes"],
        "total_buffered_read_bytes": gguf["buffered_read_bytes"] + ple["buffered_read_bytes"],
        "total_fallback_events": gguf["fallback_events"] + ple["fallback_events"],
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--thrash-json", required=True)
    ap.add_argument("--balanced-json", required=True)
    ap.add_argument("--active-ledger", default="results/boom_final/integrated_activebytes_v3.json")
    ap.add_argument("--strict-arithmetic", default="results/boom_final/STRICT_STREAMING_FEASIBILITY_ARITHMETIC.json")
    ap.add_argument("--io-microbench", default=None)
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)

    thrash = prototype_summary(load(args.thrash_json))
    balanced = prototype_summary(load(args.balanced_json))
    active = load(args.active_ledger) if Path(args.active_ledger).exists() else None
    strict = load(args.strict_arithmetic) if Path(args.strict_arithmetic).exists() else None
    io_microbench = load(args.io_microbench) if args.io_microbench else None

    qsa = {}
    for tokens in (131072, 1048576):
        qsa[str(tokens)] = {
            "current_cpp_double_width_bytes_per_active_sequence_all_qsa_layers": double_width_qsa_bytes(tokens),
            "compact_raw_plus_pooled_bytes_per_active_sequence_all_qsa_layers": compact_qsa_bytes(tokens),
            "saving_bytes": double_width_qsa_bytes(tokens) - compact_qsa_bytes(tokens),
            "formula_compact": "2560*(T+ceil(T/4)) for 10 QSA layers, 128 f16 values per row",
            "formula_current": "5120*T for 10 QSA layers because qwen4exp sets indexer_kpool_row=2",
        }

    doc = {
        "schema": "qwen4boom.resident-allocation-audit.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PARTIAL_PROTOTYPE_MEASURED_NOT_FULL_LLAMA_INTEGRATION",
        "boundary": "Linux cloud process evidence plus pinned llama.cpp source audit; not Windows/RX570 proof and not full-model execution",
        "allocation_audit": [
            {
                "path": "CPU host tensor storage",
                "evidence": "llama.cpp src/llama-model.cpp:2075 allocates the complete ggml tensor context buffer; src/llama-model-loader.cpp:2119-2128 copies every tensor chunk into cur tensor storage when mmap is off",
                "lifetime": "model lifetime",
                "current_bound": "unbounded by the direct-I/O stage; grows with resident tensor bytes",
                "resident_execution_impact": "direct I/O bounds the loading copy path only and does not by itself make resident execution bounded",
            },
            {
                "path": "GPU/backend tensor storage",
                "evidence": "src/llama-model.cpp:2075 allocates full backend weight buffers; VRAM/driver accounting is backend-specific",
                "lifetime": "model lifetime",
                "current_bound": "offloaded tensor bytes plus backend padding/driver overhead",
                "resident_execution_impact": "must be counted separately from host RAM; no RX570 evidence exists in this worker package",
            },
            {
                "path": "load-time backend upload staging",
                "evidence": "src/llama-model-loader.cpp:1837 uses n_buffers=4; :1844-1848 sizes each bounded stage from LLAMA_BOOM_IO_STAGE_BYTES; :1897-1911 allocates pinned host staging buffers when async upload is available; :2081-2128 uses one fixed reusable staging buffer for non-async reads",
                "lifetime": "load time only",
                "current_bound": "bounded stage bytes, but distinct from per-token streaming",
                "resident_execution_impact": "accepted PR56 infrastructure; not a full memory gate",
            },
            {
                "path": "whole host expert tensor / MoE cache source",
                "evidence": "src/llama-moe-cache.cpp:434-476 only caches layers whose complete experts are host weights and accounts host_bytes for the whole tensors; :947 uploads cache misses from (uint8_t *) w->data + expert*expert_size",
                "lifetime": "model lifetime",
                "current_bound": "complete host expert tensor remains addressable/resident even when the GPU cache has fixed banks",
                "resident_execution_impact": "primary integration gap; fixed GPU expert banks alone are not a lazy random-access disk provider",
            },
            {
                "path": "MoE device banks",
                "evidence": "src/llama-moe-cache.cpp:487-499 sizes banks as expert row stride*(slots+n_zero+1) plus scales/alignment",
                "lifetime": "cache lifetime",
                "current_bound": "formula-bounded device memory for selected slots",
                "resident_execution_impact": "useful bounded destination design, but source side still assumes full host expert tensor storage",
            },
            {
                "path": "KV / recurrent cache / scratch",
                "evidence": "src/llama-memory.cpp:73-110 allocates real backend buffers for cache tensors and reports backend-buffer sizes",
                "lifetime": "context/request lifetime",
                "current_bound": "context-shaped allocation; not disk-backed eviction in current integration",
                "resident_execution_impact": "strict RAM/VRAM ledger must include tensor-derived BF16 reference 23040 B/token and owner q4 layout warning 7200 B/token as distinct references",
            },
            {
                "path": "QSA indexer slots",
                "evidence": "src/llama-memory-hybrid-idx.cpp:56 sets full row width to indexer_head_size*indexer_kpool_row; src/models/qwen4exp.cpp:81 sets indexer_kpool_row=2 raw|pooled; Python qsa_compact_slots.py implements distinct raw and pooled arenas with exact mapping/rollback controls",
                "lifetime": "context/request lifetime",
                "current_bound": "current C++ double-width is 5120*T across 10 layers; compact distinct-slot hypothesis is 2560*(T+ceil(T/4))",
                "resident_execution_impact": "byte formulas verified in Python controls, but no ggml/CUDA/Vulkan integration or full-model token control yet",
            },
            {
                "path": "PLE index",
                "evidence": "llama.cpp src/models/qwen4exp.cpp:218 marks the current full-width PLE embedding TENSOR_READ_LAZY, but src/llama-model-loader.cpp:1678 says lazy reads require mmap; runtime/boom_final/tools/ple_lazy_index.py instead parses owner PLERC1 header/manifest once, binary-searches sparse directory through two fixed pages, caches codebooks with explicit head cap and reads payload rows through bounded random-access direct I/O",
                "lifetime": "mixed: metadata cache lifetime plus per-token row lookups",
                "current_bound": "explicit bounded prototype cache; exact sparse owner-format control passes",
                "resident_execution_impact": "metadata bytes are included; codebook cache size strongly affects logical I/O and must be budgeted honestly",
            },
            {
                "path": "page cache / file-backed resident memory",
                "evidence": "direct providers report fallback_events=0 and buffered_read_bytes=0 for Linux O_DIRECT runs, but this worker did not measure Windows file-backed resident pages or physical device sectors",
                "lifetime": "kernel-controlled",
                "current_bound": "unproven",
                "resident_execution_impact": "strict 2 GiB RAM gate remains unproven until attributable file-backed/page-cache accounting is measured on Windows",
            },
        ],
        "measured_streamed_prototype": {
            "thrashing_configuration": thrash,
            "balanced_configuration": balanced,
            "tradeoff": None if not (thrash and balanced) else {
                "controlled_resident_bound_increase_bytes": balanced["controlled_resident_bound_bytes"] - thrash["controlled_resident_bound_bytes"],
                "logical_read_reduction_bytes": thrash["total_logical_read_bytes"] - balanced["total_logical_read_bytes"],
                "wall_time_ratio_balanced_over_thrashing": balanced["wall_seconds"] / thrash["wall_seconds"],
                "meaning": "larger fixed slot/codebook arenas trade bounded resident memory for much lower repeated random reads; neither configuration is a strict full-model budget proof",
            },
        },
        "io_microbench_linux_control": None if not io_microbench else {
            "status": io_microbench.get("status"),
            "direct_io": io_microbench.get("direct_io"),
            "roundtrip_pass": io_microbench.get("roundtrip_pass"),
            "patterns": {
                name: {
                    "logical_read_bytes": pat.get("logical_read_bytes"),
                    "logical_mib_per_second": pat.get("logical_mib_per_second"),
                    "process_read_bytes_delta": pat.get("process_read_bytes_delta"),
                    "system_read_request_bytes": pat.get("stats", {}).get("system_read_request_bytes"),
                    "alignment_padding_bytes": pat.get("stats", {}).get("alignment_padding_bytes"),
                    "stage_allocated_peak_bytes": pat.get("stats", {}).get("stage_allocated_peak_bytes"),
                    "whole_machine_disk_read_bytes_delta_noisy_upper_bound": pat.get("whole_machine_disk_read_bytes_delta_noisy_upper_bound"),
                }
                for name, pat in io_microbench.get("patterns", {}).items()
            },
            "boundary": "Linux synthetic file microbench; process read bytes are Linux /proc attribution, not Windows or physical-sector proof",
        },
        "qsa_compact_byte_controls": qsa,
        "active_weight_context": {
            "integrated_active_bytes_per_token_logical": None if not active else active.get("active_weight_bytes_per_token"),
            "strict_arithmetic_interpretation": None if not strict else strict.get("interpretation", strict.get("status")),
            "note": "dense active weight traffic remains orders of magnitude above 1 MiB/token at 100 tok/s and 100 MB/s; expert/PLE streaming alone cannot satisfy strict speed",
        },
        "missing_proof": [
            "full qwen4exp graph integration using lazy provider rather than complete host expert tensors",
            "Windows Job Object hard-cap validation under exclusive Local Hands lease",
            "Windows unbuffered aligned I/O and measurable read attribution",
            "file-backed/page-cache/PSS attribution on Windows",
            "physical SSD sector measurement and <=100 MB/s throttling",
            "RX570/Vulkan VRAM, driver buffer and PCIe attribution",
            "compressed/offloaded KV placement and full 128K-1M/10-concurrent execution",
            "BF16-quality statistical noninferiority and 100+ accepted output tok/s",
        ],
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": doc["status"], "output": str(out)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
