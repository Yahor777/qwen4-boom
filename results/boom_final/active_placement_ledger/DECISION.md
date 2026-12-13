# DECISION: exact active/placement ledger for production fallback

## Статус

PASS as static tensor-by-tensor accounting; FAIL against strict execution-cost goals. Это logical compute scan ledger, не physical traffic proof и не RX570 measurement.

## Key result

Production fallback batch1 decode logical weight scan: `2,209,912,448 B/token = 2.108 GiB/token`.

Breakdown:

| class | resident bytes | active logical B/token | placement in Vulkan streamed run |
|---|---:|---:|---|
| dense/output/router/PLE projection on GPU | 1,777,373,696 | 1,777,373,696 | Vulkan0 resident model buffer |
| routed experts | 13,841,203,200 | 432,537,600 | external host streamed experts + GPU MoE cache |
| token embedding table | 286,064,640 | 1,152 | Vulkan_Host sparse row lookup |
| packed PLE sparse table | 3,232,072,536 | 0 full-scan | CPU_Mapped lazy sparse table |

Placement reconciliation is exact within small runtime allocation alignment: Vulkan0 static weights `1,777,373,696 B` vs runtime model buffer `1695.04 MiB`; Vulkan_Host static embedding `286,064,640 B` vs `272.81 MiB`; CPU_Mapped packed PLE `3,232,072,536 B` vs `3082.34 MiB`; external experts exactly `13,841,203,200 B = 13200 MiB`.

## Formula and assumptions

- Dense resident weights: full tensor bytes per batch1 decode scan.
- Routed experts: `tensor_bytes * expert_used_count / expert_count`, with `expert_count=256`, `expert_used_count=8`; cache hits reduce physical traffic but not compute scan of selected resident copies.
- Embedding: one row/token, `286064640/248320=1152 B`.
- PLE packed table: no full scan; measured runtime direct-row increment is `360.786 logical B/token`, `8510.984 system-request B/token`, 16 rows/token.
- Prefill amortization, KV/recurrent state, activations, dequant scratch, sampling and workspaces excluded.

## Implication

Resident expert bank16 q4.5 at `283,115,520 B/scan` would reduce routed expert logical scan only `1.5278x` versus current `432,537,600 B/scan`, while eliminating expert SSD traffic. Total scan would still be about `1.958 GiB/token` before quality/other overheads because dense resident scan dominates. Therefore compact student execution must also restructure/reduce dense backbone/output-head scan or exploit valid batching/scan reuse; expert bank alone cannot reach the owner's realistic `1.1-1.6 GiB/token` target.

## Artifacts

- ledger JSON `q3d6_final_active_placement_ledger.json` sha256 `68f216712725e3aa59de983bd8e5fd8e5c25d445212c21fa6c61d7d1b4deba95`
- generator `runtime/boom_final/tools/build_active_placement_ledger.py` sha256 `4b35c21ccc583bfd451560f4926b45ca460e99db552625273286ef245ddf0ccc`

## Limitations

Static layout ledger only. Physical SSD/PCIe/DRAM traffic differs and is measured separately. CUDA/CPU-only placement differs. This is not a blanket impossibility proof for trained representations; it is exact accounting for the current frozen production fallback layout.
