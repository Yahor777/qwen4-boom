# PLE sparse-table byte/locality measurement

Status: MEASURED_ANALYTIC_LOCALITY_BOUND / NOT_DOMINANT_VS_EXPERTS

## Purpose

Measure the sparse `per_layer_token_embd` lookup traffic separately from dense
PLE projection execution. Dense PLE matmul cost is already included in
`gpu_dense_execution`; this artifact covers only table rows/pages.

## Exact structure

Verified GGUF metadata/tensor facts for q3d6 checkpoint sha256
`803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2`:

- `per_layer_token_embd.weight`: q1_0, shape `(128,160003584)`, 2,880,064,512 B.
- Row payload: 18 B for 128 one-bit values plus fp16 scale.
- PLE ngram size 3, heads per ngram 8, therefore exactly 16 row lookups/token.
- Logical row payload is exactly 288 B/token before reuse.
- Only layer 1 is marked as a PLE layer in this checkpoint metadata.

The row-index algorithm in `llm_graph_input_qwen4exp_ple::set_input` was
reimplemented exactly in `analyze_ple_locality.py`, including EOS reset,
multipliers, modulo head vocab sizes and head offsets.

## Fixed real sequences

Sequences are copied verbatim from integrated base generations in
`fixed_sequences.json`: math/code/Russian prompts plus their 64 generated
tokens each. These are fixed diagnostic sequences, not a broad quality suite.

## Results

Across the three fixed sequences:

| metric | mean |
|---|---:|
| logical q1 row bytes/token | 288 B |
| repeated-row fraction within sequence | 11.65% |
| cold/incremental mmap 4KiB-page bytes/token | 58.04 KB |
| approximate direct-I/O 512-aligned bytes/token, unique rows | 7.48 KB |
| upper direct-I/O 512-aligned bytes/token, all lookups | 8.46 KB |

Hash distribution is effectively scattered: about 15 new 4KiB pages per token,
close to the maximum 16 lookups. Short-sequence LRU results are identical from
64 MiB through 1 GiB because pages almost never repeat in these fixed samples;
this should not be extrapolated as long-context cache behavior.

## Interpretation

PLE sparse traffic is not the primary bottleneck compared with routed experts
(hundreds of MB/scan). Nevertheless, mmap page amplification makes cold PLE
lookup traffic about 58 KB/token, approximately 5.8% of the strict 1 MB/token
budget at 100 tok/s and 100 MB/s. Direct row-granular 512-aligned reads reduce
that bound to roughly 7.5-8.5 KB/token if the runtime actually uses row-granular
direct I/O rather than mmap paging.

This artifact does not prove the current runtime always uses direct row reads.
The non-packed q1 table path uses `llama_prefetch_rows` on a host tensor, which
is mmap/page-oriented. No `per_layer_token_embd.packed` tensor exists in the
verified q3d6 GGUF, so the packed row path is not active for this checkpoint.

## Decision

Do not optimize PLE sparse traffic before expert/dense execution economics. If
the strict byte budget ever becomes close, prefer validated row-granular direct
reads or a packed sidecar over mmap page warming, but this is at most a small
fraction of the required order-of-magnitude reduction.

## Reproduction and hashes

```bash
python3 results/boom_final/ple_sparse_bytes/analyze_ple_locality.py \
  > results/boom_final/ple_sparse_bytes/ple_sparse_bytes.json
```

Script sha256 `fdd235a4052f7c8bb8f224fab3039d4cc12c08336fda600fbd360075473bbf14`.
JSON sha256 `479f1980c5e901d38ab614bd811688bb020370df6844f91b44b3601c85513ae5`.
Fixed sequences sha256 `13f9fedcdb7227018ca011cc23c56481f930fff5229b188df4a29857c9d197a5`.
