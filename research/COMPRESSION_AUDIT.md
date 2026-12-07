# Lossless compression audit

Raw data: `results/compression_audit.json` and `results/huffman_u16_audit.json`.

## Scope

This audit is **tensor-level** and **EXACT-only** unless explicitly marked otherwise.  It does not claim model-output quality.  Samples were fetched with HTTP range requests rather than downloading the full checkpoint.

Representative byte samples totaled 32 MiB:

- early/middle/late routed experts;
- early linear attention;
- layer-3 full attention;
- token embeddings;
- output head;
- n-gram embedding shard 0;
- one vision weight sample.

Sampling caveat: contiguous rows/blocks were used for throughput and cache efficiency.  They are representative enough for byte-entropy measurements but are not a proof that every tensor region has identical statistics.

## Main measurements

| sample | bytes | zero-order u16 entropy ratio | zstd-3 ratio | zstd-19 ratio | bitplane+zstd-9 ratio |
|---|---:|---:|---:|---:|---:|
| expert gate/up early | 4 MiB | 0.658 | 0.784 | 0.774 | 0.725 |
| expert gate/up middle | 4 MiB | 0.655 | 0.783 | 0.783 | 0.724 |
| expert down late | 2 MiB | 0.659 | 0.785 | 0.772 | 0.725 |
| linear attention projection | 4 MiB | 0.662 | 0.785 | 0.776 | 0.729 |
| full attention q projection | 4 MiB | 0.660 | 0.784 | 0.773 | 0.729 |
| token embeddings | 4 MiB | 0.669 | 0.787 | 0.781 | 0.741 |
| output head | 4 MiB | 0.659 | 0.781 | 0.773 | 0.735 |
| n-gram embedding shard | 2 MiB | 0.654 | 0.777 | 0.767 | 0.695 |
| vision weight | 4 MiB | 0.690 | 0.804 | 0.798 | 0.748 |

Bit-plane ratios exclude container/indexing metadata.  Raw zstd sizes include the zstd frame format used by the test.

## Exact static Huffman reference codec

A simple canonical Huffman codec over uint16 symbols was implemented in `src/qwen4boom/entropy_coding.py`.  It includes a deliberately explicit 65,536-byte code-length table and a 16-byte header.  Results:

| sample | encoded ratio including metadata | payload-only ratio | exact roundtrip |
|---|---:|---:|---|
| expert gate/up early | 0.6749 | about 0.659 | yes |
| full attention q projection | 0.6769 | about 0.661 | yes |
| output head | 0.6762 | about 0.660 | yes |
| n-gram shard | 0.6879 | about 0.656 | yes |

The exact Huffman results are close to the measured zero-order uint16 entropy bound.  This is DFloat11-inspired evidence that dynamic-length entropy coding can beat byte-oriented zstd.  It still only reaches roughly a **1.45×–1.53× size reduction**, not the roughly **10×** reduction required by the storage target.

## Transform-specific findings

### Exponent/mantissa structure

BF16 component entropy is highly asymmetric:

- exponent entropy: about 2.55–3.08 bits/value in most text samples;
- mantissa entropy: about 6.97 bits/value;
- sign bits are close to balanced.

This confirms that BF16 storage wastes entropy-coding opportunities.  It also explains why bit-plane separated coding outperforms direct byte zstd.

### Delta coding

XOR and subtractive delta transforms over uint16 sequences were exactly reversible but consistently made zstd size worse:

- expert tensors: about 0.805–0.815 versus 0.783–0.785 direct;
- n-gram sample: about 0.800–0.813 versus 0.777 direct.

Conclusion: neighboring weights do not have enough simple sequential correlation for delta coding to help.

### Block deduplication

4 KiB block deduplication found essentially no duplicate blocks.  Estimated ratios were approximately 1.0005 because index overhead exceeded negligible dedup savings.  No block-level checkpoint duplication exploit exists in the measured samples.

### Bit planes

Bit-plane packing plus zstd-9 was exactly verified after decompression/reconstruction.  It improved on raw zstd but remained in the 0.695–0.748 range before container metadata.  Per-plane compressed sizes are not a complete file format; a real implementation must add plane lengths, tensor shapes, ordering, checksums, and random-access indexing.

### DFloat11 comparison

The DFloat11 paper reports 30% size reduction with bit-identical outputs for studied models.  Our measurements are consistent with that order of result: measured entropy ratios and Huffman ratios cluster around 0.65–0.69.  They do not support a stronger lossless compression claim for this checkpoint.  Even a perfect zero-order code at 0.65 leaves a 105.842 GiB checkpoint at roughly **68.8 GiB**, before metadata and random-access overhead.

## Exactness verification

The final audit verified:

- zstd encode/decode byte equality and SHA-256 for every sample;
- zlib encode/decode byte equality and SHA-256;
- exact inverse transforms for XOR and subtractive delta coding;
- exact bit-plane reconstruction after zstd decompression;
- exact Huffman decode byte equality.

## Implication

Exact lossless compression is worth further engineering because a 20–35% reduction is substantial in absolute terms.  It is not sufficient for the <=10 GB standalone target.  Any path to that target must either:

1. use approximate compression with measured quality impact;
2. remove/replace large architectural components such as n-gram embeddings or vision;
3. exploit runtime sparsity so smaller storage does not need to contain all original capabilities in directly usable form; or
4. discover much stronger conditional/structural redundancy than observed in Phase 1.
