# Phase 9 — Deployable Decoder Specification: compact-scale nested mixed6

Это specification физически возможного candidate `compactscale_head_codebook256_mixed6_frequency_joint`. Это не quality GO.

## Serialized layout

Формат `qwen4-ple-compactscale-mixed6-v1`, row count **160,003,584**, row width **128**.

| section | exact bytes |
|---|---:|
| header | 64 |
| scale codebook | 8,192 |
| allocation bitmap | 20,000,448 |
| uint32 prefix rank counters | 1,250,032 |
| base payloads, 17 B × rows | 2,720,060,928 |
| upgrade payloads, 16 B × 9,600,215 nominal rows | 153,603,440 |
| **total** | **2,894,923,104** |

Порядок секций: header, scale codebook, bitmap, rank counters, variable-length payloads in row-id order. Payload start = **21,258,736**. Offset row payload:

```text
21258736 + row_id*17 + rank_before(row_id)*16
```

Bitmap LSB-first; bit=1 means upgraded row. Rank counters uint32 little-endian at 512-row boundaries plus final total. Random access O(1), без materialization полной table.

## Compact scale metadata

`COMPACT_SCALE_CODEBOOKS_BF16.bin`: SHA256 `07b1c5c44f57412b32ba711070b664233978d488aaa9838b138049ce9bf2709a`, exact 8,192 bytes = 16 heads ×256 little-endian BF16 centroids. Каждая row хранит uint8 scale index вместо 2-byte BF16 scale. Encoding scale использует canonical Phase8 float64 left-to-right accumulation, cast float32, +1e-20, BF16 round-to-nearest-even; затем выбирается nearest centroid in log2 space для соответствующей head. Decoder использует centroid напрямую.

## Nested Scalar1/Scalar2 codec

Base payload row = 1 byte scale index +16 bytes sign bitplane. Upgrade payload =16 bytes magnitude bitplane. Index bits packed MSB-first in fixed dimension order.

Важно: first bitplane — это **Scalar2 sign decision**, поэтому Scalar2 payload является exact nested extension Scalar1. Это намеренно отличается от independently optimized Scalar1 только в tiny sign-boundary overlap interval. Иначе 16-byte upgrade физически не был бы точным nested extension.

```text
c1 = [-0.8020263314247131, 0.7969827055931091]
c2 = [-1.5098345279693604, -0.4535883367061615, 0.4509848952293396, 1.4992868900299072]
sign = normalized >= midpoint(c2[1],c2[2])
Scalar1 center = c1[sign]
negative magnitude boundary = (abs(c2[0])+abs(c2[1]))/2
positive magnitude boundary = (c2[2]+c2[3])/2
Scalar2 index = sign*2 + magnitude_bit_in_sign_half
reconstruction = BF16_ROUND(center * codebook_scale)
```

Canonical arithmetic strict IEEE754 как в Phase8: no fast-math, no reassociation, no FMA contraction.

## Selector

Nominal upgraded rows: **9,600,215** (6%). Diagnostic frozen threshold `combined_score >= 1.831162929534912`; random control `splitmix64_uniform(row_id)<0.06`. Production exact-byte encoding обязан делать offline exact quota sort по всем valid rows с deterministic tie-break; fixed threshold — bounded diagnostic и не гарантирует exact full-table fraction.

`combined_score` и row lookup совпадают с Phase8 spec. Validation usage не участвует в threshold/allocation.

## Verification artifacts

- `COMPACT_MIXED6_SELECTOR.json` SHA256 `43b99993bd30280cab1239b3f442e79a79be76381b076bbbe04338cc8f67b0eb`
- `COMPACT_MIXED6_TEST_VECTORS.npz` SHA256 `6966778d0a175d41c694497ba31273c718170e0a3955cce3a07b6081b79a8989`

Перед GPU inference runtime обязан bitwise проверить scale index, Scalar1/Scalar2 compact reconstruction, assignment bits, mixed payloads и row lookup vectors.

## Local measured position of candidate

- total PLE bytes **2.894923104 GB**
- validation local mean output relL2 **0.370924** vs equal-byte random **0.415955** и Scalar1 **0.426284**
- majority-unseen **0.407928** vs random **0.419948**
- worst-domain mean **0.418909**

Это bounded local PLE-output evidence only; KLD/PPL не заявляются.
