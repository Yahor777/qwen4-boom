# PLE-RC1 format specification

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
| 0 | 8 bytes | magic `PLERC1\0\0` |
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

Measured artifact: `PLE_RC1_BOUNDED_SPARSE.bin`, 43,024 rows, **2,543,616 bytes**, SHA256 `0d96887e5da7e082e23df0a42c994a2c707ed873e6ba721ec09c61977e459d70`. Independent decode mismatches: **0**.

## Direct production layout

Direct format stores fixed-size rows by head segment:

```
payload_position = payload_offset + payload_offsets[head] + local_row * payload_bytes_per_row
```

Segments and metadata blocks are 4096-byte aligned. Direct lookup is O(1), memory-mappable and does not require teacher data or original PLE after packing. Reference batch API: `decode_ple_rows(container, row_indices)`.

Exact logical sizes:

| layout | direct bytes | decimal GB |
|---|---:|---:|
| uniform M17/PVQ17 | 2,721,198,080 | 2.721198080 |
| causal small13 p8 | 2,080,702,464 | 2.080702464 |
| causal eq17 | 2,720,813,056 | 2.720813056 |

`streaming_encoder.py` consumes canonical row-major raw BF16 PLE once and emits PLENC1 rows. Exactness on 1024 real bounded head0 rows: assignment/scale mismatches **0**; measured best rate **5145.3 rows/s**. Linear full-table projection is **8.64 hours** on this VM class, marked ANALYTICAL rather than measured full-table time. `streaming_builder.py` consumes `PLENC1` encoded-row streams, rejects duplicates/truncation/trailing bytes, supports `require_complete=True`, and memory-streams rows without materializing the full table in RAM. Builder was smoke-tested on a partial direct file; complete production build is BLOCKED by absence of the full raw/encoded rows on this VM.
