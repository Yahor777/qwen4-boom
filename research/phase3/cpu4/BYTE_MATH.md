# Phase 3 CPU-4: математические расчёты embedding byte budget

Все расчёты воспроизводятся скриптом:

```bash
python3 research/phase3/cpu4/embedding_budget_math.py
python3 research/phase3/cpu4/verify_budget_math.py
```

Машинный output: `embedding_budget_math.json`. Независимый consistency check `verify_budget_math.py` passed и проверяет strict budget, baseline totals, DCCL, FPSCE и CARVQ CA arithmetic отдельно от генератора.

## 1. Исходные константы

```text
N      = 160,003,584 PLE rows
d      = 128 dimensions/row
BF16   = 2 bytes/dimension
row0   = d*2 = 256 bytes/row
T0     = N*row0 = 40,960,917,504 bytes
TARGET = 10,000,000,000 bytes
Cnon   = 2,931,159,552 bytes compressed nonexpert excl MTP
Ecur   = 12,108,955,648 bytes current compressed experts
E1bit  = 32,212,254,720/8 = 4,026,531,840 bytes perfect 1-bit experts
```

## 2. Strict joint budget

Current-expert scenario:

```text
Ecur + Cnon = 15,040,115,200 bytes
```

Это уже больше 10 GB без PLE, metadata, container, vision и MTP. Поэтому embedding compression alone cannot reach the target.

Optimistic perfect-1-bit-expert scenario:

```text
PLE_budget = TARGET - Cnon - E1bit
           = 10,000,000,000 - 2,931,159,552 - 4,026,531,840
           = 3,042,308,608 bytes

row_budget = PLE_budget / N
           = 19.014002886335348 bytes/row

bit_budget = row_budget*8/d
           = 1.1883751803959592 bit/dim
```

Следовательно, метод должен укладываться примерно в **≤19 B/row** и одновременно сохранять качество. Это арифметический necessary condition, не sufficient condition.

## 3. Baselines проекта

| encoding | bytes/row | total GB | compression vs BF16 | evidence |
|---|---:|---:|---:|---|
| BF16 exact | 256 | 40.961 | 1.00x | exact baseline |
| scalar2 Lloyd | 34 | 5.440 | 7.53x | measured heldout PPL +1.21% |
| scalar1 Lloyd | 18 | 2.880 | 14.22x | measured heldout PPL +3.64% |
| project VQ4D4 screen | 16 | 2.560 | 16.00x | no end-to-end validation |

Important: scalar1 fits the strict byte budget but already has measured quality loss. Therefore equal-byte alternatives must beat scalar1, not merely fit bytes.

## 4. CARVQ/group-RVQ formula

Paper formula:

```text
compression-ratiobits = g h p / (L h 2^k p + g L k)
B_RVQ = p / compression-ratiobits
```

where `2^k` means centroids per group-level codebook. Algebraically per original embedding dimension:

```text
bits/dim = L * (k/h + 2^k*p/g)
```

For `L=1,k=4,h=8,g=1024,p=16`:

```text
bits/dim = 4/8 + 16*16/1024
         = 0.5 + 0.25
         = 0.75 bit/dim
bytes/row = 0.75*128/8 = 12
total = 1.920 GB
```

This is **formula-only**. The paper did not measure this exact no-corrective-adaptor L=1 operating point.

Measured CARVQ operating points:

```text
CARVQ-2 ~= 1.655 avg bpp
bytes/row = 1.655*128/8 = 26.48
total = 4.237 GB
```

It does not fit the strict row budget and mean quality loss is already high (+3.544 mean ΔPPL across evaluated LLMs in the paper).

Corrective adaptor exact arithmetic. CARVQ stores `m` trainable coefficients per token/row plus a shared MLP. Following Section 4.1:

```text
Np ~= mV + m*m2 + m2*m3 + m2 + m3 + m3*n + n
B_CA = p*Np/(nV)
```

For Qwen4 PLE (`V=160,003,584`, `n=128`, `p=16`, paper `[m,m2,m3]=[16,384,512]`):

```text
m=16: B_CA = 2.000210 bit/dim -> 32.003 B/row -> 5.121 GB
m=4:  B_CA = 0.500207 bit/dim ->  8.003 B/row -> 1.281 GB
m=2:  B_CA = 0.250206 bit/dim ->  4.003 B/row -> 0.641 GB
```

The reduced widths fit the byte budget arithmetically, but their reconstruction quality is unmeasured. They are a learned neural-reconstruction hypothesis, not validated CARVQ.

## 5. Deep compositional coding formula

Assumptions:

- `M` additive dictionaries;
- `K` entries per dictionary;
- full-width fp16 basis vectors;
- fixed-length indices.

```text
index_bits/row = M log2(K)
codebook_bits_total = M*K*d*16
row_bytes = (index_bits + codebook_bits_total/N)/8
```

Computed scenarios:

| M | K | bytes/row | total GB | compression |
|---:|---:|---:|---:|---:|
| 16 | 512 | 18.013 | 2.882 | 14.21x |
| 16 | 1024 | 20.026 | 3.204 | 12.78x |
| 8 | 1024 | 10.013 | 1.602 | 25.57x |
| 8 | 256 | 8.003 | 1.281 | 31.99x |

`M=16,K=512` fits barely below 19.014 B/row. Smaller configurations fit easily, but quality capacity drops. These are storage arithmetic values only.

## 6. Hybrid exact + sparse reconstruction formula

Assumptions:

- fraction `f` exact rows;
- exact rows are BF16 256 B;
- rare rows use `k` neighbor ids plus fp16 coefficients;
- one bit/row type marker;
- exact-row count `C=fN`.

```text
id_bits = ceil(log2(C))
sparse_payload_bits = k*(id_bits+16)
avg_row_bytes = f*256 + (1-f)*sparse_payload_bits/8 + 1/8
```

Computed scenarios:

| exact fraction | k | bytes/row | total GB |
|---:|---:|---:|---:|
| 1% | 1 | 7.26375 | 1.162 |
| 1% | 2 | 11.8425 | 1.895 |
| 1% | 3 | 16.42125 | 2.627 |
| 10% | 1 | 30.225 | 4.836 |
| 10% | 2 | 34.725 | 5.556 |

The aggressive `f=1%` configurations are extrapolations beyond published settings. They are useful because they define a cheap experimental screen, not because literature proves quality there.

## 7. Frequency-adaptive multi-hash shared-table scenario

If the entire shared table budget is 2.5 GB and rows are fp16 width 128:

```text
shared_rows = 2.5e9/256 = 9,765,625
collision_ratio = 160,003,584/9,765,625 = 16.384
table_bytes_per_logical_row = 2.5e9/N = 15.625 B/row
```

If `num_hashes=10` and shared rows ~2^23.22, storing indices explicitly would cost:

```text
10*ceil(log2(shared_rows))/8 = 30 B/row
```

Therefore the method is viable only if hash indices are deterministic functions of row id and **not stored**. Then artifact memory is dominated by the shared table itself.

## 8. Logical bytes/token

PLE uses 16 rows/token:

```text
logical_bytes/token = 16*bytes/row
```

Examples:

```text
BF16:    16*256 = 4096 B/token
scalar2: 16*34  = 544 B/token
18B/row: 16*18  = 288 B/token
16B/row: 16*16  = 256 B/token
12B/row: 16*12  = 192 B/token
```

This is logical compressed payload, not guaranteed physical SSD read traffic. Random row access still suffers page amplification. Conversely, compositional/shared-table methods may reduce physical reads more than logical bytes because hot dictionaries remain cache-resident.

## 9. Arithmetic conclusions

1. Any candidate must be compared against scalar1 at equal bytes: scalar1 is already 18 B/row with measured +3.64% heldout PPL.
2. CARVQ L=1/no-CA, DCCL M16/K512, FPSCE f1%/k3, and 2.5 GB shared-table scenarios all fit the strict byte threshold arithmetically.
3. None of these has measured Qwen4 PLE quality. Byte fit alone is not evidence.
4. Even a perfect zero-byte PLE does not solve the 10 GB target with current compressed experts. Joint expert compression remains mandatory.
