#!/usr/bin/env python3
"""Independent consistency checks for embedding_budget_math.json."""

import json
import math
from pathlib import Path

N = 160_003_584
D = 128
TARGET = 10_000_000_000
NON = 2_931_159_552
E1 = 32_212_254_720 // 8

path = Path(__file__).with_name("embedding_budget_math.json")
data = json.loads(path.read_text())
s = data["scenarios"]


def close(name, got, want, tol=1e-8):
    if abs(got - want) > tol * max(1.0, abs(want)):
        raise SystemExit(f"{name}: got {got}, want {want}")


budget = TARGET - NON - E1
close("budget bytes", data["constants"]["strict_ple_budget_with_perfect_1bit_experts_bytes"], budget)
close("budget row", data["constants"]["strict_ple_budget_row_bytes"], budget / N)
close("budget bpp", data["constants"]["strict_ple_budget_bits_per_dim"], budget / N * 8 / D)

for key, row_bytes in [
    ("scalar2_lloyd_measured", 34.0),
    ("scalar1_lloyd_measured", 18.0),
    ("carvq1_group_rvq_no_ca_projection", 12.0),
]:
    close(key + " row", s[key]["row_bytes"], row_bytes)
    close(key + " total", s[key]["total_bytes"], row_bytes * N)

# DCCL M=16,K=512: 16*9=144 index bits plus tiny fp16 codebook overhead.
m, k = 16, 512
dccl = (m * math.log2(k) + m * k * D * 16 / N) / 8
close("dccl row", s["dccl_m16_k512_projection"]["row_bytes"], dccl)

# FPSCE exact=1%, k=3: 21-bit exact-row ids, fp16 weights, one type bit/row.
f, kk = 0.01, 3
c = int(N * f)
id_bits = math.ceil(math.log2(c))
fpsce = f * 256 + (1 - f) * kk * (id_bits + 16) / 8 + 1 / 8
close("fpsce row", s["fpsce_exact1.0pct_k3_projection"]["row_bytes"], fpsce)

# CARVQ corrective adaptor exact leading+network arithmetic for m=16.
m1, m2, m3, p = 16, 384, 512, 16
np_params = m1 * N + m1 * m2 + m2 * m3 + m2 + m3 + m3 * D + D
ca_bpd = p * np_params / (D * N)
close("carvq m16 bpp", s["carvq_corrective_adaptor_m16_d128_projection"]["bits_per_dim"], ca_bpd)

print("all independent budget checks passed")
