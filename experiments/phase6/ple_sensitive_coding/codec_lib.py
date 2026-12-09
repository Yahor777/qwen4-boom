"""Equal-byte transform codecs for independent random-access PLE rows."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase6_common import HEADS, WIDTH, bf16_bits_to_float, bf16_round_np, float_to_bf16_bits, orthonormal_qr


def lloyd_centers_1d(x: np.ndarray, bits: int, iterations: int = 80) -> np.ndarray:
    """Deterministic Lloyd centers for one-dimensional float data."""
    x = x.astype(np.float32)
    levels = 1 << bits
    probs = (np.arange(levels, dtype=np.float64) + 0.5) / levels
    centers = np.quantile(x, probs).astype(np.float64)
    centers = np.maximum.accumulate(centers)
    for _ in range(iterations):
        boundaries = (centers[:-1] + centers[1:]) / 2.0
        idx = np.searchsorted(boundaries, x, side="right")
        new = centers.copy()
        for j in range(levels):
            vals = x[idx == j]
            if len(vals):
                new[j] = vals.mean()
        if np.max(np.abs(new - centers)) < 1e-12:
            centers = new
            break
        centers = new
    return centers.astype(np.float32)


def quantize_values(x: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centers = centers.astype(np.float32)
    boundaries = (centers[:-1] + centers[1:]) / 2.0
    idx = np.searchsorted(boundaries, x, side="right").astype(np.uint8)
    return centers[idx].astype(np.float32), idx


def deterministic_orientation(u: np.ndarray) -> np.ndarray:
    u = u.copy()
    for j in range(u.shape[1]):
        pivot = np.argmax(np.abs(u[:, j]))
        if u[pivot, j] < 0:
            u[:, j] *= -1
    return u


def allocate_bits_exact(cost: np.ndarray, total_bits: int = WIDTH) -> np.ndarray:
    """Exact 0/1/2/3-bit allocation maximizing benefit, where cost[j,b] is weighted MSE."""
    n = cost.shape[0]
    bit_options = [0, 1, 2, 3]
    benefit = cost[:, [0]] - cost[:, bit_options]
    dp = np.full((n + 1, total_bits + 1), -1e100)
    parent = np.full((n + 1, total_bits + 1), -1, dtype=np.int8)
    dp[0, 0] = 0.0
    for j in range(n):
        for used in range(total_bits + 1):
            if not np.isfinite(dp[j, used]):
                continue
            for bi, bits in enumerate(bit_options):
                if used + bits <= total_bits and dp[j, used] + benefit[j, bi] > dp[j + 1, used + bits]:
                    dp[j + 1, used + bits] = dp[j, used] + benefit[j, bi]
                    parent[j + 1, used + bits] = bits
    if not np.isfinite(dp[n, total_bits]):
        raise RuntimeError("no exact bit allocation")
    out = np.zeros(n, dtype=np.uint8)
    used = total_bits
    for j in range(n, 0, -1):
        bits = int(parent[j, used])
        if bits < 0:
            raise RuntimeError("broken allocation backtrace")
        out[j - 1] = bits
        used -= bits
    assert out.sum() == total_bits
    return out


def fit_codec(rows_by_head: list[np.ndarray], gram_blocks: list[np.ndarray], transform: str, allocation: str, seed: int = 20261210) -> dict:
    """Fit shared transform/mean/codebooks and exact bit allocation on split-independent rows."""
    if len(rows_by_head) != HEADS:
        raise ValueError("expected 16 heads")
    codec = {"transform": transform, "allocation": allocation, "heads": []}
    for h, x in enumerate(rows_by_head):
        mean = bf16_round_np(x.mean(axis=0, keepdims=True)).astype(np.float32)[0]
        centered = x.astype(np.float32) - mean[None, :]
        if transform == "identity":
            u = np.eye(WIDTH, dtype=np.float32)
        elif transform == "random":
            u = orthonormal_qr(np.random.default_rng(seed + h).standard_normal((WIDTH, WIDTH)).astype(np.float32))
        elif transform == "pca":
            cov = (centered.T @ centered) / max(1, len(centered) - 1)
            vals, vecs = np.linalg.eigh(cov.astype(np.float64))
            u = vecs[:, ::-1]
        elif transform == "sensitivity":
            vals, vecs = np.linalg.eigh(gram_blocks[h].astype(np.float64))
            u = vecs[:, ::-1]
        else:
            raise ValueError(transform)
        u = deterministic_orientation(u.astype(np.float32))
        u = bf16_round_np(u).astype(np.float32)
        z = centered @ u
        coef_mean = bf16_round_np(z.mean(axis=0, keepdims=True)).astype(np.float32)[0]
        zc = z - coef_mean[None, :]
        scale = np.sqrt(np.mean(zc * zc, axis=1)) + 1e-20
        scale = bf16_round_np(scale).astype(np.float32)
        y = zc / scale[:, None]
        centers = np.zeros((WIDTH, 3, 8), dtype=np.float32)  # bits index b-1; padded to 8 levels
        ncenters = np.zeros((WIDTH, 3), dtype=np.uint8)
        weighted_cost = np.zeros((WIDTH, 4), dtype=np.float64)  # indexed by bit count
        importance = np.maximum(0.0, np.sum((u.T @ gram_blocks[h].astype(np.float32)) * u.T, axis=1))
        for j in range(WIDTH):
            for bits in (1, 2, 3):
                c = lloyd_centers_1d(y[:, j], bits)
                c = bf16_round_np(c).astype(np.float32)
                centers[j, bits - 1, :len(c)] = c
                ncenters[j, bits - 1] = len(c)
            # bit count zero reconstructs the shared coefficient mean, which is zero by construction.
            for bits in (0, 1, 2, 3):
                if bits == 0:
                    norm_err2 = y[:, j] ** 2
                else:
                    c = centers[j, bits - 1, : (1 << bits)]
                    q, _idx = quantize_values(y[:, j], c)
                    norm_err2 = (q - y[:, j]) ** 2
                mse_physical = float(np.mean(norm_err2 * scale * scale))
                weighted_cost[j, bits] = float(importance[j]) * mse_physical
        if allocation == "uniform1":
            alloc = np.ones(WIDTH, dtype=np.uint8)
        elif allocation == "mixed0123":
            alloc = allocate_bits_exact(weighted_cost, WIDTH)
        else:
            raise ValueError(allocation)
        codec["heads"].append({
            "mean": mean,
            "coef_mean": coef_mean,
            "matrix": u,
            "centers": centers,
            "ncenters": ncenters,
            "allocation": alloc,
            "importance": importance.astype(np.float32),
            "weighted_cost": weighted_cost,
        })
    return codec


def quantize_rows(rows: np.ndarray, head: int, codec: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return BF16-rounded decoded rows, per-row BF16 scale factors and quantized indices."""
    hc = codec["heads"][head]
    mean = hc["mean"]
    u = hc["matrix"]
    x = rows.astype(np.float32)
    centered = x - mean[None, :]
    z = centered @ u
    coef_mean = hc["coef_mean"]
    zc = z - coef_mean[None, :]
    scale = np.sqrt(np.mean(zc * zc, axis=1)) + 1e-20
    scale = bf16_round_np(scale).astype(np.float32)
    y = zc / scale[:, None]
    qy = np.zeros_like(y, dtype=np.float32)
    indices = np.zeros((len(rows), WIDTH), dtype=np.uint8)
    for j, bits in enumerate(hc["allocation"].tolist()):
        if bits == 0:
            continue
        centers = hc["centers"][j, bits - 1, : (1 << bits)]
        qv, idx = quantize_values(y[:, j], centers)
        qy[:, j] = qv
        indices[:, j] = idx
    zhat = qy * scale[:, None] + coef_mean[None, :]
    recon = zhat @ u.T + mean[None, :]
    return bf16_round_np(recon).astype(np.float32), scale, indices


def pack_indices(indices: np.ndarray, allocation: np.ndarray) -> bytes:
    """MSB-first fixed-order bitpacking of one row's indices; exactly sum(allocation) bits."""
    out = bytearray((int(allocation.sum()) + 7) // 8)
    bitpos = 0
    for idx, bits in zip(indices.tolist(), allocation.tolist()):
        if bits == 0:
            continue
        if idx >= (1 << bits):
            raise ValueError("index does not fit allocation")
        for bit in range(bits - 1, -1, -1):
            if (idx >> bit) & 1:
                out[bitpos // 8] |= 1 << (7 - bitpos % 8)
            bitpos += 1
    if bitpos != int(allocation.sum()):
        raise AssertionError("bit count mismatch")
    return bytes(out)


def unpack_indices(payload: bytes, allocation: np.ndarray) -> np.ndarray:
    bitpos = 0
    out = np.zeros(WIDTH, dtype=np.uint8)
    for j, bits in enumerate(allocation.tolist()):
        val = 0
        for _ in range(bits):
            bit = (payload[bitpos // 8] >> (7 - bitpos % 8)) & 1
            val = (val << 1) | bit
            bitpos += 1
        out[j] = val
    if bitpos != int(allocation.sum()):
        raise AssertionError("bit count mismatch")
    return out


def pack_row_payload(scale: float, indices: np.ndarray, allocation: np.ndarray) -> bytes:
    """Byte-aligned random-access row payload: 2-byte little-endian BF16 scale + exactly 128 index bits."""
    if int(allocation.sum()) != WIDTH:
        raise ValueError("fixed random-access payload requires exactly 128 index bits")
    scale_u16 = int(float_to_bf16_bits(np.array([scale], dtype=np.float32))[0])
    return scale_u16.to_bytes(2, "little") + pack_indices(indices, allocation)


def unpack_row_payload(payload: bytes, allocation: np.ndarray) -> tuple[float, np.ndarray]:
    if len(payload) != 18:
        raise ValueError("row payload must be exactly 18 bytes")
    scale_u16 = np.frombuffer(payload[:2], dtype="<u2")
    scale = float(bf16_bits_to_float(scale_u16)[0])
    return scale, unpack_indices(payload[2:], allocation)


def metadata_bytes(codec: dict) -> int:
    total = 64  # format header/magic/version/row-width constants
    total += HEADS * 8  # uint64 row-start offset per head
    total += HEADS * 8  # uint64 row-count/vocab size per head
    if codec.get("transform") != "identity":
        total += HEADS * WIDTH * WIDTH * 2  # BF16 orthogonal matrices; identity is implicit
    total += HEADS * WIDTH * 2  # BF16 original-space means
    total += HEADS * WIDTH * 2  # BF16 transformed-coefficient means
    total += HEADS * WIDTH  # one byte per dimension allocation (values 0..3)
    for hc in codec["heads"]:
        for bits in hc["allocation"]:
            if bits:
                total += (1 << int(bits)) * 2
    return int(total)
