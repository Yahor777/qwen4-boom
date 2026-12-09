"""Faithful CPU ports of llama-modchip Signed-Q2_0 and VQ3_64 row formats.

Source semantics: synchopate/llama-modchip v4.1.0 patch and pinned upstream
llama.cpp 017c3a785 quantize/dequantize reference code. These are research
ports for bounded rows; published external quality numbers are not reused here.
"""
from __future__ import annotations

import numpy as np

VQ3_G = np.float32(8.6373016238e-03)
VQ3_CODEBOOK = np.array([[-24, -19, -24], [-37, -20, -123], [-41, -18, 18], [23, -6, 27], [29, -15, -65], [-3, 4, 0], [-59, -25, 72], [-68, -13, -66], [11, -54, -122], [-84, -5, 30], [35, -51, 51], [-19, 8, 50], [54, 9, 62], [12, -74, -55], [-41, -73, -34], [16, 46, 19], [-62, -70, -111], [69, -14, 116], [-65, -73, 20], [70, 11, 12], [75, -2, -40], [55, 43, -65], [-6, 62, -121], [-47, 32, 16], [73, -64, 65], [-22, 67, 121], [62, 61, -9], [5, 80, -18], [-123, -46, 55], [-119, -58, -56], [-24, -120, -122], [-57, 48, -72], [-125, -52, -3], [-30, 77, 27], [-19, -126, -11], [43, -118, -118], [-56, 69, -22], [52, -122, 119], [120, 6, -116], [123, -22, -59], [124, -26, 115], [127, 4, -10], [-97, -121, -34], [119, 46, -48], [117, 54, -115], [7, 117, 76], [9, 120, 26], [-122, -113, 102], [-123, -114, 19], [5, 124, -58], [51, 122, -8], [100, -123, 51], [114, -111, -62], [62, 123, 52], [-56, 119, -59], [-122, 6, -31], [-123, 8, 120], [-121, 40, -121], [122, -120, -3], [-127, 1, 15], [114, 114, 111], [121, 114, 28], [-114, 97, 118], [-119, 116, 48], [5, -19, 75], [16, -14, 126], [10, 8, -122], [-18, -41, -70], [18, -35, -16], [-13, -51, 18], [-37, -47, 123], [29, 16, -25], [-15, 8, -63], [-15, 14, 120], [-19, -71, 69], [-75, -42, -18], [31, -64, 121], [60, -2, -118], [-15, 37, -26], [1, 49, 66], [20, -81, 0], [43, 42, 120], [66, -41, 8], [63, -53, -98], [4, 58, -67], [63, -62, -38], [-115, -30, -124], [-108, -47, 118], [53, 59, -124], [-54, 31, -125], [58, 65, 56], [-62, 19, 123], [-5, -119, 115], [-66, 13, -23], [-24, -121, 38], [-31, -120, -66], [-61, -113, 118], [-63, 46, 65], [30, -121, 48], [35, -124, -54], [118, -18, 34], [-76, -122, 46], [56, -122, -4], [118, 26, 62], [122, -48, -117], [115, 44, 120], [122, -56, -12], [38, 112, 124], [-113, -115, -109], [124, -70, 44], [121, 55, 14], [63, 110, -59], [25, 123, -120], [-47, 113, -121], [-24, 124, -9], [116, -106, 119], [-51, 117, 60], [-40, 124, 122], [114, -118, -124], [-115, 55, 13], [-124, 4, -76], [-124, 26, 64], [-74, 117, 8], [-119, 59, -46], [110, 120, -115], [121, 116, -38], [-115, 114, -106], [-122, 121, -25]], dtype=np.int8)


def roundf32(x: np.ndarray) -> np.ndarray:
    # C roundf: nearest integer, halfway cases away from zero.  Do not implement
    # as floor(abs(x)+0.5): float32 addition can round 0.49999997+0.5 to 1.0.
    ax = np.abs(x)
    lo = np.floor(ax)
    return np.sign(x) * (lo + (ax - lo >= np.float32(0.5)))


def fp16_bits(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h = x.astype(np.float16)
    return h.astype(np.float32), h.view(np.uint16)


def quantize_signed_q2_0(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize width-128 rows as two 64-weight upstream Q2_0 blocks."""
    x = rows.astype(np.float32).reshape(len(rows), 2, 64)
    packed = np.zeros((len(rows), 2, 18), dtype=np.uint8)
    out = np.zeros_like(x)
    for b in range(2):
        xb = x[:, b, :]
        d = np.max(np.abs(xb), axis=1).astype(np.float32)
        dq, bits16 = fp16_bits(d)
        inv = np.zeros_like(d, dtype=np.float32)
        np.divide(np.float32(1.0), d, out=inv, where=d > 0)
        q = roundf32(xb * inv[:, None]).astype(np.int32) + 1
        q = np.clip(q, 0, 3).astype(np.uint8)
        qs = np.zeros((len(rows), 16), dtype=np.uint8)
        for j in range(64):
            qs[:, j // 4] |= (q[:, j] << ((j % 4) * 2)).astype(np.uint8)
        packed[:, b, 0] = bits16 & 0xFF
        packed[:, b, 1] = (bits16 >> 8) & 0xFF
        packed[:, b, 2:] = qs
        out[:, b, :] = (q.astype(np.int32) - 1).astype(np.float32) * dq[:, None]
    return packed, out.reshape(len(rows), 128)


def dequantize_signed_q2_0(packed: np.ndarray) -> np.ndarray:
    p = packed.reshape(len(packed), -1, 18)
    out = np.zeros((len(packed), p.shape[1], 64), dtype=np.float32)
    for b in range(p.shape[1]):
        u = p[:, b, 0].astype(np.uint16) | (p[:, b, 1].astype(np.uint16) << 8)
        d = u.view(np.float16).astype(np.float32)
        qs = p[:, b, 2:]
        for j in range(64):
            q = ((qs[:, j // 4] >> ((j % 4) * 2)) & 3).astype(np.int32)
            out[:, b, j] = (q - 1).astype(np.float32) * d
    return out.reshape(len(packed), -1)


def quantize_vq3_64(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized port of llama-modchip quantize_row_vq3_64_ref for width128 rows."""
    x0 = rows.astype(np.float32).reshape(len(rows), 2, 64)
    nr = len(rows)
    packed = np.zeros((nr, 2, 24), dtype=np.uint8)
    cb = VQ3_CODEBOOK.astype(np.float32) * VQ3_G
    cb2 = cb * cb
    arange128 = np.arange(128, dtype=np.int32)[None, :]
    for bi in range(2):
        xb = x0[:, bi, :]
        sub = xb.reshape(nr, 8, 8)
        sub_amax = np.max(np.abs(sub), axis=2) * np.float32(0.88)
        blk_amax = np.max(sub_amax, axis=1)
        d, bits16 = fp16_bits((blk_amax / np.float32(9.0)).astype(np.float32))
        live = d > np.float32(1e-30)
        m = np.clip(roundf32(sub_amax / np.maximum(d[:, None], np.float32(1e-30))), 2.0, 9.0).astype(np.float32)
        idx22 = np.zeros((nr, 22), dtype=np.uint8)
        w_rec = np.zeros((nr, 64), dtype=np.float32)
        for iteration in range(3):
            eff = np.repeat((d[:, None] * m).astype(np.float32), 8, axis=1).reshape(nr, 64)
            for j in range(20):
                w0, w1, w2 = xb[:, j], xb[:, j + 22], xb[:, j + 44]
                s0, s1, s2 = eff[:, j], eff[:, j + 22], eff[:, j + 44]
                dist = ((s0 * s0)[:, None] * cb2[None, :, 0] + (s1 * s1)[:, None] * cb2[None, :, 1] + (s2 * s2)[:, None] * cb2[None, :, 2]
                        - np.float32(2.0) * ((w0 * s0)[:, None] * cb[None, :, 0] + (w1 * s1)[:, None] * cb[None, :, 1] + (w2 * s2)[:, None] * cb[None, :, 2]))
                best = np.argmin(dist, axis=1).astype(np.uint8)
                idx22[:, j] = best
                w_rec[:, j] = cb[best, 0]
                w_rec[:, j + 22] = cb[best, 1]
                w_rec[:, j + 44] = cb[best, 2]
            s7u3 = (roundf32(m[:, 7] - np.float32(2.0)).astype(np.int32)) & 0x7
            for u in range(2):
                j = 20 + u
                bit_half = (s7u3 >> (u + 1)) & 1
                w0, w1 = xb[:, j], xb[:, j + 22]
                s0, s1 = eff[:, j], eff[:, j + 22]
                dist = ((s0 * s0)[:, None] * cb2[None, :, 0] + (s1 * s1)[:, None] * cb2[None, :, 1]
                        - np.float32(2.0) * ((w0 * s0)[:, None] * cb[None, :, 0] + (w1 * s1)[:, None] * cb[None, :, 1]))
                lo = bit_half[:, None] * 64
                invalid = (arange128 < lo) | (arange128 >= lo + 64)
                dist = np.where(invalid, np.float32(1e30), dist)
                best = np.argmin(dist, axis=1).astype(np.uint8)
                idx22[:, j] = best
                w_rec[:, j] = cb[best, 0]
                w_rec[:, j + 22] = cb[best, 1]
            if iteration < 2:
                wr = w_rec.reshape(nr, 8, 8)
                # Keep the exact sequential float32 accumulation order of the C loops.
                wq = np.zeros((nr, 8), dtype=np.float32)
                qq = np.zeros((nr, 8), dtype=np.float32)
                for jj in range(8):
                    wq += sub[:, :, jj] * wr[:, :, jj]
                    qq += wr[:, :, jj] * wr[:, :, jj]
                upd = roundf32(wq / np.maximum(d[:, None] * qq, np.float32(1e-30)))
                m = np.where((qq > 0) & live[:, None], np.clip(upd, 2.0, 9.0), m).astype(np.float32)
        svals = (roundf32(m - np.float32(2.0)).astype(np.uint32) & 0x7)
        s24 = np.zeros(nr, dtype=np.uint32)
        for s in range(8):
            s24 |= svals[:, s] << (3 * s)
        qs = np.zeros((nr, 22), dtype=np.uint8)
        for k in range(22):
            msb = ((s24 >> k) & 1).astype(np.uint8)
            qs[:, k] = (idx22[:, k] & 0x7F) | (msb << 7)
        qs[~live] = 0
        bits16 = np.where(live, bits16, np.zeros_like(bits16))
        packed[:, bi, 0] = bits16 & 0xFF
        packed[:, bi, 1] = (bits16 >> 8) & 0xFF
        packed[:, bi, 2:] = qs
    return packed, dequantize_vq3_64(packed)


def dequantize_vq3_64(packed: np.ndarray) -> np.ndarray:
    p = packed.reshape(len(packed), -1, 24)
    nr, nb = p.shape[:2]
    out = np.zeros((nr, nb, 64), dtype=np.float32)
    shifts = (3 * np.arange(8, dtype=np.uint32))[None, :]
    cb = VQ3_CODEBOOK.astype(np.float32)
    for b in range(nb):
        u = p[:, b, 0].astype(np.uint16) | (p[:, b, 1].astype(np.uint16) << 8)
        d = u.view(np.float16).astype(np.float32) * VQ3_G
        qs = p[:, b, 2:]
        s24 = np.zeros(nr, dtype=np.uint32)
        for j in range(22):
            s24 |= ((qs[:, j] & 0x80).astype(np.uint32) >> 7) << j
        s24 |= ((qs[:, 20] >> 6).astype(np.uint32) & 1) << 22
        s24 |= ((qs[:, 21] >> 6).astype(np.uint32) & 1) << 23
        mult = ((s24[:, None] >> shifts) & 0x7) + 2
        eff = np.repeat((d[:, None] * mult.astype(np.float32)).astype(np.float32), 8, axis=1).reshape(nr, 64)
        for j in range(20):
            c = qs[:, j] & 0x7F
            out[:, b, j] = cb[c, 0] * eff[:, j]
            out[:, b, j + 22] = cb[c, 1] * eff[:, j + 22]
            out[:, b, j + 44] = cb[c, 2] * eff[:, j + 44]
        for j in range(20, 22):
            c = qs[:, j] & 0x7F
            out[:, b, j] = cb[c, 0] * eff[:, j]
            out[:, b, j + 22] = cb[c, 1] * eff[:, j + 22]
    return out.reshape(len(packed), -1)
