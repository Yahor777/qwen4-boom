#!/usr/bin/env python3
"""FWHT-KV validation harness (TurboQuant-algorithm, CPU reference).

Gate harness for deciding v13 integration. Measures, on REAL captured tensors:
  1. vector reconstruction distortion (relFroMSE, cosine)
  2. attention-logit error vs fp16 reference
  3. QSA selection fidelity: top-k overlap when indexer keys are fwht-compressed
     (selection corruption is the nonlinear, safety-critical failure mode)
  4. attention-output error with softmax over a cache (optional, needs V)

Input formats:
  --keys npy file [n, dim] fp32/fp16 indexer or attention keys
  --queries npy file [m, dim] matched queries (optional; logit-error eval)
  --values npy file [n, dim] attention values (optional; output-error eval)
Reference data source: production indexer capture qcap files (coordinator VM
/home/ubuntu/boom_raw_artifacts_b65086/production_indexer_capture/, sha-pinned
in PRODUCTION_INDEXER_DECODE_CAPTURE_MANIFEST.json) or attention KV dumps.

Self-test mode (--selftest) uses synthetic gaussian+outlier data and validates
harness plumbing only; it is NOT a quality gate.
"""
import numpy as np, argparse, json, hashlib, sys, time

LM = {
 2: np.array([-1.51041761,-0.45278003,0.45278003,1.51041761], dtype=np.float32),
 3: np.array([-2.15194570,-1.34390928,-0.75600528,-0.24509418,0.24509418,0.75600528,1.34390928,2.15194570], dtype=np.float32),
 4: np.array([-2.73257611,-2.06900201,-1.61803086,-1.25621657,-0.94232780,-0.65674936,-0.38804214,-0.12839293,0.12839293,0.38804214,0.65674936,0.94232780,1.25621657,1.61803086,2.06900201,2.73257611], dtype=np.float32),
}

def fwht(x):
    # x: [..., n] with n power of two; orthonormal, self-inverse
    n = x.shape[-1]
    y = x.copy()
    h = 1
    while h < n:
        y = y.reshape(-1, n // (2*h), 2, h)
        a = y[..., 0, :].copy(); b = y[..., 1, :].copy()
        y[..., 0, :] = a + b; y[..., 1, :] = a - b
        y = y.reshape(*x.shape)
        h *= 2
    return y / np.sqrt(n)

def encode(x, bits):
    # x: [n, dim] -> rotated quantized representation; per-128-block scale
    n, dim = x.shape
    assert dim % 128 == 0, 'dim must be multiple of 128'
    cb = LM[bits]; ncb = len(cb)
    xr = fwht(x.reshape(n, dim // 128, 128).astype(np.float32))
    scale = np.sqrt((xr**2).sum(-1) / 128.0) + 1e-12   # rms of rotated block
    z = xr / scale[..., None]
    # nearest codebook index per coordinate
    d = np.abs(z[..., None] - cb.reshape(1,1,1,ncb))
    idx = d.argmin(-1).astype(np.uint8)
    return idx, scale.astype(np.float32)

def decode(idx, scale, bits):
    cb = LM[bits]
    xr = cb[idx] * scale[..., None]
    n = idx.shape[0]; dim = idx.shape[1] * 128
    return fwht(xr.astype(np.float32)).reshape(n, dim)

def bytes_per_vector(dim, bits):
    return dim * bits / 8 + 2 * (dim // 128)  # packed indices + fp16 scales

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--keys'); ap.add_argument('--queries'); ap.add_argument('--values')
    ap.add_argument('--bits', type=int, default=3)
    ap.add_argument('--topk', type=int, default=2048)
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--out')
    args = ap.parse_args()

    if args.selftest:
        rng = np.random.default_rng(7)
        keys = rng.standard_normal((4096, 128), dtype=np.float32)
        hot = np.arange(128) % 8 < 2
        keys[:, hot] *= 12.0
        keys /= np.sqrt((keys**2).mean(-1, keepdims=True))  # qk-norm-like
        queries = rng.standard_normal((64, 128), dtype=np.float32)
        queries /= np.sqrt((queries**2).mean(-1, keepdims=True))
        values = None
        mode = 'SELFTEST_SYNTHETIC_NOT_A_QUALITY_GATE'
    else:
        keys = np.load(args.keys).astype(np.float32)
        queries = np.load(args.queries).astype(np.float32) if args.queries else None
        values = np.load(args.values).astype(np.float32) if args.values else None
        mode = 'real tensors'
    n, dim = keys.shape
    idx, scale = encode(keys, args.bits)
    keysr = decode(idx, scale, args.bits)

    res = {
      'schema': 'qwen4boom.fwht-validation.v1', 'mode': mode, 'bits': args.bits,
      'n_keys': int(n), 'dim': int(dim),
      'compressed_bytes_per_vector': bytes_per_vector(dim, args.bits),
      'fp16_bytes_per_vector': dim * 2,
      'compression_vs_fp16': round(dim * 2 / bytes_per_vector(dim, args.bits), 3),
      'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    err = keysr - keys
    res['vector'] = {
      'relFroMSE': float((err**2).sum() / (keys**2).sum()),
    }
    res['vector']['cosine_mean'] = float((((keys*keysr).sum(-1))/(np.linalg.norm(keys,axis=1)*np.linalg.norm(keysr,axis=1)+1e-12)).mean())
    res['vector']['cosine_p05'] = float(np.percentile(((keys*keysr).sum(-1))/(np.linalg.norm(keys,axis=1)*np.linalg.norm(keysr,axis=1)+1e-12), 5))

    if queries is not None:
        inv_d = 1.0/np.sqrt(dim)
        ref = (queries @ keys.T) * inv_d       # [m, n]
        new = (queries @ keysr.T) * inv_d
        lerr = new - ref
        res['logits'] = {
          'err_meanabs': float(np.abs(lerr).mean()),
          'err_p99abs': float(np.percentile(np.abs(lerr), 99)),
          'ref_std': float(ref.std()),
          'err_over_refstd': float(np.abs(lerr).mean() / (ref.std()+1e-12)),
        }
        # selection fidelity: per-query top-k overlap fp16 vs compressed scoring
        k = min(args.topk, n)
        overlaps = []
        for qi in range(ref.shape[0]):
            ta = np.argpartition(-ref[qi], k-1)[:k]
            tb = np.argpartition(-new[qi], k-1)[:k]
            overlaps.append(len(set(ta.tolist()) & set(tb.tolist())) / k)
        res['selection'] = {
          'topk': int(k), 'overlap_mean': float(np.mean(overlaps)),
          'overlap_p05': float(np.percentile(overlaps, 5)),
          'overlap_min': float(np.min(overlaps)),
          'gate_note': 'QSA correctness depends on selection: overlap < ~0.95 means silently different attended context; this is the primary integration gate',
        }
    if values is not None:
        idxv, scalev = encode(values, args.bits)
        valsr = decode(idxv, scalev, args.bits)
        inv_d = 1.0/np.sqrt(dim)
        outs_err = []; cos = []
        for qi in range(queries.shape[0]):
            la = (queries[qi] @ keys.T) * inv_d; lb = (queries[qi] @ keysr.T) * inv_d
            wa = np.exp(la - la.max()); wa /= wa.sum()
            wb = np.exp(lb - lb.max()); wb /= wb.sum()
            oa = wa @ values; ob = wb @ valsr
            outs_err.append(np.sqrt(((oa-ob)**2).sum()/((oa**2).sum()+1e-12)))
            cos.append(float(oa@ob/(np.linalg.norm(oa)*np.linalg.norm(ob)+1e-12)))
        res['attention_output'] = {'relL2_mean': float(np.mean(outs_err)), 'cos_mean': float(np.mean(cos))}

    s = json.dumps(res, indent=1)
    res['note'] = 'PASS/FAIL is a judgment call against BF16-quality contract; harness reports measurements only'
    s = json.dumps(res, indent=1)
    if args.out:
        open(args.out, 'w').write(s)
    print(s)
    print('sha256:', hashlib.sha256(s.encode()).hexdigest()[:16], file=sys.stderr)

if __name__ == '__main__':
    main()
