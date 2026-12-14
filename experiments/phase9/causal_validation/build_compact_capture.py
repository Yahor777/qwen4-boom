#!/usr/bin/env python3
"""Build compact aligned capture and offline PLE internal causal metrics."""

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")
OUT = ROOT / "results/phase9/causal_validation"
CAPTURE_OUT = ROOT / "results/phase9/causal_validation/compact_capture"
CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
PLE_GGUF = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
CORPUS8 = ROOT / "data/phase8/independent_domains/phase8_balanced_corpus.txt"
TOKPATH = Path("/home/ubuntu/data/qwen_tokenizer/tokenizer-compat/tokenizer.json")
DUMP = Path("/home/ubuntu/data/phase7_actual/activation_dump_l10")
P8DATA = Path("/home/ubuntu/data/phase8_reference")
P9DATA = Path("/home/ubuntu/data/phase9_causal")
TOKENWISE = ROOT / "results/phase8/reference_correct/TOKENWISE_LOGITS_QUALITY.csv"
WIDTH = 2048
LAYER = 10
DOMAINS8 = ["english", "russian", "python_code", "math", "json_tool", "javascript", "polish"]
CENTERS1 = np.array([-0.8020263314247131, 0.7969827055931091], dtype=np.float32)
MULT = [23703573157769, 20109073645365, 8052911324071]
HEAD_OFFSETS = np.array([0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747], dtype=np.uint64)
HEAD_VOCABS = np.array([10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339], dtype=np.uint64)
PLE_EOS = 248044


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance_hash(path):
    h = sha256_file(path)
    return "sha256:" + ":".join(h[i:i+8] for i in range(0, 64, 8))


def bf16_round_scalar(x):
    bits = np.array([x], dtype=np.float32).view(np.uint32).copy()
    bits = (bits + ((bits >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7fff)) & np.uint32(0xffff0000)
    return float(bits.view(np.float32)[0])


def bf16_u16_to_f32(arr):
    return (arr.astype(np.uint32) << 16).view(np.float32)


def scalar1_quantize_rows(exact):
    out = exact.astype(np.float32, copy=True)
    scales = np.empty(exact.shape[0], dtype=np.float32)
    boundary = float((CENTERS1[0] + CENTERS1[1]) * 0.5)
    for i in range(exact.shape[0]):
        r = out[i]
        ss = 0.0
        for x in r:
            ss += float(x) * float(x)
        scale = bf16_round_scalar(float(np.sqrt(ss / 128.0)) + 1e-20)
        scales[i] = scale
        idx = (r / scale >= boundary).astype(np.int32)
        vals = CENTERS1[idx] * scale
        for j, x in enumerate(vals):
            r[j] = bf16_round_scalar(float(x))
    return out, scales


def load_ids(path):
    lines = path.with_suffix(".csv").read_text().splitlines()
    ne0, ne1, nb0, nb1 = map(int, lines[1].split(","))
    raw = np.fromfile(path, dtype=np.uint8)
    out = np.empty((ne1, ne0), dtype=np.int32)
    for row in range(ne1):
        for idx in range(ne0):
            out[row, idx] = np.frombuffer(raw[row * nb1 + idx * nb0:row * nb1 + idx * nb0 + 4], dtype=np.int32)[0]
    return out


def corpus_order_expert_arrays():
    xnp_raw = np.array(np.memmap(DUMP / f"blk_{LAYER}_ffn_gate_exps_weight.bin", dtype=np.float32, mode="r").reshape(-1, WIDTH))
    ids_raw = np.concatenate([load_ids(DUMP / f"blk_{LAYER}_ffn_gate_exps_weight_ids_chunk{i}.bin") for i in range(5)], axis=0)
    raw_to_pos = []
    for chunk in range(5):
        for row in range(512):
            if chunk < 4:
                seq = row // 128
                raw_to_pos.append(seq * 512 + chunk * 128 + (row % 128))
            else:
                raw_to_pos.append(2048 + row)
    raw_to_pos = np.array(raw_to_pos, dtype=np.int64)
    xnp = np.empty_like(xnp_raw)
    ids = np.empty_like(ids_raw)
    xnp[raw_to_pos] = xnp_raw
    ids[raw_to_pos] = ids_raw
    return xnp, ids


def selected_positions(chunks=5):
    locals_ = list(range(256, 497, 16)) + [509, 510]
    return np.array(sorted(base + local for base in range(0, chunks * 512, 512) for local in locals_), dtype=np.int32)


def load_native_mixture(npos):
    bin_path = P8DATA / "native_capture/native_moe_out_l10.f32"
    raw = np.fromfile(bin_path, dtype=np.float32).reshape(-1, WIDTH)
    rows = []
    with Path(str(bin_path) + ".csv").open() as f:
        for row in csv.DictReader(f):
            rows.append(int(row["global_pos"]))
    out = np.empty((npos, WIDTH), dtype=np.float32)
    for i, pos in enumerate(rows):
        out[pos] = raw[i]
    return out


def load_delta(name, npos):
    path = P8DATA / f"{name}_replacement_delta_l10.f32"
    return np.fromfile(path, dtype=np.float32).reshape(npos, WIDTH)


def downstream_summary(path):
    meta = []
    with Path(str(path) + ".csv").open() as f:
        for row in csv.DictReader(f):
            meta.append(int(row["global_pos"]))
    raw = np.fromfile(path, dtype="<f4")
    nv = len(raw) // len(meta)
    top_ids = np.empty((len(meta), 8), dtype=np.int32)
    top_logprobs = np.empty((len(meta), 8), dtype=np.float32)
    entropy = np.empty(len(meta), dtype=np.float32)
    target_logprob = np.empty(len(meta), dtype=np.float32)
    target = {}
    tokpath = path.parent / "tokens.csv"
    with tokpath.open() as f:
        for row in csv.DictReader(f):
            target[int(row["global_pos"])] = int(row["target_token"])
    for i, pos in enumerate(meta):
        x = raw[i*nv:(i+1)*nv].astype(np.float64)
        m = np.max(x)
        e = np.exp(x - m)
        z = e.sum()
        lp = x - (m + np.log(z))
        order = np.argpartition(-x, 8)[:8]
        order = order[np.argsort(-x[order])]
        top_ids[i] = order
        top_logprobs[i] = lp[order]
        p = np.exp(lp)
        entropy[i] = float(-np.sum(p * lp))
        target_logprob[i] = lp[target[pos]]
    return np.array(meta, dtype=np.int32), top_ids, top_logprobs, entropy, target_logprob


def ple_row_ids(tokens):
    n = len(tokens)
    out = np.empty((n, 16), dtype=np.int32)
    ctx_out = np.empty((n, 3), dtype=np.int32)
    for pos in range(n):
        local = pos % 512
        ctx = [int(tokens[pos])]
        cut = False
        for s in (1, 2):
            t = PLE_EOS if cut or local - s < 0 else int(tokens[pos - s])
            cut = cut or t == PLE_EOS
            ctx.append(PLE_EOS if cut else t)
        ctx_out[pos] = ctx
        vals = []
        for ngram in (2, 3):
            mixed = np.uint64(ctx[0]) * np.uint64(MULT[0])
            for j in range(1, ngram):
                mixed ^= np.uint64(ctx[j]) * np.uint64(MULT[j])
            base = (ngram - 2) * 8
            for g in range(8):
                h = base + g
                vals.append(int((mixed % HEAD_VOCABS[h]) + HEAD_OFFSETS[h]))
        out[pos] = vals
    return out, ctx_out


def rel_l2(a, b, axis=1):
    return np.linalg.norm(a - b, axis=axis) / np.maximum(np.linalg.norm(a, axis=axis), 1e-20)


def cosine(a, b, axis=1):
    return np.sum(a*b, axis=axis) / np.maximum(np.linalg.norm(a, axis=axis) * np.linalg.norm(b, axis=axis), 1e-20)


def percentile(v, q):
    return float(np.percentile(v, q))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CAPTURE_OUT.mkdir(parents=True, exist_ok=True)
    xnp, ids = corpus_order_expert_arrays()
    pos = selected_positions()
    native = load_native_mixture(xnp.shape[0])
    deltas = {
        "bf16_expert": load_delta("bf16_expert", xnp.shape[0]),
        "actual_qmoe": load_delta("actual_qmoe", xnp.shape[0]),
        "direct_int4": load_delta("direct_int4", xnp.shape[0]),
    }
    quality = {}
    with TOKENWISE.open() as f:
        for row in csv.DictReader(f):
            if row["candidate_id"] in ("actual_qmoe_replacement", "direct_int4_replacement", "bf16_expert_replacement"):
                quality[(row["candidate_id"], int(row["token_position"]))] = float(row["kl"])

    t0 = time.perf_counter()
    from gguf import GGUFReader
    core_reader = GGUFReader(str(CORE))
    tm = {t.name: t for t in core_reader.tensors}
    router_core = np.array(tm[f"blk.{LAYER}.ffn_gate_inp.weight"].data, dtype=np.float32)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    router = torch.tensor(router_core, device=dev)
    xt = torch.tensor(xnp, device=dev)
    logits = xt @ router.T
    logits = logits - logits.max(dim=1, keepdim=True).values
    p = torch.exp(logits); p = p / p.sum(dim=1, keepdim=True).clamp_min(1e-30)
    top = torch.topk(p, 8, dim=1)
    full_order_ids = top.indices.cpu().numpy().astype(np.int16)
    full_order_probs_raw = top.values.cpu().numpy().astype(np.float32)
    full_order_probs_norm = (full_order_probs_raw / full_order_probs_raw.sum(axis=1, keepdims=True)).astype(np.float16)
    srt = torch.sort(p, dim=1, descending=True).values
    ent = (-(p * torch.log(p.clamp_min(1e-30))).sum(dim=1) / torch.log(torch.tensor(256.0, device=dev))).cpu().numpy()
    router_stats = np.column_stack([
        srt[:, 0].cpu().numpy(),
        (srt[:, 0] - srt[:, 1]).cpu().numpy(),
        ent,
        srt[:, :8].sum(dim=1).cpu().numpy(),
    ]).astype(np.float32)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    router_wall = time.perf_counter() - t0

    domains_expert = np.array(["unknown"] * len(pos), dtype=object)
    with TOKENWISE.open() as f:
        domain_by_pos = {}
        for row in csv.DictReader(f):
            if row["candidate_id"] == "actual_qmoe_replacement":
                domain_by_pos[int(row["token_position"])] = row["domain"]
    domains_expert = np.array([domain_by_pos.get(int(p0), "unknown") for p0 in pos], dtype=object)

    ds = {}
    for arm in ("native_iq3", "bf16_expert", "qmoe", "direct_int4"):
        ds[arm] = downstream_summary(P9DATA / "bf16_replacement" / arm / "selected_logits.f32")

    capture_path = CAPTURE_OUT / "layer10_expert_compact_capture.npz"
    np.savez_compressed(
        capture_path,
        positions=pos,
        sequence_id=(pos // 512).astype(np.int16),
        local_position=(pos % 512).astype(np.int16),
        domain=domains_expert,
        hidden_inputs_to_routed_experts_f16=xnp[pos].astype(np.float16),
        captured_top8_ids=ids[pos].astype(np.int16),
        recomputed_top8_ids=full_order_ids[pos],
        recomputed_top8_probs_raw_f16=full_order_probs_raw[pos].astype(np.float16),
        recomputed_top8_probs_normalized_f16=full_order_probs_norm[pos],
        router_stats_top1_margin_entropy_top8mass=router_stats[pos],
        ordered_routing_sequence_ids_all_positions=ids.astype(np.int16),
        ordered_routing_sequence_ids_recomputed_all_positions=full_order_ids,
        ordered_routing_sequence_probs_normalized_f16=full_order_probs_norm,
        native_iq3_mixture_output_f16=native[pos].astype(np.float16),
        bf16_mixture_output_f16=(native[pos] + deltas["bf16_expert"][pos]).astype(np.float16),
        bf16_replacement_delta_f32=deltas["bf16_expert"][pos],
        actual_qmoe_residual_delta_f32=deltas["actual_qmoe"][pos],
        direct_int4_residual_delta_f32=deltas["direct_int4"][pos],
        qmoe_per_token_kl=np.array([quality.get(("actual_qmoe_replacement", int(p0)), np.nan) for p0 in pos], dtype=np.float32),
        direct_int4_per_token_kl=np.array([quality.get(("direct_int4_replacement", int(p0)), np.nan) for p0 in pos], dtype=np.float32),
        bf16_replacement_per_token_kl=np.array([quality.get(("bf16_expert_replacement", int(p0)), np.nan) for p0 in pos], dtype=np.float32),
        downstream_native_top_ids=ds["native_iq3"][1], downstream_native_top_logprobs=ds["native_iq3"][2], downstream_native_entropy=ds["native_iq3"][3], downstream_native_target_logprob=ds["native_iq3"][4],
        downstream_bf16_top_ids=ds["bf16_expert"][1], downstream_bf16_top_logprobs=ds["bf16_expert"][2], downstream_bf16_entropy=ds["bf16_expert"][3], downstream_bf16_target_logprob=ds["bf16_expert"][4],
        downstream_qmoe_top_ids=ds["qmoe"][1], downstream_qmoe_top_logprobs=ds["qmoe"][2], downstream_qmoe_entropy=ds["qmoe"][3], downstream_qmoe_target_logprob=ds["qmoe"][4],
        downstream_int4_top_ids=ds["direct_int4"][1], downstream_int4_top_logprobs=ds["direct_int4"][2], downstream_int4_entropy=ds["direct_int4"][3], downstream_int4_target_logprob=ds["direct_int4"][4],
    )

    # PLE rows, compact embeddings, and key/value causal metrics on the independent balanced corpus.
    tok = Tokenizer.from_file(str(TOKPATH))
    tokens8 = np.array(tok.encode(CORPUS8.read_text(encoding="utf-8"), add_special_tokens=False).ids, dtype=np.int32)
    rowids, ctx = ple_row_ids(tokens8)
    ple_pos = np.array(sorted(set(np.concatenate([np.arange(256, 497, 16) + d*512 for d in range(7)] + [np.array([509, 510]) + d*512 for d in range(7)]))), dtype=np.int32)
    ple_reader = GGUFReader(str(PLE_GGUF))
    table = ple_reader.tensors[0].data
    wanted_rows = np.unique(rowids[ple_pos].reshape(-1))
    rowmap = {int(r): i for i, r in enumerate(wanted_rows)}
    exact_rows = np.empty((len(wanted_rows), 128), dtype=np.float32)
    for i, rid in enumerate(wanted_rows):
        exact_rows[i] = bf16_u16_to_f32(table[int(rid)].view("<u2"))
    exact_emb = np.empty((len(ple_pos), WIDTH), dtype=np.float32)
    for pi, p0 in enumerate(ple_pos):
        exact_emb[pi] = np.concatenate([exact_rows[rowmap[int(r)]] for r in rowids[p0]])
    quant_emb = np.empty_like(exact_emb)
    scales = np.empty((len(ple_pos), 16), dtype=np.float32)
    for pi in range(len(ple_pos)):
        rows = exact_emb[pi].reshape(16, 128)
        qrows, sc = scalar1_quantize_rows(rows)
        quant_emb[pi] = qrows.reshape(-1)
        scales[pi] = sc

    key_u16 = tm["blk.1.ple_key.weight"].data.view("<u2").reshape(8192, 2048)
    value_u16 = tm["blk.1.ple_value.weight"].data.view("<u2").reshape(2048, 2048)
    wk = torch.tensor(bf16_u16_to_f32(key_u16), device=dev)
    wv = torch.tensor(bf16_u16_to_f32(value_u16), device=dev)
    xe = torch.tensor(exact_emb, device=dev)
    xq = torch.tensor(quant_emb, device=dev)
    t1 = time.perf_counter()
    key_exact = (xe @ wk.T).cpu().numpy(); key_quant = (xq @ wk.T).cpu().numpy()
    value_exact = (xe @ wv.T).cpu().numpy(); value_quant = (xq @ wv.T).cpu().numpy()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    projection_wall = time.perf_counter() - t1

    internal_rows = []
    emb_rel = rel_l2(exact_emb, quant_emb)
    key_rel = rel_l2(key_exact, key_quant)
    key_cos = cosine(key_exact, key_quant)
    value_rel = rel_l2(value_exact, value_quant)
    value_cos = cosine(value_exact, value_quant)
    for i, p0 in enumerate(ple_pos):
        internal_rows.append({
            "global_pos": int(p0), "domain": DOMAINS8[int(p0)//512], "local_pos": int(p0%512),
            "embedding_relative_l2": float(emb_rel[i]),
            "key_relative_l2": float(key_rel[i]), "key_cosine": float(key_cos[i]),
            "value_relative_l2": float(value_rel[i]), "value_cosine": float(value_cos[i]),
        })
    with (OUT / "PLE_INTERNAL_METRICS.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(internal_rows[0].keys()))
        w.writeheader(); w.writerows(internal_rows)

    gate_exact = np.fromfile(P9DATA / "gate/exact_exact.f32", dtype=np.float32)
    gate_quant = np.fromfile(P9DATA / "gate/quantized_exact.f32", dtype=np.float32)
    n_gate = min(len(gate_exact), len(gate_quant))
    gd = np.abs(gate_exact[:n_gate] - gate_quant[:n_gate])
    gate_metrics = {
        "raw_value_count_exact": int(len(gate_exact)), "raw_value_count_quantized": int(len(gate_quant)), "compared_count": int(n_gate),
        "mean_abs_change": float(np.mean(gd)), "p90_abs_change": percentile(gd, 90), "p99_abs_change": percentile(gd, 99), "max_abs_change": float(np.max(gd)),
        "fraction_abs_change_gt_0.01": float(np.mean(gd > 0.01)), "fraction_abs_change_gt_0.1": float(np.mean(gd > 0.1)),
        "raw_order_note": "gate tensors are compared in identical runtime invocation order; two extra raw values beyond 3584*4 are retained but not position-attributed",
    }
    (OUT / "PLE_GATE_METRICS.json").write_text(json.dumps(gate_metrics, indent=2) + "\n")

    ple_capture = CAPTURE_OUT / "ple_independent_compact_capture.npz"
    np.savez_compressed(
        ple_capture,
        all_positions=np.arange(len(tokens8), dtype=np.int32),
        sequence_id=(np.arange(len(tokens8)) // 512).astype(np.int16),
        local_position=(np.arange(len(tokens8)) % 512).astype(np.int16),
        domain=np.array([DOMAINS8[min(i//512, 6)] for i in range(len(tokens8))], dtype=object),
        token_ids=tokens8,
        ple_context_tokens=ctx,
        ple_row_ids=rowids,
        selected_positions=ple_pos,
        selected_exact_embedding_f16=exact_emb.astype(np.float16),
        selected_scalar1_embedding_f16=quant_emb.astype(np.float16),
        selected_scalar1_scales=scales,
        selected_key_exact_f16=key_exact.astype(np.float16),
        selected_key_quantized_f16=key_quant.astype(np.float16),
        selected_value_exact_f16=value_exact.astype(np.float16),
        selected_value_quantized_f16=value_quant.astype(np.float16),
        gate_exact_raw=gate_exact,
        gate_quantized_key_raw=gate_quant,
    )

    manifest = {
        "classification": "MEASURED compact aligned capture; positions and provenance are exact, but tensors stored with f16 suffix are dtype-converted analysis copies rather than bit-exact FP32/BF16 values; this is not complete model data",
        "artifacts": {
            "layer10_expert_compact_capture_npz": {"path": str(capture_path), "sha256": sha256_file(capture_path), "bytes": capture_path.stat().st_size},
            "ple_independent_compact_capture_npz": {"path": str(ple_capture), "sha256": sha256_file(ple_capture), "bytes": ple_capture.stat().st_size},
        },
        "input_hashes": {
            "core_gguf": provenance_hash(CORE), "ple_gguf": provenance_hash(PLE_GGUF), "phase8_balanced_corpus": provenance_hash(CORPUS8),
            "activation_dump": provenance_hash(DUMP / f"blk_{LAYER}_ffn_gate_exps_weight.bin"), "tokenwise_quality": provenance_hash(TOKENWISE),
        },
        "selection": {
            "expert_positions_rule": "local 256..496 step16 plus 509,510 for five Phase6 chunks; predetermined before inspection",
            "ple_positions_rule": "local 256..496 step16 plus 509,510 for seven independent balanced documents; predetermined before inspection",
        },
        "gpu_related_wall_s": {"router_feature_extraction_includes_core_load": router_wall, "ple_projection": projection_wall},
        "blocked_or_missing": [
            "layers 0/20/39 captures: no aligned expert activation/residual tensors available within budget",
            "individual top8 expert output vectors: only routed mixture outputs and residuals are retained",
            "exact query tensors: not captured; gate arrays are raw runtime dumps with limited position attribution",
            "PLE convolution-only and exact-gate ablations: not separately implemented",
        ],
    }
    (CAPTURE_OUT / "CAPTURE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"capture": manifest["artifacts"], "gate": gate_metrics, "projection_wall_s": projection_wall}))


if __name__ == "__main__":
    main()
