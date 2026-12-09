#!/usr/bin/env python3
"""Correct isolated-layer QMoE baseline screen for Qwen4 layer 10."""
import csv, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from qmoe_gptq_core import hessian_qmoe, batch_gptq_ternary
import qmoe_codec

DUMP = Path(os.environ.get("PHASE5_DUMP", "/home/ubuntu/data/phase5_activation_dump"))
WEIGHTS = Path(os.environ.get("PHASE5_WEIGHTS", "/home/ubuntu/data/phase5_bf16_layer10"))
OUT = ROOT / "results/phase5/gpu_functional_qat"
LAYER = 10
BATCH = int(os.environ.get("PHASE5_BATCH", "16"))
MAX_EXPERTS = int(os.environ.get("PHASE5_MAX_EXPERTS", "0"))


def load_ids(path):
    lines = path.with_suffix(".csv").read_text().splitlines()
    ne0, ne1, nb0, nb1 = map(int, lines[1].split(","))
    raw = np.fromfile(path, dtype=np.uint8)
    out = np.empty((ne1, ne0), dtype=np.int32)
    for row in range(ne1):
        for idx in range(ne0):
            out[row, idx] = np.frombuffer(raw[row * nb1 + idx * nb0:row * nb1 + idx * nb0 + 4], dtype=np.int32)[0]
    return out


def load_bf16_stack(prefix, shape):
    arr = np.empty(shape, dtype=np.uint16)
    piece_experts = 16
    piece_rows = int(np.prod(shape[1:]))
    for start in range(0, shape[0], piece_experts):
        path = WEIGHTS / f"layer10_{prefix}_experts_{start:03d}_{start+piece_experts-1:03d}.bf16.bin"
        piece = np.fromfile(path, dtype="<u2")
        arr[start:start + piece_experts] = piece.reshape(piece_experts, *shape[1:])
    return torch.from_numpy(arr).view(torch.bfloat16)


def expert_out(x, gu, d):
    gate = gu[:512]
    up = gu[512:]
    h = torch.nn.functional.silu(x @ gate.T) * (x @ up.T)
    return h @ d.T


def relu_stats(vals):
    if not vals:
        return {"mean": None, "p90": None, "max": None, "count": 0}
    x = np.array(vals, dtype=np.float64)
    return {"mean": float(x.mean()), "p90": float(np.quantile(x, 0.9)), "max": float(x.max()), "count": int(len(x))}


def entropy_ternary_bits(p0):
    if p0 >= 1.0:
        return 0.0
    p1 = (1.0 - p0) / 2.0
    return float(-p0 * math.log2(max(p0, 1e-300)) - 2 * p1 * math.log2(max(p1, 1e-300)))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def input_fingerprint(manifest_path):
    h = hashlib.sha256()
    paths = [manifest_path, DUMP / f"blk_{LAYER}_ffn_gate_exps_weight.bin", DUMP / f"blk_{LAYER}_ffn_gate_exps_weight.csv"]
    for i in range(28):
        paths.append(DUMP / f"blk_{LAYER}_ffn_gate_exps_weight_ids_chunk{i}.bin")
        paths.append(DUMP / f"blk_{LAYER}_ffn_gate_exps_weight_ids_chunk{i}.csv")
    paths.extend(sorted(WEIGHTS.glob("layer10_*.bin")))
    for path in paths:
        h.update(str(path).encode())
        h.update(sha256_file(path).encode())
    return h.hexdigest()


def load_manifest_and_validate_capture():
    manifest_path = Path(os.environ.get("PHASE5_CORPUS_MANIFEST", OUT / "CORPUS_MANIFEST.json"))
    manifest = json.loads(manifest_path.read_text())
    capture_meta_path = DUMP / "capture_meta.json"
    if not capture_meta_path.exists():
        raise RuntimeError(f"missing capture metadata {capture_meta_path}; rerun capture_activations.sh")
    capture_meta = json.loads(capture_meta_path.read_text())
    if capture_meta.get("corpus_sha256") != manifest.get("corpus_sha256"):
        raise RuntimeError(
            "capture/manifest corpus mismatch: "
            f"capture={capture_meta.get('corpus_sha256')} manifest={manifest.get('corpus_sha256')}; "
            "provide the matching PHASE5_CORPUS_MANIFEST or recapture"
        )
    return manifest_path, manifest


def hessian_cache_matches(aux, manifest_path, cap, fingerprint=None):
    if fingerprint is None:
        fingerprint = input_fingerprint(manifest_path)
    return (
        aux.get("input_fingerprint") == fingerprint
        and aux.get("cap") == cap
        and aux.get("layer") == LAYER
    )


def storage_for_expert(payload_codes_by_matrix, rows_by_matrix, experts_in_scope=256):
    parts = {"payload_bits": 0, "row_offset_bits": 0, "scale_minmax_bits": 0}
    for ncodes, rows in zip(payload_codes_by_matrix, rows_by_matrix):
        parts["payload_bits"] += 16 * int(ncodes)
        parts["row_offset_bits"] += 32 * (rows + 1)
        parts["scale_minmax_bits"] += 32 * rows
    dict_bits = (2 * 65536 * 32 + experts_in_scope - 1) // experts_in_scope
    header_bits = (8 * 4096 + experts_in_scope - 1) // experts_in_scope
    parts["amortized_dictionary_bits"] = int(dict_bits)
    parts["amortized_header_bits"] = int(header_bits)
    parts["total_bits"] = sum(parts.values())
    return parts


def main():
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    t_gpu0 = time.perf_counter()
    timings = {}

    manifest_path, manifest = load_manifest_and_validate_capture()
    posmeta = {}
    for r in manifest["token_ranges"]:
        for p in range(r["content_start"], r["content_end"]):
            posmeta[p] = (r["domain"], r["split"])
    nproc = manifest["processed_positions_if_final_partial_discarded"]
    calpos = np.array([p for p in range(nproc) if posmeta.get(p, ("", ""))[1] == "calibration"], dtype=np.int64)
    valpos = np.array([p for p in range(nproc) if posmeta.get(p, ("", ""))[1] == "validation"], dtype=np.int64)
    testpos = np.array([p for p in range(nproc) if posmeta.get(p, ("", ""))[1] == "test"], dtype=np.int64)
    domains = {p: posmeta[p][0] for p in range(nproc) if p in posmeta}

    t0 = time.perf_counter()
    xnp = np.memmap(DUMP / f"blk_{LAYER}_ffn_gate_exps_weight.bin", dtype=np.float32, mode="r").reshape(-1, 2048)
    idsnp = np.concatenate([load_ids(DUMP / f"blk_{LAYER}_ffn_gate_exps_weight_ids_chunk{i}.bin") for i in range(28)], axis=0)
    if xnp.shape[0] != idsnp.shape[0] or xnp.shape[0] != nproc:
        raise RuntimeError(f"activation/id/token mismatch x={xnp.shape} ids={idsnp.shape} expected={nproc}")
    meta_lines = (DUMP / f"blk_{LAYER}_ffn_gate_exps_weight.csv").read_text().splitlines()[1:]
    dumped_experts = np.array([int(x.split(",")[1]) for x in meta_lines], dtype=np.int32)
    top1_csv_agreement = float((dumped_experts == idsnp[:, 0]).mean())
    xall = torch.tensor(np.array(xnp), device=dev)
    idsall = torch.tensor(idsnp, device=dev, dtype=torch.long)
    timings["load_activations_s"] = time.perf_counter() - t0

    # Router probabilities: original BF16 router upcast to FP32. Runtime ids are captured ids;
    # agreement below measures how exact this reconstruction is.
    router_raw = np.fromfile(WEIGHTS / "layer10_router.bf16.bin", dtype="<u2")
    router = torch.from_numpy(router_raw.copy()).view(torch.bfloat16).reshape(256, 2048).float().to(dev)
    logits = xall @ router.T
    logits = logits - logits.max(dim=1, keepdim=True).values
    sm = torch.exp(logits)
    sm = sm / sm.sum(dim=1, keepdim=True)
    recalc_top1 = torch.argmax(sm, dim=1)
    top1_overlap = float((recalc_top1 == idsall[:, 0]).float().mean())
    recalc_top8 = torch.argsort(sm, dim=1, descending=True)[:, :8]
    overlap8 = []
    for i in range(0, idsall.shape[0], 512):
        a = recalc_top8[i:i+512]
        b = idsall[i:i+512]
        inter = (a.unsqueeze(2) == b.unsqueeze(1)).any(dim=2).float().mean(dim=1)
        overlap8.append(inter)
    top8_overlap = float(torch.cat(overlap8).mean())
    probsall = torch.gather(sm, 1, idsall)
    probsall = probsall / probsall.sum(dim=1, keepdim=True).clamp_min(1e-30)

    xcal = xall[calpos]
    xval = xall[valpos]
    idscal = idsall[calpos]
    idsval = idsall[valpos]
    probval = probsall[valpos]
    calcount = np.bincount(idsnp[calpos].reshape(-1), minlength=256)
    valcount = np.bincount(idsnp[valpos].reshape(-1), minlength=256)
    testcount = np.bincount(idsnp[testpos].reshape(-1), minlength=256)
    cap = int(4 * (len(calpos) * 8 / 256))

    t0 = time.perf_counter()
    gateup = load_bf16_stack("gate_up", (256, 1024, 2048)).to(dev)
    down = load_bf16_stack("down", (256, 2048, 512)).to(dev)
    timings["load_weights_s"] = time.perf_counter() - t0

    experts = list(range(256))
    if MAX_EXPERTS:
        experts = experts[:MAX_EXPERTS]

    # Routed conditional calibration Hessians. CPU storage avoids several GiB of persistent VRAM.
    t0 = time.perf_counter()
    hcache = Path(os.environ.get("PHASE5_HESSIAN_CACHE", "/home/ubuntu/data/phase5_hessian_cache"))
    hcache.mkdir(parents=True, exist_ok=True)
    hgu_path = hcache / "Hgu_fp32.npy"
    hd_path = hcache / "Hd_fp32.npy"
    aux_path = hcache / "aux.json"
    fingerprint = input_fingerprint(manifest_path)
    cache_valid = False
    if hgu_path.exists() and hd_path.exists() and aux_path.exists():
        aux = json.loads(aux_path.read_text())
        cache_valid = hessian_cache_matches(aux, manifest_path, cap, fingerprint)
    if cache_valid:
        Hgu_cpu = np.load(hgu_path, mmap_mode="r")
        Hd_cpu = np.load(hd_path, mmap_mode="r")
        routed_cal_rows = np.array(aux["routed_cal_rows"], dtype=np.int64)
        hessian_zero_experts = aux["hessian_zero_experts"]
    else:
        Hgu_cpu = np.lib.format.open_memmap(hgu_path, mode="w+", dtype=np.float32, shape=(256, 2048, 2048))
        Hd_cpu = np.lib.format.open_memmap(hd_path, mode="w+", dtype=np.float32, shape=(256, 512, 512))
        routed_cal_rows = np.zeros(256, dtype=np.int64)
        hessian_zero_experts = []
        for e in range(256):
            rowsmask = (idscal == e).any(dim=1)
            rows = torch.nonzero(rowsmask, as_tuple=False).flatten()[:cap]
            routed_cal_rows[e] = len(rows)
            if len(rows) == 0:
                hessian_zero_experts.append(e)
                Hgu_cpu[e] = np.eye(2048, dtype=np.float32)
                Hd_cpu[e] = np.eye(512, dtype=np.float32)
                continue
            xc = xcal[rows]
            gu = gateup[e].float()
            hmid = torch.nn.functional.silu(xc @ gu[:512].T) * (xc @ gu[512:].T)
            Hgu_cpu[e] = hessian_qmoe(xc).cpu().numpy()
            Hd_cpu[e] = hessian_qmoe(hmid).cpu().numpy()
            del xc, gu, hmid
        Hgu_cpu.flush(); Hd_cpu.flush()
        aux_path.write_text(json.dumps({
            "routed_cal_rows": routed_cal_rows.tolist(),
            "hessian_zero_experts": hessian_zero_experts,
            "cap": cap,
            "layer": LAYER,
            "input_fingerprint": fingerprint,
        }) + "\n")
    torch.cuda.synchronize()
    timings["hessian_s"] = time.perf_counter() - t0

    sequences, trie = qmoe_codec.build_dictionary()
    codec_selftest_codes = np.random.default_rng(0).choice(3, p=[0.885, 0.0575, 0.0575], size=(2, 512)).astype(np.uint8)
    enc_test, lens_test = qmoe_codec.encode_matrix(codec_selftest_codes, trie)
    dec0 = qmoe_codec.decode_sequence_indexes(enc_test[:lens_test[0]], sequences, 512)
    codec_roundtrip = bool(np.array_equal(dec0, codec_selftest_codes[0]))

    # Reference and quantized joint mixtures over validation tokens.
    yref = torch.zeros((len(valpos), 2048), device=dev)
    yqmix = torch.zeros((len(valpos), 2048), device=dev)
    rows_out = []
    phys_layer = {"payload_bits": 0, "row_offset_bits": 0, "scale_minmax_bits": 0, "amortized_dictionary_bits": 0, "amortized_header_bits": 0, "total_bits": 0}
    zero_weighted_sum = 0.0
    total_params = 0
    total_payload_codes = 0
    fallback_total = 0
    sample_roundtrip_checked = False

    t_quant0 = time.perf_counter()
    for bstart in range(0, len(experts), BATCH):
        batch = experts[bstart:bstart + BATCH]
        B = len(batch)
        bt0 = time.perf_counter()
        idx = torch.tensor(batch, device=dev, dtype=torch.long)
        Wgu = gateup[idx].float()
        Wd = down[idx].float()
        Hgu = torch.tensor(np.stack([Hgu_cpu[e] for e in batch]), device=dev)
        Hd = torch.tensor(np.stack([Hd_cpu[e] for e in batch]), device=dev)
        Qgu, Cgu, Sgu, Zgu, fb1 = batch_gptq_ternary(Wgu, Hgu, percdamp=0.1)
        Qd, Cd, Sd, Zd, fb2 = batch_gptq_ternary(Wd, Hd, percdamp=0.1)
        fallback_total += fb1 + fb2

        # Convert official signed codes {-1,0,+1} to QMoE symbols {min=1,zero=0,max=2}.
        Csym_gu = torch.where(Cgu < 0, 1, torch.where(Cgu > 0, 2, 0)).to(torch.uint8).cpu().numpy()
        Csym_d = torch.where(Cd < 0, 1, torch.where(Cd > 0, 2, 0)).to(torch.uint8).cpu().numpy()
        enc_stats = []
        for bi in range(B):
            mats = []
            total_codes = 0
            zero_count = 0
            param_count = 0
            for arr, rows in [(Csym_gu[bi, :512], 512), (Csym_gu[bi, 512:], 512), (Csym_d[bi], 2048)]:
                enc, lens = qmoe_codec.encode_matrix(arr, trie)
                total_codes += int(lens.sum())
                zero_count += int((arr == 0).sum())
                param_count += int(arr.size)
                mats.append((enc, lens, rows))
                if not sample_roundtrip_checked:
                    vals = qmoe_codec.decode_sequence_indexes(enc[:lens[0]], sequences, arr.shape[1])
                    if not np.array_equal(vals, arr[0]):
                        raise RuntimeError("QMoE dictionary roundtrip failed on quantized row")
                    sample_roundtrip_checked = True
            enc_stats.append((mats, total_codes, zero_count, param_count))

        for bi, e in enumerate(batch):
            # Validation support and functional outputs.
            mask = (idsval == e)
            rowsmask = mask.any(dim=1)
            nval = int(rowsmask.sum())
            cond_mean = cond_p90 = cond_max = None
            if nval:
                rows = torch.nonzero(rowsmask, as_tuple=False).flatten()
                coef = (probval.float() * mask.float()).sum(dim=1)[rows]
                xv = xval[rows]
                yr = expert_out(xv, Wgu[bi], Wd[bi])
                yq = expert_out(xv, Qgu[bi], Qd[bi])
                rel = ((yq - yr).norm(dim=1) / yr.norm(dim=1).clamp_min(1e-20))
                cond_mean = float(rel.mean())
                cond_p90 = float(rel.quantile(0.9))
                cond_max = float(rel.max())
                yref.index_add_(0, rows, coef.reshape(-1, 1) * yr)
                yqmix.index_add_(0, rows, coef.reshape(-1, 1) * yq)
                del xv, yr, yq, rel
            mats, ncodes, zc, pc = enc_stats[bi]
            payload_counts = [int(x[1].sum()) for x in mats]
            rows_counts = [int(x[2]) for x in mats]
            phys = storage_for_expert(payload_counts, rows_counts, experts_in_scope=len(experts))
            for k in phys:
                phys_layer[k] += phys[k]
            zero_weighted_sum += zc
            total_params += pc
            total_payload_codes += ncodes
            p0 = zc / pc if pc else 0.0
            entropy = entropy_ternary_bits(p0)
            rows_out.append({
                "layer": LAYER, "expert": e, "method": "correct_qmoe_fullrow_ternary", "bits": "ternary_qmoe_dict",
                "calibration_slots": int(calcount[e]), "validation_slots": int(valcount[e]), "test_slots": int(testcount[e]),
                "calibration_rows_used": int(routed_cal_rows[e]), "cap_rows": cap,
                "support_status": "blocked_lt8" if valcount[e] < 8 else ("low_confidence_8_31" if valcount[e] < 32 else "sufficient_ge32"),
                "expert_output_error_mean": cond_mean, "expert_output_error_p90": cond_p90, "expert_output_error_max": cond_max,
                "zero_fraction": p0, "ternary_entropy_bits_per_param": entropy,
                "raw_fixed2bit_bits_per_param": 2.0,
                "qmoe_payload_bits_per_param": 16 * ncodes / pc,
                "physical_bits": phys["total_bits"], "physical_bits_per_param": phys["total_bits"] / (3 * 512 * 2048),
                "physical_bytes": phys["total_bits"] / 8,
                "payload_bits": phys["payload_bits"], "row_offset_bits": phys["row_offset_bits"], "scale_minmax_bits": phys["scale_minmax_bits"],
                "amortized_dictionary_bits": phys["amortized_dictionary_bits"], "amortized_header_bits": phys["amortized_header_bits"],
                "fallback_hessian_count": fb1 + fb2,
                "evidence_label": "MEASURED activation SURROGATE teacher",
            })
        del Wgu, Wd, Hgu, Hd, Qgu, Cgu, Qd, Cd, Csym_gu, Csym_d
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - bt0
        print(json.dumps({"batch_start": bstart, "batch_size": B, "seconds": elapsed}), flush=True)
        # Incremental raw results checkpoint.
        with open(OUT / "QUANTIZATION_RESULTS.csv", "w", newline="") as f:
            fields = list(rows_out[0].keys())
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader(); w.writerows(rows_out)
    torch.cuda.synchronize()
    timings["quantization_eval_s"] = time.perf_counter() - t_quant0

    mix_rel_t = ((yqmix - yref).norm(dim=1) / yref.norm(dim=1).clamp_min(1e-20)).detach().cpu().numpy()
    mix_by_domain = {}
    for dom in sorted(set(domains[int(p)] for p in valpos if int(p) in domains)):
        inds = [i for i, p in enumerate(valpos) if domains.get(int(p), "") == dom]
        mix_by_domain[dom] = relu_stats([float(mix_rel_t[i]) for i in inds])
    mixture = {
        "mean": float(mix_rel_t.mean()), "p90": float(np.quantile(mix_rel_t, 0.9)), "max": float(mix_rel_t.max()),
        "count": int(len(mix_rel_t)), "domains": mix_by_domain,
    }
    timings["total_script_gpu_wall_s"] = time.perf_counter() - t_gpu0

    support_statuses = {"blocked_lt8": 0, "low_confidence_8_31": 0, "sufficient_ge32": 0}
    for e in range(256):
        st = "blocked_lt8" if valcount[e] < 8 else ("low_confidence_8_31" if valcount[e] < 32 else "sufficient_ge32")
        support_statuses[st] += 1

    storage = {
        "scope": "layer10 routed experts; layer-amortized shared dictionary/header; isolated-layer screen",
        "params_per_expert": 3 * 512 * 2048,
        "experts_quantized": len(experts),
        "physical_layer_totals_bits": phys_layer,
        "mean_bits_per_original_expert_param": phys_layer["total_bits"] / (len(experts) * 3 * 512 * 2048),
        "mean_payload_bits_per_param": 16 * total_payload_codes / total_params,
        "zero_fraction_mean_weighted": zero_weighted_sum / total_params,
        "raw_fixed2bit_bits_per_param": 2.0,
        "dictionary": "official static QMoE UINT16 dictionary p0=0.885, commit 9110baa9466f2a7d8590e3c5dc3a5e11f7446604",
        "dictionary_bytes": 2 * 65536 * 4,
        "header_bytes_per_layer": 4096,
        "amortization": "dictionary and header divided by number of experts in experimental scope; conservative layer-scope use is 256",
        "codec_roundtrip_selftest": codec_roundtrip,
        "codec_roundtrip_quantized_row": sample_roundtrip_checked,
    }
    (OUT / "PHYSICAL_STORAGE.json").write_text(json.dumps(storage, indent=2) + "\n")

    raw = {
        "scope": "correct isolated-layer QMoE screen, representative layer10 only; not end-to-end QMoE replication",
        "router_reconstruction": {"top1_overlap": top1_overlap, "top8_mean_overlap": top8_overlap, "csv_dump_top1_agreement": top1_csv_agreement},
        "splits": {"calibration_tokens": int(len(calpos)), "validation_tokens": int(len(valpos)), "test_tokens_reserved": int(len(testpos)), "processed_positions": nproc},
        "support_statuses": support_statuses,
        "cap_rows_per_expert": cap,
        "mixture": mixture,
        "storage": storage,
        "timings": timings,
        "fallback_total": fallback_total,
        "zero_support_hessian_experts": hessian_zero_experts,
        "gpu_peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
        "teacher_activation_evidence": "SURROGATE: runtime activations captured from controlled IQ3_XXS GGUF pipeline; weights are original BF16",
    }
    (OUT / "qmoe_baseline_raw.json").write_text(json.dumps(raw, indent=2) + "\n")

    # Rewrite final CSV (already written incrementally).
    with open(OUT / "QUANTIZATION_RESULTS.csv", "w", newline="") as f:
        fields = list(rows_out[0].keys())
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows_out)
    print(json.dumps({"done": True, "mixture": {k: mixture[k] for k in ["mean", "p90", "max"]}, "bits_per_param": storage["mean_bits_per_original_expert_param"], "timings": timings, "peak_vram": raw["gpu_peak_memory_bytes"]}))

if __name__ == "__main__":
    main()
