#!/usr/bin/env python3
"""Phase12 bounded consecutive-layer capture and recovery data builder."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase12/quality"
RESEARCH = ROOT / "research/phase12/quality"
DATA = Path("/home/ubuntu/data/phase12_quality")
BINP = Path("/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-perplexity")
BINI = Path("/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-imatrix")
CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
PLE = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
CORPUS = ROOT / "data/phase8/independent_domains/phase8_balanced_corpus.txt"
REF = Path("/home/ubuntu/data/phase8_reference/mixed_ple/reference/phase8_ref.kld")
REFSEQ = DATA / "phase8_ref_sequential.kld"
WEIGHTS = Path("/home/ubuntu/data/phase5_bf16_layer10")
HCACHE = Path("/home/ubuntu/data/phase5_hessian_cache")
WIDTH = 2048
CHUNKS = 7
LAYERS = [9, 10, 11]
DOMAINS = ["english", "russian", "python_code", "math", "json_tool", "javascript", "polish"]


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_cached(path):
    path = Path(path)
    cache_path = DATA / ".sha256-cache.json"
    try:
        cache = json.loads(cache_path.read_text())
    except Exception:
        cache = {}
    key = str(path)
    stat = path.stat()
    ent = cache.get(key, {})
    if ent.get("size") == stat.st_size and ent.get("mtime_ns") == stat.st_mtime_ns and ent.get("sha256"):
        return ent["sha256"]
    digest = sha256_file(path)
    cache[key] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": digest}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2) + "\n")
    return digest


def vram_used_mib():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True, timeout=2)
        vals = [int(x.strip()) for x in out.strip().splitlines() if x.strip()]
        return max(vals) if vals else 0
    except Exception:
        return 0


def gpu_processes():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], text=True, timeout=2)
        return [x for x in out.strip().splitlines() if x.strip()]
    except Exception:
        return []


def load_accounting():
    path = RESEARCH / "GPU_ACCOUNTING.json"
    return path, json.loads(path.read_text())


def save_accounting(add_wall=0.0, failed=0, peak=0, label=None):
    path, budget = load_accounting()
    acc = budget.setdefault("actual_execution_accounting", {})
    total = float(acc.get("total_gpu_wall_s", 0.0)) + float(add_wall)
    acc.update({
        "total_gpu_wall_s": total,
        "cap_remaining_s": float(budget["phase12_conservative_cap_s"]) - total,
        "failed_gpu_launches": int(acc.get("failed_gpu_launches", 0)) + int(failed),
        "peak_vram_mib_observed": max(int(acc.get("peak_vram_mib_observed", 0)), int(peak)),
        "gpu_processes_after_completion": gpu_processes(),
        "updated_at_unix": time.time(),
    })
    if label:
        labels = acc.setdefault("completed_launches", [])
        labels.append({"label": label, "wall_s": float(add_wall), "peak_vram_mib": int(peak), "failed": int(failed)})
    path.write_text(json.dumps(budget, indent=2) + "\n")
    if total > float(budget["phase12_conservative_cap_s"]):
        raise RuntimeError("Phase12 GPU cap exhausted")


def budget_remaining():
    return float(load_accounting()[1]["actual_execution_accounting"].get("cap_remaining_s", 0.0))


def require_budget(estimated_s=1.0):
    if budget_remaining() <= float(estimated_s):
        raise RuntimeError("Phase12 GPU cap exhausted before launch")


def capture_config(student=False):
    cfg = {
        "corpus_sha256": sha256_file(CORPUS),
        "chunks": CHUNKS,
        "context_tokens": 512,
        "batch_tokens": 512,
        "seed": 20261210,
        "layers": LAYERS,
        "student": bool(student),
        "position_semantics": "sequential global_pos=chunk_index*512+local_pos",
    }
    residual = DATA / "qmoe_replacement_delta_l10_phase8.f32"
    if student:
        cfg["residual_sha256"] = sha256_file(residual) if residual.exists() else "missing"
    return cfg


def fingerprint_matches(path, expected):
    if not path.exists():
        return False
    try:
        return json.loads(path.read_text()) == expected
    except Exception:
        return False


def run_gpu(cmd, env, log, timeout, label):
    remaining = budget_remaining()
    if remaining <= 1.0:
        raise RuntimeError("Phase12 GPU cap exhausted before launch")
    timeout = min(float(timeout), max(1.0, remaining * 0.95))
    peak = vram_used_mib()
    stop = threading.Event()
    def poll():
        nonlocal peak
        while not stop.is_set():
            peak = max(peak, vram_used_mib())
            time.sleep(0.2)
    t0 = time.perf_counter()
    with Path(log).open("w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        th = threading.Thread(target=poll, daemon=True)
        th.start()
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            rc = -999
    stop.set()
    th.join(timeout=1)
    wall = time.perf_counter() - t0
    failed = int(rc != 0)
    save_accounting(wall, failed, peak, label)
    if rc != 0:
        raise RuntimeError(f"{label} failed rc={rc}; wall accounted; see {log}")
    return {"wall_s": wall, "peak_vram_mib": peak}


def base_env():
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("QWEN_") or key == "KLD_TOKEN_DUMP_PATH":
            env.pop(key, None)
    return env


def run_imatrix(name, student=False, timeout=180):
    require_budget(1.0)
    dump = DATA / name
    expected_fp = capture_config(student)
    fp_path = dump / "capture_fingerprint.json"
    if dump.exists():
        ok = fingerprint_matches(fp_path, expected_fp)
        for layer in LAYERS:
            path = dump / f"blk_{layer}_ffn_gate_exps_weight.bin"
            if not path.exists() or path.stat().st_size != CHUNKS * 512 * WIDTH * 4:
                ok = False
        if ok:
            return {"wall_s": 0.0, "peak_vram_mib": 0, "reused": True, "fingerprint_valid": True}
        shutil.rmtree(dump)
    dump.mkdir(parents=True, exist_ok=True)
    env = base_env()
    env.update({
        "QWEN_ACT_DUMP_DIR": str(dump),
        "QWEN_ACT_MAX_PER_TENSOR": "5000",
        "QWEN_ACT_NAME_FILTER": "blk.9.ffn_gate_exps,blk.10.ffn_gate_exps,blk.11.ffn_gate_exps",
        "QWEN_PERTURB_CTX": "512",
        "QWEN_PERTURB_NSEQ": "1",
    })
    if student:
        env.update({
            "QWEN_PLE_MODE": "scalar1",
            "QWEN_PLE_CAUSAL_MODE": "quantized_quantized",
            "QWEN_PERTURB_LAYER": "10",
            "QWEN_PERTURB_KIND": "residual",
            "QWEN_PERTURB_EPS": "1",
            "QWEN_PERTURB_SEED": "20261210",
            "QWEN_PERTURB_FILE": str(DATA / "qmoe_replacement_delta_l10_phase8.f32"),
        })
    cmd = [
        str(BINI), "-m", str(CORE), "--ple", str(PLE), "-ngl", "99", "-cmoe",
        "-c", "512", "-b", "512", "-t", "4", "-tb", "4", "--seed", "20261210",
        "-f", str(CORPUS), "--chunks", str(CHUNKS),
        "-o", f"/tmp/phase12_{name}.gguf", "--output-frequency", "1000",
    ]
    result = run_gpu(cmd, env, dump / "run.log", timeout, name)
    fp_path.write_text(json.dumps(expected_fp, indent=2) + "\n")
    return result


def run_perplexity(name, student=False, timeout=150, generate_reference=False, extra_env=None):
    require_budget(1.0)
    run = DATA / name
    if run.exists():
        shutil.rmtree(run)
    (run / "hidden").mkdir(parents=True, exist_ok=True)
    (run / "moe").mkdir(parents=True, exist_ok=True)
    env = base_env()
    env.update({
        "KLD_TOKEN_DUMP_PATH": str(run / "tokens.csv"),
        "QWEN_PROBE_DIR": str(run / "hidden"),
        "QWEN_PROBE_LAYERS": "9,10,11",
        "QWEN_PROBE_MODE": "capture",
        "QWEN_CAPTURE_MOE_LAYERS": "9,10,11",
        "QWEN_CAPTURE_MOE_DIR": str(run / "moe"),
        "QWEN_PERTURB_CTX": "512",
        "QWEN_PERTURB_NSEQ": "1",
    })
    if student:
        env.update({
            "QWEN_PLE_MODE": "scalar1",
            "QWEN_PLE_CAUSAL_MODE": "quantized_quantized",
            "QWEN_PERTURB_LAYER": "10",
            "QWEN_PERTURB_KIND": "residual",
            "QWEN_PERTURB_EPS": "1",
            "QWEN_PERTURB_SEED": "20261210",
            "QWEN_PERTURB_FILE": str(DATA / "qmoe_replacement_delta_l10_phase8.f32"),
        })
    if extra_env:
        env.update({str(k): str(v) for k, v in extra_env.items()})
    cmd = [
        str(BINP), "-m", str(CORE), "--ple", str(PLE), "-ngl", "99", "-cmoe",
        "-c", "512", "-b", "512", "-t", "4", "-tb", "4", "--seed", "20261210",
        "-f", str(CORPUS), "--chunks", str(CHUNKS),
    ]
    if generate_reference:
        cmd += ["--save-all-logits", str(REFSEQ)]
    else:
        cmd += ["--kl-divergence", "--kl-divergence-base", str(REFSEQ)]
    return run_gpu(cmd, env, run / "run.log", timeout, name)


def load_ids(path):
    lines = path.with_suffix(".csv").read_text().splitlines()
    ne0, ne1, nb0, nb1 = map(int, lines[1].split(","))
    raw = np.fromfile(path, dtype=np.uint8)
    out = np.empty((ne1, ne0), dtype=np.int32)
    for row in range(ne1):
        for idx in range(ne0):
            out[row, idx] = np.frombuffer(raw[row * nb1 + idx * nb0:row * nb1 + idx * nb0 + 4], dtype=np.int32)[0]
    return out


def load_activation_dump(dump, layer):
    chunks = []
    i = 0
    while (dump / f"blk_{layer}_ffn_gate_exps_weight_ids_chunk{i}.bin").exists():
        chunks.append(load_ids(dump / f"blk_{layer}_ffn_gate_exps_weight_ids_chunk{i}.bin"))
        i += 1
    if not chunks:
        raise RuntimeError(f"missing activation ids layer{layer} in {dump}")
    ids_raw = np.concatenate(chunks, axis=0)
    x_raw = np.array(np.memmap(dump / f"blk_{layer}_ffn_gate_exps_weight.bin", dtype=np.float32, mode="r").reshape(-1, WIDTH))
    if len(x_raw) != len(ids_raw):
        raise RuntimeError(f"activation/id mismatch layer{layer}: {x_raw.shape} vs {ids_raw.shape}")
    raw_to_pos = []
    for file_idx, chunk_ids in enumerate(chunks):
        if len(chunk_ids) != 512:
            raise RuntimeError(f"expected one 512-row chunk per invocation with -b 512, file{file_idx} has {len(chunk_ids)}")
        raw_to_pos.extend(range(file_idx * 512, (file_idx + 1) * 512))
    raw_to_pos = np.array(raw_to_pos, dtype=np.int64)
    x = np.empty_like(x_raw)
    ids = np.empty_like(ids_raw)
    x[raw_to_pos] = x_raw
    ids[raw_to_pos] = ids_raw
    return x, ids


def load_moe_capture(run, layer, npos=CHUNKS * 512):
    base = run / "moe" / f"moe_out_layer{layer}.f32"
    meta = Path(str(base) + ".csv")
    raw = np.fromfile(base, dtype=np.float32).reshape(-1, WIDTH)
    rows = []
    with meta.open() as f:
        for row in csv.DictReader(f):
            rows.append(int(row["global_pos"]))
    if len(rows) != len(raw):
        raise RuntimeError(f"moe capture row mismatch layer{layer}")
    out = np.empty((npos, WIDTH), dtype=np.float32)
    seen = np.zeros(npos, dtype=bool)
    for i, pos in enumerate(rows):
        if pos < 0 or pos >= npos or seen[pos]:
            raise RuntimeError(f"bad/duplicate moe capture position {pos} layer{layer}")
        out[pos] = raw[i]
        seen[pos] = True
    if not seen.all():
        raise RuntimeError(f"missing moe positions layer{layer}: {npos - int(seen.sum())}")
    return out


def load_bf16_stack(prefix, shape):
    import torch
    arr = np.empty(shape, dtype=np.uint16)
    piece_experts = 16
    for start in range(0, shape[0], piece_experts):
        path = WEIGHTS / f"layer10_{prefix}_experts_{start:03d}_{start+piece_experts-1:03d}.bf16.bin"
        arr[start:start + piece_experts] = np.fromfile(path, dtype="<u2").reshape(piece_experts, *shape[1:])
    return torch.from_numpy(arr).view(torch.bfloat16)


def compute_qmoe_residual(timeout=180):
    import torch
    sys.path.insert(0, str(ROOT / "experiments/phase5/gpu_functional_qat"))
    sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")
    from qmoe_gptq_core import batch_gptq_ternary
    from gguf import GGUFReader

    out = DATA / "qmoe_replacement_delta_l10_phase8.f32"
    fp_path = DATA / "qmoe_replacement_delta_l10_phase8.fingerprint.json"
    expected_fp = capture_config(False)
    if out.exists() and fingerprint_matches(fp_path, expected_fp) and out.stat().st_size == CHUNKS * 512 * WIDTH * 4:
        return {"wall_s": 0.0, "reused": True, "fingerprint_valid": True, "sha256": sha256_file(out)}
    require_budget(45.0)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    xnp, ids = load_activation_dump(DATA / "reference_imatrix", 10)
    native = load_moe_capture(DATA / "reference_perplexity", 10)
    npos = xnp.shape[0]
    if native.shape[0] != npos:
        raise RuntimeError("native/x shape mismatch")

    reader = GGUFReader(str(CORE))
    tm = {t.name: t for t in reader.tensors}
    router = torch.tensor(np.array(tm["blk.10.ffn_gate_inp.weight"].data, dtype=np.float32), device=dev)
    xall = torch.tensor(xnp, device=dev)
    idsall = torch.tensor(ids, device=dev, dtype=torch.long)
    logits = xall @ router.T
    logits = logits - logits.max(dim=1, keepdim=True).values
    sm = torch.exp(logits)
    sm = sm / sm.sum(dim=1, keepdim=True)
    probs = torch.gather(sm, 1, idsall)
    probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-30)

    gateup = load_bf16_stack("gate_up", (256, 1024, 2048)).to(dev)
    down = load_bf16_stack("down", (256, 2048, 512)).to(dev)
    Hgu_cpu = np.load(HCACHE / "Hgu_fp32.npy", mmap_mode="r")
    Hd_cpu = np.load(HCACHE / "Hd_fp32.npy", mmap_mode="r")

    def expert_out(x, gu, d):
        h = torch.nn.functional.silu(x @ gu[:512].T) * (x @ gu[512:].T)
        return h @ d.T
    def acc_mixture(y, xall, idsall, probs, e, gu, d):
        mask = idsall == e
        rows = torch.nonzero(mask.any(dim=1), as_tuple=False).flatten()
        if len(rows) == 0:
            return
        coef = (probs.float() * mask.float()).sum(dim=1)[rows]
        ye = expert_out(xall[rows], gu, d)
        y.index_add_(0, rows, coef.reshape(-1, 1) * ye)

    yqmix = torch.zeros((npos, WIDTH), device=dev)
    batch = 16
    for bstart in range(0, 256, batch):
        ids_batch = list(range(bstart, min(256, bstart + batch)))
        idx = torch.tensor(ids_batch, device=dev, dtype=torch.long)
        Wgu = gateup[idx].float()
        Wd = down[idx].float()
        Hgu = torch.tensor(np.stack([Hgu_cpu[e] for e in ids_batch]), device=dev)
        Hd = torch.tensor(np.stack([Hd_cpu[e] for e in ids_batch]), device=dev)
        Qgu, _Cgu, _Sgu, _Zgu, _fb1 = batch_gptq_ternary(Wgu, Hgu, percdamp=0.1)
        Qd, _Cd, _Sd, _Zd, _fb2 = batch_gptq_ternary(Wd, Hd, percdamp=0.1)
        for bi, e in enumerate(ids_batch):
            acc_mixture(yqmix, xall, idsall, probs, e, Qgu[bi], Qd[bi])
        del Wgu, Wd, Hgu, Hd, Qgu, Qd
        torch.cuda.empty_cache()
    torch.cuda.synchronize()
    yq = yqmix.cpu().numpy().astype(np.float32)
    delta = (yq - native).astype(np.float32)
    delta.tofile(out)
    fp_path.write_text(json.dumps(expected_fp, indent=2) + "\n")
    wall = time.perf_counter() - t0
    # Offline compression is GPU execution even though it is not a llama launch.
    save_accounting(wall, 0, int(torch.cuda.max_memory_allocated() / 1048576), "compute_qmoe_replacement_delta")
    meta = {
        "shape": list(delta.shape),
        "dtype": "float32 row-major",
        "formula": "delta = compressed_QMoE_BF16_reference_mixture - captured_native_IQ3_runtime_mixture on identical reference inputs/ids",
        "sha256": sha256_file(out),
        "gpu_wall_s": wall,
        "mean_relative_l2_to_native": float((np.linalg.norm(delta, axis=1) / np.maximum(np.linalg.norm(native, axis=1), 1e-20)).mean()),
    }
    (OUT / "QMOE_PHASE8_RESIDUAL_META.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def artifact_manifest():
    OUT.mkdir(parents=True, exist_ok=True)
    entries = {}
    key_files = [
        REFSEQ,
        DATA / "qmoe_replacement_delta_l10_phase8.f32",
        DATA / "qmoe_replacement_delta_l10_phase8.fingerprint.json",
    ]
    for run in ("reference_imatrix", "student_imatrix"):
        for layer in LAYERS:
            key_files.append(DATA / run / f"blk_{layer}_ffn_gate_exps_weight.bin")
            key_files.append(DATA / run / f"blk_{layer}_ffn_gate_exps_weight.csv")
            for chunk in range(CHUNKS):
                key_files.append(DATA / run / f"blk_{layer}_ffn_gate_exps_weight_ids_chunk{chunk}.bin")
                key_files.append(DATA / run / f"blk_{layer}_ffn_gate_exps_weight_ids_chunk{chunk}.csv")
        key_files.append(DATA / run / "capture_fingerprint.json")
    for run in ("reference_perplexity", "exact_control", "student_perplexity"):
        for layer in LAYERS:
            key_files.append(DATA / run / "hidden" / f"probe_layer{layer}.f32")
            key_files.append(DATA / run / "moe" / f"moe_out_layer{layer}.f32")
            key_files.append(DATA / run / "moe" / f"moe_out_layer{layer}.f32.csv")
        key_files.append(DATA / run / "tokens.csv")
    for stem in ("recovery_independent", "recovery_progressive"):
        for part in ("v", "u", "bias"):
            key_files.append(DATA / f"{stem}_{part}.f32")
    for path in key_files:
        if path.exists() and path.is_file():
            entries[str(path)] = {"size": path.stat().st_size, "sha256": sha256_cached(path)}
    manifest = {
        "corpus": str(CORPUS), "corpus_sha256": sha256_cached(CORPUS),
        "reference_kld": str(REFSEQ),
        "reference_kld_sha256": sha256_cached(REFSEQ) if REFSEQ.exists() else "missing",
        "original_parallel_reference_kld_sha256": sha256_cached(REF) if REF.exists() else "unavailable_not_required",
        "core_sha256": sha256_cached(CORE), "ple_sha256": sha256_cached(PLE),
        "chunks": CHUNKS, "context_tokens": 512, "batch_tokens": 512, "seed": 20261210,
        "layers": LAYERS, "positions": CHUNKS * 512, "hidden_width": 8192, "ffn_width": WIDTH,
        "split": {"calibration_chunks": [0, 1, 2, 3], "validation_chunks": [4, 5, 6], "domains": DOMAINS},
        "files": entries,
        "position_mapping": "sequential -b 512; global_pos=chunk_index*512+local_pos",
        "evidence": "MEASURED controlled surrogate captures; not original BF16 parity evidence",
    }
    (OUT / "CONSECUTIVE_LAYER_CAPTURES.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-gpu", action="store_true")
    args = ap.parse_args()
    if not args.skip_gpu:
        r1 = run_perplexity("reference_perplexity", student=False, generate_reference=True)
        r2 = run_imatrix("reference_imatrix", student=False)
        m = compute_qmoe_residual()
        r0 = run_perplexity("exact_control", student=False)
        r3 = run_perplexity("student_perplexity", student=True)
        r4 = run_imatrix("student_imatrix", student=True)
        (OUT / "CAPTURE_RUNS.json").write_text(json.dumps({"reference_capture": r1, "reference_imatrix": r2, "qmoe_residual": m, "exact_control": r0, "student_perplexity": r3, "student_imatrix": r4}, indent=2) + "\n")
    manifest = artifact_manifest()
    print(json.dumps({"captures": str(OUT / "CONSECUTIVE_LAYER_CAPTURES.json"), "files": len(manifest["files"]), "gpu": load_accounting()[1]["actual_execution_accounting"]}))


if __name__ == "__main__":
    main()
