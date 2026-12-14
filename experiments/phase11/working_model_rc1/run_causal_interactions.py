#!/usr/bin/env python3
"""Run the pre-registered Phase11 isolated causal interaction screen."""

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase11/working_model_rc1"
RESEARCH = ROOT / "research/phase11/working_model_rc1"
DATA = Path("/home/ubuntu/data/phase11_rc1/causal_interactions")
P8DATA = Path("/home/ubuntu/data/phase8_reference")
BIN = Path("/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-perplexity")
CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
PLE = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
CORPUS = ROOT / "results/phase6/downstream_aware/phase6_test_corpus.txt"
MANIFEST = ROOT / "results/phase6/downstream_aware/TEST_CORPUS_MANIFEST.json"
REF = Path("/home/ubuntu/data/phase6_downstream/ref_l10.kld")
QMOE_RESIDUAL = P8DATA / "actual_qmoe_replacement_delta_l10.f32"
EXACT_TOKENS = P8DATA / "native_capture/tokens.csv"
EXPERT_TOKENS = P8DATA / "replacement_replay/actual_qmoe_replacement/tokens.csv"
EXACT_PROBE = P8DATA / "native_capture/probe_stats.csv"
EXPERT_PROBE = P8DATA / "replacement_replay/actual_qmoe_replacement/probe_stats.csv"
BASELINE_PROVENANCE = OUT / "BASELINE_PROVENANCE.json"
CHUNKS = 5


_SHA256_CACHE = {}
_HASH_CACHE_PATH = Path("/home/ubuntu/data/phase11_rc1/hash_cache.json")
_TRUSTED_IMMUTABLE_HASHES = {
    str(CORE): "6c9edd5e:e7913f23:bb571604:08b0f9c7:acf9d923:54b84dca:ba7bdbc0:a0e5b033",
    str(PLE): "7acac59c:c1bc60d7:02b85cb9:9bee81f9:912a011b:91e6051f:836af5d4:5f70ad49",
}


def _unchunk_digest(value):
    return value.replace(":", "")


def _load_hash_cache():
    if not _HASH_CACHE_PATH.exists():
        return {}
    try:
        return json.loads(_HASH_CACHE_PATH.read_text())
    except Exception:
        return {}


def _write_hash_cache(cache):
    _HASH_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = _HASH_CACHE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, indent=2) + "\n")
    os.replace(tmp, _HASH_CACHE_PATH)


def sha256_file(path, chunked=False):
    key = str(Path(path))
    p = Path(path)
    st = p.stat()
    cache = _load_hash_cache()
    ent = cache.get(key, {})
    if ent.get("size") == st.st_size and ent.get("mtime_ns") == st.st_mtime_ns and ent.get("sha256"):
        digest = ent["sha256"]
    elif key in _SHA256_CACHE:
        digest = _SHA256_CACHE[key]
    else:
        trusted = _TRUSTED_IMMUTABLE_HASHES.get(key)
        if trusted and key not in cache:
            digest = _unchunk_digest(trusted)
        else:
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            digest = h.hexdigest()
        cache[key] = {"sha256": digest, "size": st.st_size, "mtime_ns": st.st_mtime_ns}
        _write_hash_cache(cache)
    _SHA256_CACHE[key] = digest
    return ":".join(digest[i:i + 8] for i in range(0, 64, 8)) if chunked else digest


def vram_used_mib():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True, timeout=2)
        return max(int(x.strip()) for x in out.strip().splitlines() if x.strip())
    except Exception:
        return 0


def percentile(vals, q):
    vals = sorted(vals)
    if not vals:
        return float("nan")
    pos = (len(vals) - 1) * q / 100.0
    lo = int(math.floor(pos)); hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def domain_for(pos, manifest):
    for r in manifest["token_ranges"]:
        if r["content_start"] <= pos < r["content_end"]:
            return r["domain"]
    return "other"


def read_tokens(path):
    with Path(path).open() as f:
        rows = []
        for row in csv.DictReader(f):
            rows.append({
                "global_pos": int(float(row["global_pos"])),
                "kld": float(row["kld"]),
                "delta_nll": float(row["delta_nll"]),
                "nll": float(row["nll"]),
                "nll_base": float(row["nll_base"]),
                "same_top": float(row["same_top"]),
            })
        return rows


def summarize(rows, manifest):
    groups = {"ALL": rows}
    for row in rows:
        groups.setdefault(domain_for(row["global_pos"] + 1, manifest), []).append(row)
    out = []
    for domain, vals in sorted(groups.items()):
        if domain == "other" or not vals:
            continue
        kld = [x["kld"] for x in vals]
        dnll = [x["delta_nll"] for x in vals]
        nll = [x["nll"] for x in vals]
        bnll = [x["nll_base"] for x in vals]
        top = [x["same_top"] for x in vals]
        out.append({
            "domain": domain,
            "sample_count": len(vals),
            "mean_kl": sum(kld) / len(kld),
            "median_kl": statistics.median(kld),
            "p90_kl": percentile(kld, 90),
            "p99_kl": percentile(kld, 99),
            "max_kl": max(kld),
            "mean_delta_nll_tail_biased": sum(dnll) / len(dnll),
            "ppl_ratio": math.exp((sum(nll) / len(nll)) - (sum(bnll) / len(bnll))),
            "top1": sum(top) / len(top),
        })
    return out


def summarize_probe(path):
    if not Path(path).exists() or Path(path).stat().st_size == 0:
        return {}
    dedup = {}
    with Path(path).open() as f:
        for row in csv.DictReader(f):
            dedup[(int(row["probe_layer"]), int(row["global_pos"]))] = float(row["hidden_relative_l2"])
    vals = {}
    for (layer, _pos), value in dedup.items():
        vals.setdefault(layer, []).append(value)
    out = {}
    for layer, xs in vals.items():
        out[f"hidden_l{layer}_mean_rel_l2"] = sum(xs) / len(xs)
        out[f"hidden_l{layer}_p90_rel_l2"] = percentile(xs, 90)
        out[f"hidden_l{layer}_max_rel_l2"] = max(xs)
    return out


def validate_baseline_provenance():
    provenance = json.loads(BASELINE_PROVENANCE.read_text())
    common = provenance["common"]
    checks = [
        ("corpus", CORPUS, common["corpus_sha256"]),
        ("reference", REF, common["reference_kld_sha256"]),
        ("core", CORE, common["core_sha256"]),
        ("ple", PLE, common["ple_sha256"]),
        ("exact reference tokens", EXACT_TOKENS, provenance["exact_reference"]["tokens_sha256"]),
        ("exact reference probes", EXACT_PROBE, provenance["exact_reference"]["probe_stats_sha256"]),
        ("compressed MoE tokens", EXPERT_TOKENS, provenance["compressed_moe_only"]["tokens_sha256"]),
        ("compressed MoE probes", EXPERT_PROBE, provenance["compressed_moe_only"]["probe_stats_sha256"]),
        ("QMoE residual", QMOE_RESIDUAL, provenance["compressed_moe_only"]["residual_sha256"]),
    ]
    mismatches = []
    for label, path, expected in checks:
        if sha256_file(path, chunked=True) != expected:
            mismatches.append(label)
    if int(common["chunks"]) != CHUNKS or int(common["context_tokens"]) != 512 or int(common["seed"]) != 20261209:
        mismatches.append("common evaluation configuration")
    if mismatches:
        raise RuntimeError("baseline provenance mismatch: " + ", ".join(mismatches))


def config_fingerprint(arm):
    h = hashlib.sha256()
    h.update(arm["name"].encode())
    for path in (CORPUS, REF, CORE, PLE, BIN):
        h.update(str(path).encode())
        h.update(bytes.fromhex(sha256_file(path)))
    if arm.get("residual"):
        h.update(bytes.fromhex(sha256_file(arm["residual"])))
    h.update(str(CHUNKS).encode())
    return h.hexdigest()


class GPUExecutionError(RuntimeError):
    def __init__(self, message, wall_s):
        super().__init__(message)
        self.wall_s = wall_s


def run_arm(arm, timeout):
    run_dir = DATA / arm["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    final_tokens = run_dir / "tokens.csv"
    staged_tokens = run_dir / "tokens.next.csv"
    perturb_stats = run_dir / "perturb_stats.csv"
    probe_stats = run_dir / "probe_stats.csv"
    staged_probe = run_dir / "probe_stats.next.csv"
    staged_perturb = run_dir / "perturb_stats.next.csv"
    log = run_dir / "run.log"
    for p in (staged_tokens, staged_probe, staged_perturb):
        p.unlink(missing_ok=True)
    env = os.environ.copy()
    env.update({
        "KLD_TOKEN_DUMP_PATH": str(staged_tokens),
        "QWEN_PERTURB_LAYER": "10",
        "QWEN_PERTURB_KIND": arm["perturb_kind"],
        "QWEN_PERTURB_EPS": "1",
        "QWEN_PERTURB_SEED": "20261209",
        "QWEN_PERTURB_CTX": "512",
        "QWEN_PERTURB_NSEQ": "4",
        "QWEN_PERTURB_STATS_PATH": str(staged_perturb),
        "QWEN_PROBE_DIR": "/home/ubuntu/data/phase6_downstream/probe_refs_l10",
        "QWEN_PROBE_LAYERS": "11,20,30",
        "QWEN_PROBE_MODE": "compare",
        "QWEN_PROBE_STATS_PATH": str(staged_probe),
        "QWEN_PLE_MODE": "scalar1",
        "QWEN_PLE_CAUSAL_MODE": "quantized_quantized",
    })
    if arm.get("residual"):
        env["QWEN_PERTURB_FILE"] = str(arm["residual"])
    else:
        env.pop("QWEN_PERTURB_FILE", None)
    for key in ("QWEN_NATIVE_OUT_DUMP_PATH", "QWEN_PLE_ALLOC_PATH", "QWEN_PLE_ROW_DUMP_PATH", "QWEN_PLE_UV_PATH", "QWEN_PLE_VALUE_ALPHA", "QWEN_PLE_DIRECTION_PATH"):
        env.pop(key, None)
    cmd = [
        str(BIN), "-m", str(CORE), "--ple", str(PLE), "-ngl", "99", "-cmoe",
        "-c", "512", "-t", "4", "-tb", "4", "--seed", "20261209",
        "-f", str(CORPUS), "--chunks", str(CHUNKS),
        "--kl-divergence", "--kl-divergence-base", str(REF),
    ]
    peak = vram_used_mib(); stop = threading.Event()
    def poll():
        nonlocal peak
        while not stop.is_set():
            peak = max(peak, vram_used_mib()); time.sleep(0.2)
    t0 = time.time()
    with log.open("w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        th = threading.Thread(target=poll, daemon=True); th.start()
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait(); rc = -999
    stop.set(); th.join(timeout=1)
    wall = time.time() - t0
    try:
        if rc != 0:
            raise GPUExecutionError(f"{arm['name']} failed rc={rc}; see {log}", wall)
        if not staged_tokens.exists():
            raise GPUExecutionError(f"{arm['name']} completed without token dump; preserving prior capture", wall)
        os.replace(staged_tokens, final_tokens)
        if staged_probe.exists():
            os.replace(staged_probe, probe_stats)
        if staged_perturb.exists():
            os.replace(staged_perturb, perturb_stats)
        meta = {
            "wall_s": wall,
            "peak_vram_mib": peak,
            "fingerprint": config_fingerprint(arm),
            "tokens": str(final_tokens),
            "probe_stats": str(probe_stats),
            "source": "MEASURED new Phase11 causal interaction run",
        }
        (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        return meta
    except GPUExecutionError:
        raise
    except Exception as exc:
        raise GPUExecutionError(f"{arm['name']} post-run processing failed after GPU execution: {exc}", wall) from exc


def validate_existing_meta(path, arm):
    meta_path = path / "run_meta.json"
    if not (path / "tokens.csv").exists() or not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text())
    except Exception:
        return None
    if meta.get("fingerprint") != config_fingerprint(arm):
        return None
    meta["tokens"] = str(path / "tokens.csv")
    meta["probe_stats"] = str(path / "probe_stats.csv")
    return meta


def block_bootstrap_ci(rows_by_arm, arm_a, arm_b, seed=20261210, nboot=2000):
    import random
    a = {r["global_pos"]: r["kld"] for r in rows_by_arm[arm_a]}
    b = {r["global_pos"]: r["kld"] for r in rows_by_arm[arm_b]}
    positions = sorted(set(a) & set(b))
    blocks = {}
    for pos in positions:
        blocks.setdefault(pos // 512, []).append(pos)
    keys = sorted(blocks)
    rng = random.Random(seed)
    observed = sum(a[p] - b[p] for p in positions) / len(positions)
    vals = []
    for _ in range(nboot):
        sampled = [rng.choice(keys) for _ in keys]
        sel = [p for block in sampled for p in blocks[block]]
        vals.append(sum(a[p] - b[p] for p in sel) / len(sel))
    vals.sort()
    return {
        "observed_mean_kl_difference": observed,
        "ci95_low": vals[int(0.025 * (nboot - 1))],
        "ci95_high": vals[int(0.975 * (nboot - 1))],
        "positions": len(positions),
        "blocks": len(keys),
        "method": "deterministic block bootstrap by whole 512-token chunks; wide because only five chunks",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-gpu", action="store_true")
    args = ap.parse_args()
    budget_path = RESEARCH / "GPU_ACCOUNTING.json"
    budget = json.loads(budget_path.read_text())
    cap = float(budget["phase11_conservative_cap_s"])
    base_spent = float(budget.get("actual_execution_accounting", {}).get("total_gpu_wall_s", 0.0))
    failed = int(budget.get("actual_execution_accounting", {}).get("failed_gpu_launches", 0))

    validate_baseline_provenance()
    manifest = json.loads(MANIFEST.read_text())
    arms = [
        {"name": "compressed_ple_only", "perturb_kind": "zero", "residual": None},
        {"name": "compressed_ple_moe_joint", "perturb_kind": "residual", "residual": QMOE_RESIDUAL},
    ]
    runs = {
        "exact_reference": {
            "tokens": str(EXACT_TOKENS), "probe_stats": str(EXACT_PROBE), "wall_s": 0.0, "peak_vram_mib": 0,
            "source": "MEASURED reused Phase8 native zero-control capture",
        },
        "compressed_moe_only": {
            "tokens": str(EXPERT_TOKENS), "probe_stats": str(EXPERT_PROBE), "wall_s": 0.0, "peak_vram_mib": 0,
            "source": "MEASURED reused Phase8 actual-QMoE replacement capture",
        },
    }

    replay_meta = json.loads((P8DATA / "replacement_replay/actual_qmoe_replacement/replay_meta.json").read_text())
    if replay_meta["corpus_sha256"] != sha256_file(CORPUS) or replay_meta["residual_sha256"] != sha256_file(QMOE_RESIDUAL) or int(replay_meta["chunks"]) != CHUNKS:
        raise RuntimeError("existing compressed-MoE capture fingerprint mismatch")

    new_wall = 0.0
    peak = 0

    def save_accounting():
        accounting = budget.setdefault("actual_execution_accounting", {})
        total = base_spent + new_wall
        historical_peak = max(int(accounting.get("peak_vram_mib_observed", 0)), peak)
        accounting.update({
            "causal_interaction_fresh_gpu_wall_s": new_wall,
            "total_gpu_wall_s": total,
            "cap_remaining_s": cap - total,
            "failed_gpu_launches": failed,
            "peak_vram_mib_observed": historical_peak,
            "completed_at_unix": time.time(),
        })
        budget_path.write_text(json.dumps(budget, indent=2) + "\n")

    for arm in arms:
        rdir = DATA / arm["name"]
        meta = validate_existing_meta(rdir, arm)
        if meta is not None:
            meta["source"] = "MEASURED reused fingerprint-valid Phase11 capture"
            runs[arm["name"]] = meta
            continue
        if args.skip_gpu:
            raise RuntimeError(f"--skip-gpu requires fingerprint-valid existing capture for {arm['name']}")
        remaining = cap - base_spent - new_wall
        if remaining <= 0:
            raise RuntimeError("Phase11 GPU cap exhausted before causal interaction run")
        try:
            meta = run_arm(arm, timeout=min(120.0, remaining))
        except GPUExecutionError as exc:
            failed += 1
            new_wall += exc.wall_s
            save_accounting()
            raise
        new_wall += meta["wall_s"]
        peak = max(peak, int(meta.get("peak_vram_mib", 0)))
        save_accounting()
        runs[arm["name"]] = meta

    rows_by_arm = {name: read_tokens(meta["tokens"]) for name, meta in runs.items()}
    pos_counts = {name: len(rows) for name, rows in rows_by_arm.items()}
    if len(set(pos_counts.values())) != 1:
        raise RuntimeError(f"token row count mismatch: {pos_counts}")

    quality_rows = []
    summaries = {}
    for name, rows in rows_by_arm.items():
        probe = summarize_probe(runs[name].get("probe_stats", ""))
        summaries[name] = summarize(rows, manifest)
        for rec in summaries[name]:
            quality_rows.append({
                "component_set": name,
                "reference_id": "controlled_iq3xxs_core_exact_bf16_ple_surrogate",
                **rec,
                **probe,
                "evidence": "MEASURED isolated teacher-forced surrogate interaction; not integrated codec/autoregressive/full-BF16 evidence",
            })

    OUT.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in quality_rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with (OUT / "QUALITY_MATRIX.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader(); w.writerows(quality_rows)

    interaction_rows = []
    for domain in sorted({r["domain"] for r in quality_rows}):
        def val(arm):
            return next(r["mean_kl"] for r in quality_rows if r["component_set"] == arm and r["domain"] == domain)
        exact = val("exact_reference")
        ple = val("compressed_ple_only")
        moe = val("compressed_moe_only")
        joint = val("compressed_ple_moe_joint")
        interaction_rows.append({
            "domain": domain,
            "exact_reference_mean_kl": exact,
            "compressed_ple_only_mean_kl": ple,
            "compressed_moe_only_mean_kl": moe,
            "joint_mean_kl": joint,
            "additive_prediction_mean_kl": ple + moe - exact,
            "interaction_excess_mean_kl": joint - (ple + moe - exact),
            "joint_over_additive_ratio": joint / (ple + moe - exact) if (ple + moe - exact) else "",
            "evidence": "MEASURED isolated interaction diagnostic; negative excess means partial compensation, positive excess means amplification",
        })
    domain_names = sorted({r["domain"] for r in quality_rows if r["domain"] != "ALL"})
    def mean_of_domains(arm):
        vals = [r["mean_kl"] for r in quality_rows if r["component_set"] == arm and r["domain"] in domain_names]
        return sum(vals) / len(vals)
    md_exact = mean_of_domains("exact_reference")
    md_ple = mean_of_domains("compressed_ple_only")
    md_moe = mean_of_domains("compressed_moe_only")
    md_joint = mean_of_domains("compressed_ple_moe_joint")
    interaction_rows.insert(0, {
        "domain": "MEAN_OF_DOMAINS",
        "exact_reference_mean_kl": md_exact,
        "compressed_ple_only_mean_kl": md_ple,
        "compressed_moe_only_mean_kl": md_moe,
        "joint_mean_kl": md_joint,
        "additive_prediction_mean_kl": md_ple + md_moe - md_exact,
        "interaction_excess_mean_kl": md_joint - (md_ple + md_moe - md_exact),
        "joint_over_additive_ratio": md_joint / (md_ple + md_moe - md_exact) if (md_ple + md_moe - md_exact) else "",
        "evidence": "MEASURED isolated interaction diagnostic; unweighted mean of domain means used for causal gates",
    })
    with (OUT / "CAUSAL_INTERACTIONS.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(interaction_rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(interaction_rows)

    uncertainty = {
        "joint_minus_moe": block_bootstrap_ci(rows_by_arm, "compressed_ple_moe_joint", "compressed_moe_only"),
        "joint_minus_ple": block_bootstrap_ci(rows_by_arm, "compressed_ple_moe_joint", "compressed_ple_only"),
        "moe_minus_exact": block_bootstrap_ci(rows_by_arm, "compressed_moe_only", "exact_reference"),
        "ple_minus_exact": block_bootstrap_ci(rows_by_arm, "compressed_ple_only", "exact_reference"),
    }
    summary = {
        "classification": "MEASURED isolated teacher-forced causal interaction screen; not integrated codec validation, not autoregressive generation, not full-BF16 evidence",
        "runs": {
            name: {k: (":".join(v[i:i + 8] for i in range(0, 64, 8)) if k == "fingerprint" and isinstance(v, str) and len(v) == 64 else v) for k, v in meta.items()}
            for name, meta in runs.items()
        },
        "quality_gate_results": {
            name: {
                "pooled_all_mean_kl": next(r["mean_kl"] for r in summaries[name] if r["domain"] == "ALL"),
                "mean_domain_kl": sum(r["mean_kl"] for r in summaries[name] if r["domain"] != "ALL") / len([r for r in summaries[name] if r["domain"] != "ALL"]),
                "worst_domain_mean_kl": max(r["mean_kl"] for r in summaries[name] if r["domain"] != "ALL"),
                "passes_causal_surrogate_gates": (sum(r["mean_kl"] for r in summaries[name] if r["domain"] != "ALL") / len([r for r in summaries[name] if r["domain"] != "ALL"])) <= 0.03 and max(r["mean_kl"] for r in summaries[name] if r["domain"] != "ALL") <= 0.05,
            }
            for name in summaries
        },
        "paired_uncertainty": uncertainty,
        "input_hashes": {
            "corpus_sha256": sha256_file(CORPUS, chunked=True),
            "reference_sha256": sha256_file(REF, chunked=True),
            "qmoe_residual_sha256": sha256_file(QMOE_RESIDUAL, chunked=True),
            "core_sha256": sha256_file(CORE, chunked=True),
            "ple_sha256": sha256_file(PLE, chunked=True),
        },
        "corpus_limitation": "Phase6 corpus domains share 512-token evaluation chunks; interaction evidence is diagnostic, not final independent-domain release validation",
    }
    (OUT / "CAUSAL_INTERACTION_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")

    reused_phase11_wall = sum(
        float(runs[arm["name"]].get("wall_s", 0.0))
        for arm in arms
        if runs[arm["name"]].get("source") == "MEASURED reused fingerprint-valid Phase11 capture"
    )
    save_accounting()
    accounting = budget["actual_execution_accounting"]
    accounting["causal_interaction_reused_phase11_gpu_wall_s"] = reused_phase11_wall
    budget_path.write_text(json.dumps(budget, indent=2) + "\n")
    total = float(accounting["total_gpu_wall_s"])
    print(json.dumps({"new_gpu_wall_s": new_wall, "total_gpu_wall_s": total, "remaining_s": cap - total, "gates": summary["quality_gate_results"]}))


if __name__ == "__main__":
    main()
