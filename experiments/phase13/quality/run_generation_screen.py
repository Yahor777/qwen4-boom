#!/usr/bin/env python3
"""Controlled autoregressive generation screen for sparse external PLE replacements."""
import argparse, ast, json, os, re, struct, subprocess, sys, threading, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).parent))
import build_ple_replacements as enc

DATA = Path("/home/ubuntu/data/phase13_quality")
OUT = ROOT / "results/phase13/quality/generation"
CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
PLE = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
BIN = Path("/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-cli")
RESEARCH = ROOT / "research/phase13/quality"

PROMPTS = {
    "python_add": {
        "prompt": "Write one Python function add(a,b) that returns their sum.",
        "n": 80,
    },
    "arith_json": {
        "prompt": "Return only compact JSON with key answer for 2+2. No markdown.",
        "n": 48,
    },
    "russian_capital": {
        "prompt": "Ответь одним словом: какая столица Польши?",
        "n": 32,
    },
}

def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def read_plex(path):
    with open(path, "rb") as f:
        magic, ver, width, count = struct.unpack("<8sIIQ", f.read(24))
        assert magic == b"PLEXR1\0\0" and ver == 1 and width == 128
        ids = np.empty(count, dtype=np.uint32)
        rows = np.empty((count, 128), dtype=np.float32)
        for i in range(count):
            ids[i] = struct.unpack("<I", f.read(4))[0]
            rows[i] = np.frombuffer(f.read(512), dtype="<f4")
    return ids, rows

def encode_rows(codec, ids):
    rows = enc.load_rows(ids.astype(np.uint32))
    if codec == "bf16_exact":
        return rows
    if codec == "gguf_q8_0":
        return enc.codec_q8(rows).astype(np.float32)
    if codec == "gguf_q4_0":
        return enc.codec_q4(rows).astype(np.float32)
    if codec == "gguf_iq4_nl":
        return enc.codec_iq4(rows).astype(np.float32)
    if codec.startswith("scalar_lloyd"):
        return enc.codec_scalar(rows, int(codec[len("scalar_lloyd")])).astype(np.float32)
    if codec == "pvq17_m17":
        q, _ = enc.pvq17_encode(rows, ids.astype(np.uint32))
        return q.astype(np.float32)
    if codec in ("cps3_hybrid_exc", "cp2_mlp33"):
        phase14 = str(ROOT / "experiments/phase14/quality")
        if phase14 not in sys.path:
            sys.path.insert(0, phase14)
        if codec == "cps3_hybrid_exc":
            import build_cps3_replacements as builder
        else:
            import build_cp2_replacements as builder
        transport, _encode_s = builder.encode_selected_rows(ids.astype(np.uint32), batch_rows=max(1, len(ids)))
        decoded, _info = builder.decode_hybrid(ids.astype(np.uint32), transport)
        return decoded.astype(np.float32)
    raise KeyError(codec)

def extend_cache(codec, path, new_ids):
    old_ids, old_rows = read_plex(path)
    new_ids = np.array(sorted(set(map(np.uint32, new_ids)) - set(map(np.uint32, old_ids.tolist()))), dtype=np.uint32)
    if not len(new_ids):
        return 0
    new_rows = encode_rows(codec, new_ids)
    ids = np.concatenate([old_ids, new_ids])
    rows = np.concatenate([old_rows, new_rows], axis=0)
    enc.write_replacement(path, ids, rows)
    return len(new_ids)

def monitor(stop, peak):
    while not stop.is_set():
        try:
            out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True, timeout=2)
            peak[0] = max(peak[0], max(int(x.strip()) for x in out.splitlines() if x.strip()))
        except Exception:
            pass
        stop.wait(0.5)

def save_accounting(wall, failed, peak, label):
    path = RESEARCH / "GPU_ACCOUNTING.json"
    budget = json.loads(path.read_text())
    acc = budget.setdefault("actual_execution_accounting", {})
    acc["total_gpu_wall_s"] = float(acc.get("total_gpu_wall_s", 0.0)) + wall
    acc["failed_gpu_launches"] = int(acc.get("failed_gpu_launches", 0)) + failed
    acc["peak_vram_mib_observed"] = max(int(acc.get("peak_vram_mib_observed", 0)), int(peak))
    acc.setdefault("completed_launches", []).append({"label": label, "wall_s": wall, "peak_vram_mib": peak, "failed": failed})
    path.write_text(json.dumps(budget, indent=2) + "\n")

def run_cli(codec, prompt_name, iteration, missing_path, strict=False):
    spec = PROMPTS[prompt_name]
    log = OUT / f"{codec}_{prompt_name}_iter{iteration}{'_strict' if strict else ''}.log"
    env = os.environ.copy()
    env.update({
        "QWEN_PLE_MODE": "external",
        "QWEN_PLE_EXTERNAL_PATH": str(DATA / "replacements" / f"{codec}.plexr1"),
    })
    if not strict:
        env["QWEN_PLE_EXTERNAL_ALLOW_MISSING"] = "1"
        env["QWEN_PLE_EXTERNAL_MISSING_PATH"] = str(missing_path)
    cmd = [str(BIN), "-m", str(CORE), "--ple", str(PLE), "-ngl", "99", "-cmoe", "-c", "1024", "-b", "512", "-t", "4", "--seed", "20261210", "--temp", "0", "--single-turn", "-p", spec["prompt"], "-n", str(spec["n"]), "--no-display-prompt"]
    peak = [0]; stop = threading.Event(); th = threading.Thread(target=monitor, args=(stop, peak), daemon=True); th.start()
    t0 = time.perf_counter()
    with open(log, "w") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        rc = p.wait()
    wall = time.perf_counter() - t0
    stop.set(); th.join(timeout=1)
    save_accounting(wall, 0 if rc == 0 else 1, peak[0], f"generation_{codec}_{prompt_name}_iter{iteration}{'_strict' if strict else ''}")
    return rc, wall, peak[0], log

def extract_response(log, prompt):
    txt = log.read_text(errors="replace")
    pos = txt.find("> " + prompt)
    if pos >= 0:
        txt = txt[pos + len("> " + prompt):]
    txt = re.sub(r"\[ Prompt:.*", "", txt, flags=re.S)
    if "[End thinking]" in txt:
        txt = txt.split("[End thinking]", 1)[1]
    else:
        txt = txt.replace("[Start thinking]", "")
    return txt.strip()

def safe_eval_add_expression(node, env):
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValueError("unknown name")
        return env[node.id]
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
        left = safe_eval_add_expression(node.left, env)
        right = safe_eval_add_expression(node.right, env)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        return left * right
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -safe_eval_add_expression(node.operand, env)
    raise ValueError("unsupported expression")


def safe_add_unit_test(code):
    tree = ast.parse(code)
    funcs = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "add"]
    if len(funcs) != 1:
        return False
    fn = funcs[0]
    positional = list(fn.args.posonlyargs) + list(fn.args.args)
    if len(positional) != 2 or fn.args.vararg is not None or fn.args.kwarg is not None or fn.args.kwonlyargs:
        return False
    body = list(fn.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    if len(body) != 1 or not isinstance(body[0], ast.Return) or body[0].value is None:
        return False
    names = [x.arg for x in positional]
    for a, b, expected in [(2, 3, 5), (-1, 1, 0)]:
        got = safe_eval_add_expression(body[0].value, {names[0]: a, names[1]: b})
        if got != expected:
            return False
    return True


def evaluate(task, response):
    if task == "python_add":
        m = re.search(r"```python\s*(.*?)```", response, re.S)
        code = m.group(1) if m else response
        try:
            ok = safe_add_unit_test(code)
            return {"code_present": bool(m or "def add" in response), "unit_test_pass": bool(ok), "evaluation_method": "safe AST interpretation; model output is never executed"}
        except Exception as e:
            return {"code_present": bool(m or "def add" in response), "unit_test_pass": False, "error": type(e).__name__, "evaluation_method": "safe AST interpretation; model output is never executed"}
    if task == "arith_json":
        try:
            mm = re.search(r"\{[^{}]*\}", response, re.S)
            obj = json.loads(mm.group(0)) if mm else {}
            return {"json_parse": bool(mm), "answer_correct": obj.get("answer") in (4, "4")}
        except Exception:
            return {"json_parse": False, "answer_correct": False}
    if task == "russian_capital":
        return {"answer_contains_warsaw": "варшав" in response.lower()}
    return {}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codecs", default="bf16_exact,gguf_iq4_nl,pvq17_m17")
    ap.add_argument("--max-iters", type=int, default=4)
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.score_only:
        path = ROOT / "results/phase13/quality/GENERATION_SCREEN.json"
        data = json.loads(path.read_text())
        for r in data["records"]:
            log_path = OUT / Path(r["log"]).name
            response = extract_response(log_path, PROMPTS[r["task"]]["prompt"])
            r["response"] = response
            r["checks"] = evaluate(r["task"], response)
        data["scoring_correction"] = "reasoning stripped before scoring; code checked by safe AST interpretation without executing model output"
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps({"event": "phase13_generation_rescored", "records": len(data["records"])}, indent=2))
        return
    records = []
    for codec in [x.strip() for x in args.codecs.split(",") if x.strip()]:
        cache = DATA / "replacements" / f"{codec}.plexr1"
        for task in PROMPTS:
            missing_path = OUT / f"{codec}_{task}_missing.txt"
            missing_path.unlink(missing_ok=True)
            converged = False
            total_added = 0
            final_log = None
            for iteration in range(1, args.max_iters + 1):
                if missing_path.exists(): missing_path.unlink()
                rc, wall, peak, log = run_cli(codec, task, iteration, missing_path, strict=False)
                final_log = log
                if rc != 0:
                    break
                missing = []
                if missing_path.exists():
                    missing = sorted(set(int(x) for x in missing_path.read_text().split() if x.strip()))
                if not missing:
                    converged = True
                    break
                total_added += extend_cache(codec, cache, missing)
            strict_rc = None
            if converged:
                strict_rc, wall, peak, strict_log = run_cli(codec, task, iteration, missing_path, strict=True)
                final_log = strict_log
                if strict_rc != 0:
                    converged = False
            response = extract_response(final_log, PROMPTS[task]["prompt"])
            checks = evaluate(task, response)
            records.append({
                "codec": codec, "task": task, "converged_full_coverage": converged,
                "iterations": iteration, "cache_rows_added": total_added, "strict_rc": strict_rc,
                "log": str(final_log), "log_sha256": sha256_file(final_log), "response": response,
                "checks": checks,
            })
            print(json.dumps({"codec": codec, "task": task, "converged": converged, "checks": checks}, ensure_ascii=False), flush=True)
    out = ROOT / "results/phase13/quality/GENERATION_SCREEN.json"
    out.write_text(json.dumps({"schema": "qwen4boom.phase13.generation-screen.v1", "evidence": "controlled autoregressive external replacement; not integrated packed codec; T4 speed is not RX570", "records": records}, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"event": "phase13_generation_complete", "records": len(records), "converged": sum(r["converged_full_coverage"] for r in records)}, indent=2))

if __name__ == "__main__":
    main()
