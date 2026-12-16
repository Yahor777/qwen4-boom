"""Small deterministic screening run. Store HumanEval completions for review before testing."""
import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import threading
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from quick_weights import ROOT, INVENTORY, MODELS

SOURCES = {
    "en": ("Salesforce/wikitext", "wikitext-2-raw-v1", "test"),
    "ru": ("wikimedia/wikipedia", "20231101.ru", "train"),
    "pl": ("wikimedia/wikipedia", "20231101.pl", "train"),
    "code": ("google-research-datasets/mbpp", "sanitized", "test"),
    "gsm": ("openai/gsm8k", "main", "test"),
    "humaneval": ("openai/openai_humaneval", "openai_humaneval", "test"),
}
for subject in ["abstract_algebra", "high_school_geography", "computer_security", "world_religions"]:
    SOURCES[subject] = ("cais/mmlu", subject, "test")


def rows(name):
    path = ROOT / (name + ".json")
    if not path.exists():
        dataset, config, split = SOURCES[name]
        url = f"https://datasets-server.huggingface.co/first-rows?dataset={dataset}&config={config}&split={split}"
        with urlopen(url, timeout=60) as response:
            path.write_bytes(response.read())
    return [entry["row"] for entry in json.loads(path.read_bytes())["rows"]]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def completion(port, prompt, limit, chat=True):
    base = f"http://127.0.0.1:{port}"
    if chat:
        url = base + "/v1/chat/completions"
        payload = dict(messages=[dict(role="user", content=prompt)], max_tokens=limit,
                       chat_template_kwargs={"enable_thinking": False})
    else:
        url = base + "/completion"
        payload = dict(prompt=prompt, n_predict=limit, stop=["\ndef ", "\nclass ", "\nif __name__", "\n#"])
    payload.update(temperature=0, seed=42)
    request = Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urlopen(request, timeout=360) as response:
        result = json.load(response)
    if chat:
        return result["choices"][0]["message"]["content"].strip()
    return result["content"]


def tasks(port):
    for name in SOURCES:
        if SOURCES[name][0] != "cais/mmlu":
            continue
        for i, item in enumerate(rows(name)[:2]):
            choices = "\n".join(f"{k}. {v}" for k, v in zip("ABCD", item["choices"]))
            prompt = f"Reply only with the letter A, B, C or D.\n{item['question']}\n{choices}"
            answer = completion(port, prompt, 8)
            match = re.match(r"^([ABCD])\b", answer)
            gold = "ABCD"[item["answer"]]
            yield dict(task="mmlu", subject=name, index=i, prompt_sha=digest(prompt.encode()),
                       gold=gold, output=answer, correct=bool(match and match[1] == gold))
    for i, item in enumerate(rows("gsm")[:4]):
        prompt = "Return only the final numeric answer without units.\n" + item["question"]
        answer = completion(port, prompt, 32)
        gold = item["answer"].split("####")[-1].strip().replace(",", "")
        prediction = answer.replace(",", "").strip().rstrip(".")
        yield dict(task="gsm8k", index=i, prompt_sha=digest(prompt.encode()),
                   gold=gold, output=answer, correct=prediction == gold)
    for item in rows("humaneval")[:3]:
        prompt = item["prompt"]
        answer = completion(port, prompt, 180, chat=False)
        yield dict(task="humaneval", index=item["task_id"], prompt_sha=digest(prompt.encode()),
                   test_sha=digest(item["test"].encode()), output=answer)


def task_run(args, common):
    path = ROOT / f"{args.name}-tasks.json"
    server = None
    with (ROOT / f"{args.name}-server.log").open("wb") as logs:
        try:
            if not args.attach:
                cmd = [str(ROOT / args.backend / "llama-server.exe"), *common, "-c", "2048",
                       "-np", "1", "--port", str(args.port)]
                server = subprocess.Popen(cmd, stdout=logs, stderr=subprocess.STDOUT)
            for _ in range(300):
                if server and server.poll() is not None:
                    raise RuntimeError(f"Server exited with {server.returncode}")
                try:
                    with urlopen(f"http://127.0.0.1:{args.port}/health", timeout=5):
                        break
                except URLError:
                    time.sleep(1)
            else:
                raise TimeoutError("Server not ready")
            results = []
            for item in tasks(args.port):
                results.append(item)
                path.write_text(json.dumps(results, indent=2), encoding="utf-8")
                print(args.name, item["task"], item.get("correct"), flush=True)
        finally:
            if server:
                server.terminate()
                server.wait(timeout=30)


def number(log, pattern):
    match = re.search(pattern + r"\s*([0-9.]+)", log)
    if not match:
        raise ValueError(f"Missing {pattern} in {log[-500:]}")
    return float(match[1])


def reference_run(cmd, target):
    """Stream large llama.cpp writes in small blocks on the Windows VM."""
    import _winapi
    import msvcrt
    import shutil
    import uuid

    pipe = "\\\\.\\pipe\\qwen-" + uuid.uuid4().hex
    handle = _winapi.CreateNamedPipe(pipe, 1, 0, 1, 0, 262144, 0, 0)
    errors = []

    def receive():
        try:
            _winapi.ConnectNamedPipe(handle)
            fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
            with os.fdopen(fd, "rb", buffering=0) as source, target.open("wb", buffering=0) as dest:
                shutil.copyfileobj(source, dest, length=262144)
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=receive, daemon=True)
    thread.start()
    proc = subprocess.run([*cmd[:-1], pipe], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          timeout=3600, check=True)
    thread.join(timeout=60)
    if thread.is_alive():
        raise TimeoutError("Logit pipe did not finish")
    if errors:
        raise errors[0]
    return proc


def validate_base(path):
    with path.open("rb") as stream:
        magic, ctx, vocab, chunks = struct.unpack("<8siii", stream.read(20))
    if (magic, ctx, vocab, chunks) != (b"_logits_", 256, 248320, 2):
        raise ValueError(f"Unexpected Q8_0 reference header in {path}")
    expected = 20 + chunks * (4 * ctx + (ctx // 2 - 1) * (vocab + 4) * 2)
    if path.stat().st_size != expected:
        raise ValueError(f"Incomplete logits in {path}")


def perplexity(args, common):
    results = {}
    for domain in ("en", "ru", "pl", "code"):
        field = "code" if domain == "code" else "text"
        data = "\n\n".join(r[field] for r in rows(domain) if r[field]).encode()
        corpus = ROOT / f"test-{domain}.txt"
        corpus.write_bytes(data)
        base = ROOT / f"q8-{domain}-{digest(data)[:16]}.bin"
        cmd = [str(ROOT / args.backend / "llama-perplexity.exe"), *common, "-c", "256",
               "-b", "256", "-ub", "256", "--chunks", "2", "-f", str(corpus)]
        if args.mode == "reference":
            if args.name != "unsloth":
                raise ValueError("Only Q8_0 may produce base logits")
            cmd.extend(["--kl-divergence-base", str(base.with_suffix(".tmp"))])
        elif args.mode == "kl":
            validate_base(base)
            cmd.extend(["--kl-divergence", "--kl-divergence-base", str(base)])
        prefix = f"{args.name}-{args.mode}"
        path = ROOT / f"{prefix}-{domain}.log"
        for attempt in range(2):
            if args.mode == "reference" and os.name == "nt":
                proc = reference_run(cmd, base.with_suffix(".tmp"))
            else:
                proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1200)
            path.write_bytes(proc.stdout)
            proc.check_returncode()
            log = proc.stdout.decode("utf-8", errors="replace")
            if ("Same top p:" if args.mode == "kl" else "Final estimate: PPL =") in log:
                break
        item = dict(command=cmd, sha256=digest(data))
        if args.mode == "kl":
            item.update(ppl=number(log, r"Mean PPL\(Q\)\s*:"), kl=number(log, r"Mean\s+KLD:"),
                        kl_p99=number(log, r"99\.0%\s+KLD:"), same_top_pct=number(log, r"Same top p:"))
        else:
            item.update(ppl=number(log, r"Final estimate: PPL ="))
            if args.mode == "reference":
                validate_base(base.with_suffix(".tmp"))
                base.with_suffix(".tmp").replace(base)
                item.update(logits=str(base), size=base.stat().st_size, logits_sha=digest(base.read_bytes()))
        results[domain] = item
        print(prefix, domain, item, flush=True)
        (ROOT / f"{prefix}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--model", type=Path)
    parser.add_argument("mode", choices=["tasks", "reference", "kl", "ppl"])
    parser.add_argument("--port", type=int, default=18301)
    parser.add_argument("--attach", action="store_true")
    parser.add_argument("--backend", default="cuda")
    parser.add_argument("--gpu-layers", type=int, help="Override offload for partially resident GGUFs")
    args = parser.parse_args()
    if not re.fullmatch(r"[\w.-]+", args.name):
        parser.error("Invalid run name")
    if args.model:
        if args.name in MODELS:
            parser.error("Choose a new name for a custom model")
        model = args.model.resolve(strict=True)
    elif args.name == "tenet-mix":
        model = ROOT.parent / "C" / "tenet-mix-00001-of-00002.gguf"
    elif args.name in MODELS:
        first = next(f for f in INVENTORY[args.name]["files"] if MODELS[args.name] in f["path"])
        model = ROOT / Path(first["path"]).name
    else:
        parser.error("Custom models require --model")
    layers = "11" if args.name == "unsloth" else "99"
    if args.gpu_layers is not None:
        layers = str(args.gpu_layers)
    common = ["-m", str(model), "-ot", "per_layer_token_embd=CPU", "-ngl", layers, "-t", "12",
              "-fa", "on"]
    if args.mode == "tasks":
        common.append("--no-warmup")
        task_run(args, common)
    else:
        perplexity(args, common)
