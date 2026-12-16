"""Measure one-slot b13368 allocations and completion timings on the selected GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


def post(base, endpoint, payload, timeout=300):
    req = Request(base + endpoint, json.dumps(payload).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)


def needle(base, articles, ctx):
    def encode(text):
        return post(base, "/tokenize", dict(content=text, add_special=False))["tokens"]

    key = "583194"
    fact = encode(f"\nThe archive access number for Lake Alder is {key}.\n")
    query = encode("\nQuestion: What is the archive access number for Lake Alder? "
                   "Answer with the six digits only.\nAnswer:")
    available = ctx - 64 - len(query) - len(fact)
    filler = []
    for article in articles:
        if article:
            filler.extend(encode(article + "\n\n"))
        if len(filler) >= available:
            break
    if len(filler) < available:
        raise ValueError("Insufficient filler")
    at = available // 2
    prompt = filler[:at] + fact + filler[at:available] + query
    response = post(base, "/completion", dict(prompt=prompt, n_predict=16, temperature=0,
                                             seed=42, cache_prompt=False), timeout=3600)
    timings = response["timings"]
    if response.get("truncated") or timings["prompt_n"] != len(prompt):
        raise RuntimeError(f"Prompt length mismatch: {timings}")
    output = response["content"]
    return dict(offset=at, expected=key, content=output, exact=output.strip() == key,
                found=bool(re.search(rf"(?<!\d){key}(?!\d)", output)), timings=timings,
                prompt_sha256=hashlib.sha256(json.dumps(prompt).encode()).hexdigest())


def measure(args, ctx, cache):
    filename = args.out.parent / f"{args.out.stem}-{ctx}-{cache}.log"
    command = [str(args.bin / "llama-server.exe"), "-m", str(args.model), "-ngl", "99",
               "-dev", args.device, "-fit", "off", "-np", "1", "-t", "2", "-fa", "on",
               "-c", str(ctx), "-b", "128", "-ub", "128", "-ctk", cache, "-ctv", cache,
               "-ot", "per_layer_token_embd=CPU", "-lm", "mmap", "-lzm", "on",
               "-lv", "4", "--no-warmup", "--port", str(args.port)]
    if args.host_kv:
        command.append("--no-kv-offload")
    base = f"http://127.0.0.1:{args.port}"
    result = dict(context=ctx, cache=cache, command=command, device=args.device,
                  fp32=os.getenv("GGML_VK_DISABLE_F16"), host_kv=args.host_kv)
    with filename.open("wb") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 600
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(base + "/health", timeout=5) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError):
                    time.sleep(1)
            else:
                raise RuntimeError(f"Startup failed or timed out: {process.poll()}")
            payload = dict(prompt="Write an essay on numerical methods in physics.", n_predict=64,
                           ignore_eos=True, temperature=0, seed=42, cache_prompt=False)
            if args.needle:
                result["needle"] = needle(base, json.loads(args.needle.read_bytes()), ctx)
            else:
                for run in ("cold", "repeat"):
                    result[run] = post(base, "/completion", payload)["timings"]
        except (OSError, RuntimeError) as error:
            result["error"] = str(error)
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=30)
    lines = filename.read_text(encoding="utf-8", errors="replace").splitlines()
    result["buffers"] = [line for line in lines if re.search(
        r"buffer size =|lazy read enabled|KV cache, size|K \(q|using device|[Oo]ut of memory|OutOfDeviceMemory", line)]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bin", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="Vulkan0")
    parser.add_argument("--contexts", nargs="+", type=int, default=[32768, 65536, 131072, 262144, 409600, 1048576])
    parser.add_argument("--cache", nargs="+", choices=["q8_0", "q4_0"], default=["q8_0", "q4_0"])
    parser.add_argument("--port", type=int, default=18403)
    parser.add_argument("--host-kv", action="store_true")
    parser.add_argument("--needle", type=Path, help="A/sample-long.json for a filled-context retrieval test")
    args = parser.parse_args()
    rows = []
    for ctx in args.contexts:
        for cache in args.cache:
            row = measure(args, ctx, cache)
            print(ctx, cache, row.get("error", row.get("needle", row.get("repeat"))), flush=True)
            rows.append(row)
            args.out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
