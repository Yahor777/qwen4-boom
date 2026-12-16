"""Calibrate and requantize the published Tenet Q4_K_M split on Windows."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen

from quick_weights import INVENTORY, MODELS, ROOT, TENET_Q4

OUT = ROOT.parent / "C"
CORPUS = OUT / "tenet-calib.txt"
IMATRIX = OUT / "tenet-imatrix.gguf"
MODEL = ROOT / next(Path(f["path"]).name for f in INVENTORY[TENET_Q4]["files"]
                    if f["path"].startswith(MODELS[TENET_Q4]) and "00001-of" in f["path"])
SOURCES = {
    "en": "first-rows?dataset=Salesforce/wikitext&config=wikitext-2-raw-v1&split=train",
    "ru": "rows?dataset=wikimedia/wikipedia&config=20231101.ru&split=train&offset=100&length=30",
    "pl": "rows?dataset=wikimedia/wikipedia&config=20231101.pl&split=train&offset=100&length=30",
    "code": "first-rows?dataset=google-research-datasets/mbpp&config=full&split=train",
}


def describe(path):
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha)


def calibration():
    # Keep the evaluation prefixes out of calibration. Interleave all four domains.
    samples = {}
    for name, query in SOURCES.items():
        path = ROOT / f"calib-{name}.json"
        if not path.exists():
            with urlopen("https://datasets-server.huggingface.co/" + query, timeout=120) as response:
                path.write_bytes(response.read())
        field = "code" if name == "code" else "text"
        rows = json.loads(path.read_bytes())["rows"]
        samples[name] = "\n\n".join(r["row"][field] for r in rows if r["row"][field])
    widths = {"en": 1024, "ru": 600, "pl": 720, "code": 720}
    chunks = []
    for i in range(48):
        for name, width in widths.items():
            data = samples[name]
            start = (i * width) % len(data)
            chunks.append((data + data)[start:start + width])
    CORPUS.write_bytes("\n\n".join(chunks).encode())
    return dict(sources=SOURCES, characters={k: len(v) for k, v in samples.items()},
                corpus=describe(CORPUS))


def run(stage, cmd):
    log = OUT / f"{stage}.log"
    with log.open("wb") as stream:
        subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True)
    return dict(command=[str(v) for v in cmd])


def matrix():
    result = run("matrix", [
        ROOT / "cuda/llama-imatrix.exe", "-m", MODEL, "-f", CORPUS, "-o", IMATRIX,
        "-ngl", "99", "-ot", "per_layer_token_embd=CPU", "-t", "12", "-fa", "on",
        "-c", "128", "-b", "128", "-ub", "128", "--chunks", "300", "--no-ppl",
        "--output-frequency", "300",
    ])
    result["matrix"] = describe(IMATRIX)
    return result


def quantize():
    # No activations for the unused MTP layer. Apply its override first.
    result = run("quantize", [
        ROOT / "cuda/llama-quantize.exe", "--allow-requantize", "--keep-split",
        "--imatrix", IMATRIX, "--tensor-type", "per_layer_token_embd=iq4_nl",
        "--tensor-type", r"blk\.40\.ffn_.*_exps=q3_k",
        "--tensor-type", "ffn_gate_exps=iq2_xxs", "--tensor-type", "ffn_.*_exps=iq2_xs",
        "--token-embedding-type", "iq3_s", "--output-tensor-type", "q5_k",
        MODEL, OUT / "tenet-mix.gguf", "Q4_K_S", "16",
    ])
    parts = [OUT / f"tenet-mix-0000{i}-of-00002.gguf" for i in (1, 2)]
    result["files"] = [describe(part) for part in parts]
    if parts[0].stat().st_size > 4.3 * 2**30:
        raise ValueError("Main shard exceeds 4.3 GiB")
    return result


if __name__ == "__main__":
    stages = {"corpus": calibration, "matrix": matrix, "quantize": quantize}
    parser = argparse.ArgumentParser()
    parser.add_argument("stages", nargs="+", choices=stages)
    OUT.mkdir(exist_ok=True, parents=True)
    for stage in parser.parse_args().stages:
        report = json.dumps(stages[stage](), indent=2)
        (OUT / f"{stage}.json").write_text(report + "\n", encoding="utf-8")
        print(report, flush=True)
