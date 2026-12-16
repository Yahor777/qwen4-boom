"""Fetch pinned Qwen4 files, resuming incomplete range downloads."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(os.getenv("SQUEEZE_A", "C:/squeeze/A" if os.name == "nt" else "/data/squeeze/A"))
MODEL = ROOT / "model"
REPO = "Qwen/Qwen4-35B-A3B"
REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"


def download(item):
    name = item["rfilename"]
    path = MODEL / name
    size = item["size"]
    tmp = path.with_suffix(path.suffix + ".part")
    if not path.exists():
        print("Fetching", name, flush=True)
        url = f"https://huggingface.co/{REPO}/resolve/{REV}/{name}"
        while not tmp.exists() or tmp.stat().st_size < size:
            start = tmp.stat().st_size if tmp.exists() else 0
            stop = min(size, start + (128 << 20))
            chunk = tmp.with_suffix(".chunk")
            subprocess.run(["curl", "-fsSL", "--retry", "5", "--retry-all-errors",
                            "--max-time", "180", "--range", f"{start}-{stop-1}",
                            url, "-o", chunk], check=True)
            if chunk.stat().st_size != stop - start:
                raise ValueError(f"Wrong range length {name} at {start}")
            with chunk.open("rb") as src, tmp.open("ab") as dst:
                shutil.copyfileobj(src, dst, length=4 << 20)
            chunk.unlink()
    source = path if path.exists() else tmp
    with source.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if "lfs" in item:
        ok = digest == item["lfs"]["sha256"]
    else:
        ok = hashlib.sha1(f"blob {size}\0".encode() + source.read_bytes()).hexdigest() == item["blobId"]
    if not ok or source.stat().st_size != size:
        raise ValueError(f"Integrity error {name}: {digest}")
    source.replace(path)
    print("Verified", name, size, digest, flush=True)
    return {"path": str(path), "bytes": size, "sha256": digest}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("shards", nargs="+", type=int, choices=range(1, 34))
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()
    MODEL.mkdir(parents=True, exist_ok=True)
    meta = json.loads(subprocess.check_output([
        "curl", "-fsSL", "--retry", "3",
        f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true"
    ]))
    assert meta["sha"] == REV
    items = {i["rfilename"]: i for i in meta["siblings"]}
    names = ["config.json", "model.safetensors.index.json", "tokenizer_config.json",
             "encoding_qwen4.py", "tokenization_qwen4.py", "tiktoken.model"]
    names += [f"model-{i:05}-of-00033.safetensors" for i in args.shards]
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        files = list(pool.map(download, map(items.__getitem__, names)))
    Path(args.manifest).write_text(json.dumps({"revision": REV, "files": files}, indent=2) + "\n")
