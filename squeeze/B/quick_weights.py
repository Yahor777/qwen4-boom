"""Download pinned quick-bench GGUFs with bounded writes and LFS verification."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(os.getenv("SQUEEZE_B", "C:/squeeze/B"))
INVENTORY = json.loads(Path(__file__).with_name("candidates.json").read_bytes())
MODELS = {"macncrash": "Q4_K_M", "tenet-lab": "IQ3_M/", "tmiland": "UD-IQ1_S/", "unsloth": "Q8_0/"}
TENET_Q4 = "tenet-q4"
INVENTORY[TENET_Q4] = INVENTORY["tenet-lab"]
MODELS[TENET_Q4] = "Q4_K_M/"


def fetch(name, known):
    meta = INVENTORY[name]
    repo = meta["id"]
    pattern = MODELS[name]
    for f in meta["files"]:
        file = f["path"]
        if pattern not in file or not file.endswith(".gguf"):
            continue
        path = ROOT / Path(file).name
        digest = f["sha256"]
        temp = path.with_suffix(".partial")
        if not path.exists() and digest in known:
            os.link(known[digest], path)
        elif not path.exists():
            print("download", file, flush=True)
            url = f"https://huggingface.co/{repo}/resolve/{meta['sha']}/{file}"
            if not temp.exists() or temp.stat().st_size < f["bytes"]:
                subprocess.run(["curl", "-fsSL", "--limit-rate", "48M", "--retry", "5",
                                "-C", "-", url, "-o", str(temp)], check=True)
        source = path if path.exists() else temp
        if source.stat().st_size != f["bytes"]:
            raise ValueError(file)
        if digest not in known or not source.samefile(known[digest]):
            with source.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"SHA256 failed: {file}")
        if source != path:
            source.replace(path)
        known[digest] = path
        print("verified", path, digest, flush=True)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    known = {}
    failures = []
    for item in sys.argv[1:] or MODELS:
        try:
            fetch(item, known)
        except Exception as exc:
            print(item, exc, flush=True)
            failures.append(item)
    if failures:
        sys.exit(f"Failed downloads: {failures}")
