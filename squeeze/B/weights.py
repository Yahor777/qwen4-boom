"""Download the pinned GGUF baselines, with resumable range reads and LFS verification."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/data/squeeze/B")
MOE = ("unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad")
DENSE = ("unsloth/Qwen3.5-4B-GGUF", "e87f176479d0855a907a41277aca2f8ee7a09523")
SOURCES = {"q8": (*MOE, "Q8_0/"), "ud2": (*MOE, "UD-IQ2_XXS/"),
           "ud4": (*MOE, "UD-Q4_K_M/"), "dense": (*DENSE, "Qwen3.5-4B-Q6_K.gguf")}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(item, url):
    total = item["size"]
    path = ROOT / Path(item["rfilename"]).name
    temp = path.with_suffix(".part")
    if not path.exists():
        offset = temp.stat().st_size if temp.exists() else 0
        if shutil.disk_usage(ROOT).free < total - offset + (11 << 30):
            raise OSError(f"Insufficient disk for {path} and reserve")
        with temp.open("ab") as f, ThreadPoolExecutor(5) as pool:
            def read(start):
                stop = min(start + (64 << 20), total)
                for i in range(6):
                    r = subprocess.run(["curl", "-fsSL", "--max-time", "180", "--range",
                                        f"{start}-{stop-1}", url], stdout=subprocess.PIPE)
                    if not r.returncode and len(r.stdout) == stop - start:
                        return r.stdout
                    time.sleep(2 ** i)
                raise IOError(f"failed range {start}-{stop-1} {path}")

            while offset < total:
                for block in pool.map(read, range(offset, min(total, offset+(10*64 << 20)), 64 << 20)):
                    f.write(block)
                    offset += len(block)
                f.flush()
                print(path.name, offset, total, flush=True)
    src = path if path.exists() else temp
    digest = sha(src)
    if digest != item["lfs"]["sha256"] or src.stat().st_size != total:
        raise ValueError(f"Failed integrity check {path} {digest}")
    os.replace(src, path)
    return dict(path=str(path), bytes=total, sha256=digest, url=url)


def main(key):
    repo, rev, prefix = SOURCES[key]
    meta = json.loads(subprocess.check_output(["curl", "-fsSL", "--retry", "4",
        f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true"]))
    files = [item for item in meta["siblings"] if item["rfilename"].startswith(prefix)]
    if meta["sha"] != rev or len(files) != (1 if key == "dense" else 2):
        raise ValueError("Unexpected repository contents")
    manifest = [fetch(item, f"https://huggingface.co/{repo}/resolve/{rev}/{item['rfilename']}")
                for item in files]
    (ROOT / f"{key}-files.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", nargs="+", choices=SOURCES)
    ROOT.mkdir(parents=True, exist_ok=True)
    for name in parser.parse_args().baseline:
        main(name)
