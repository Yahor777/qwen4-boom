"""Build a fixed training-split sample, with independent short and long sequences."""
import concurrent.futures
import hashlib
import io
import json
import random
import sys

import numpy as np
import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter, Retry

from fetch import ROOT, MODEL

SEED = 20261216
DOMAINS = ["en", "ru", "pl", "code", "math", "chat", "long"]
CODE = ["python", "typescript", "sql", "c++"]
MATH = ["gsm8k", "algebra", "geometry", "number_theory"]
WIKI = "wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101."
SOURCES = {
    "en": "HuggingFaceFW/fineweb-edu/resolve/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT/000_00000.parquet",
    "ru": WIKI + "ru/train-00000-of-00021.parquet",
    "pl": WIKI + "pl/train-00000-of-00006.parquet",
    "long": WIKI + "en/train-00000-of-00041.parquet",
    "gsm8k": "openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet",
    "chat": "HuggingFaceH4/ultrachat_200k/resolve/8049631c405ae6576f93f445c6b8166f76f5505a/data/train_sft-00000-of-00003-a3ecf92756993583.parquet",
}
for lang in CODE:
    SOURCES[lang] = f"bigcode/the-stack-smol-xl/resolve/e782ebf35c7e4cafccb08ca680b0a76706533067/data/{lang}/data.json"
for topic in MATH[1:]:
    SOURCES[topic] = f"DigitalLearningGmbH/MATH-lighteval/resolve/0530c78699ea5e8eb5530600900e1f328b48acad/{topic}/train-00000-of-00001.parquet"


class RemoteFile(io.RawIOBase):
    """Read just the Parquet footer and the column chunks used in the sample."""

    def __init__(self, url):
        self.url = url
        self.session = requests.Session()
        retry = Retry(total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        self.pos = 0
        self.size = int(self.get(0, 0).headers["Content-Range"].split("/")[-1])

    def get(self, start, stop):
        r = self.session.get(self.url, headers={"Range": f"bytes={start}-{stop}"}, timeout=120)
        r.raise_for_status()
        if r.status_code != 206 or len(r.content) != stop - start + 1:
            raise IOError(f"{self.url}: invalid range {start}-{stop}")
        return r

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = [0, self.pos, self.size][whence] + offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.pos + size, self.size)
        if self.pos >= end:
            return b""
        data = self.get(self.pos, end - 1).content
        self.pos = end
        return data


def rows(name):
    source = RemoteFile("https://huggingface.co/datasets/" + SOURCES[name])
    if name in CODE:
        for line in source.read(8 << 20).splitlines()[:-1]:
            yield json.loads(line)["content"]
        return
    columns = ["text"]
    if name == "chat":
        columns = ["messages"]
    elif name in MATH:
        columns = ["question", "answer"] if name == "gsm8k" else ["problem", "solution"]
    limit = 4096 if name == "long" else 1024
    batch = next(pq.ParquetFile(source).iter_batches(batch_size=limit, columns=columns, use_threads=False))
    for row in batch.to_pylist():
        if name in MATH:
            yield "\n".join(row[c] for c in columns)
        else:
            yield row[columns[0]]


def load(name):
    path = ROOT / f"sample-{name}.json"
    if not path.exists():
        data = list(rows(name))
        print(name, len(data), flush=True)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return name, json.loads(path.read_bytes())


def sample(name, pool, tokenizer):
    random.Random(f"{SEED}:{name}").shuffle(pool)
    seen = set()
    tokens = []
    used = 0
    quota = 216 * 1024
    if name in CODE + MATH:
        quota //= 4
    for row in pool:
        if not row or str(row) in seen:
            continue
        seen.add(str(row))
        if name == "chat":
            ids = tokenizer.apply_chat_template(row, tokenize=True, return_dict=False,
                                                add_generation_prompt=False)
        else:
            if name == "long" and len(row) < 16000:
                continue
            ids = tokenizer.encode(row, allow_special_tokens=False)
        if name == "long":
            if len(ids) < 8192:
                continue
            tokens.extend(ids[:8192])
        else:
            tokens.extend(ids[:4095])
            tokens.append(248044)
        used += 1
        if len(tokens) >= quota:
            return np.array(tokens[:quota], dtype="<i4").reshape(-1, 1024), used
    raise ValueError(f"Insufficient {name} data: {len(tokens)}/{quota}")


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        datasets = dict(pool.map(load, SOURCES))
    sys.path.insert(0, str(MODEL.parent))
    from model.tokenization_qwen4 import Qwen4Tokenizer

    tokenizer = Qwen4Tokenizer.from_pretrained(str(MODEL))
    blocks, counts = {}, {}
    for key in SOURCES:
        blocks[key], counts[key] = sample(key, datasets[key], tokenizer)
    for name, group in [("code", CODE), ("math", MATH)]:
        blocks[name] = np.stack([blocks[k] for k in group], axis=1).reshape(-1, 1024)
    manifest = dict(seed=SEED, documents=counts, sources=SOURCES, domains=DOMAINS)
    for run, n, nlong in [("quick", 28, 32), ("full", 216, 216)]:
        x = np.concatenate([blocks[d][:n] for d in DOMAINS[:-1]] + [blocks["long"][:nlong]])
        path = ROOT / f"{run}.i32"
        x.tofile(path)
        manifest[run] = dict(path=str(path), short_blocks_per_domain=n, long_docs=nlong // 8,
                             tokens=x.size, bytes=x.nbytes, sha256=hashlib.sha256(x.tobytes()).hexdigest())
    print(manifest)
    (ROOT / "corpus.json").write_text(json.dumps(manifest, indent=2) + "\n")
