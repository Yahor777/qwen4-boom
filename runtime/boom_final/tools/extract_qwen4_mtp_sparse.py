#!/usr/bin/env python3
"""Download only the tensors required for a Qwen4 MTP sidecar into a sparse local HF layout.

The full Qwen4-35B-A3B checkpoint is >113GB, but the MTP sidecar needs only 33
tensors in shards 31-33. This tool uses pinned HTTP range reads, writes a valid
single-file safetensors shard plus a reduced index, and records per-tensor
hashes so the extraction is auditable and reproducible.
"""
import argparse
import hashlib
import json
import os
import struct
import time
import urllib.request
from pathlib import Path

REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
REPO = "Qwen/Qwen4-35B-A3B"
KEEP_EXTRA = ("model.language_model.embed_tokens.weight", "lm_head.weight")
SMALL_EXCLUDE_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth")


def url_open(req, timeout=120):
    last = None
    for attempt in range(5):
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except Exception as exc:
            last = exc
            time.sleep(2 * (attempt + 1))
    raise last


def fetch_bytes(url, timeout=120):
    req = urllib.request.Request(url)
    with url_open(req, timeout) as response:
        return response.read()


def fetch_range(url, start, end_inclusive, timeout=120):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end_inclusive}"})
    with url_open(req, timeout) as response:
        return response.read()


def stream_range_to_file(url, start, end_inclusive, dst, offset, hasher):
    expected = end_inclusive - start + 1
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end_inclusive}"})
    written = 0
    with url_open(req, 180) as response:
        dst.seek(offset)
        while True:
            chunk = response.read(8 * 1024 * 1024)
            if not chunk:
                break
            dst.write(chunk)
            hasher.update(chunk)
            written += len(chunk)
    if written != expected:
        raise RuntimeError(f"range read wrote {written}, expected {expected}")
    return written


def download_small_file(base, rel, out_root):
    dst = out_root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    data = fetch_bytes(base + urllib.request.quote(rel), timeout=60)
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dst)
    return {"path": rel, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output_dir")
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--skip-small-files", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/{args.repo}/resolve/{args.revision}/"
    api = f"https://huggingface.co/api/models/{args.repo}/tree/{args.revision}?recursive=true"

    small_files = []
    if not args.skip_small_files:
        tree = json.loads(fetch_bytes(api, timeout=60))
        for item in tree:
            rel = item.get("path", "")
            if item.get("type") != "file" or rel.endswith(SMALL_EXCLUDE_SUFFIXES):
                continue
            small_files.append(download_small_file(base, rel, out_root))

    index_bytes = fetch_bytes(base + "model.safetensors.index.json", timeout=60)
    remote_index = json.loads(index_bytes)
    weight_map = remote_index["weight_map"]
    wanted = sorted([k for k in weight_map if k.startswith("mtp.")] + list(KEEP_EXTRA))
    missing = [k for k in wanted if k not in weight_map]
    if missing:
        raise RuntimeError(f"missing required tensors: {missing}")

    shard_headers = {}
    for shard in sorted({weight_map[k] for k in wanted}):
        first8 = fetch_range(base + shard, 0, 7)
        header_len = struct.unpack("<Q", first8)[0]
        header = json.loads(fetch_range(base + shard, 8, 8 + header_len - 1))
        shard_headers[shard] = {"header_len": header_len, "header": header}

    tensor_meta = {}
    total_payload = 0
    offset = 0
    out_header = {}
    for name in wanted:
        shard = weight_map[name]
        info = shard_headers[shard]["header"][name]
        begin, end = info["data_offsets"]
        nbytes = end - begin
        tensor_meta[name] = {
            "source_shard": shard,
            "source_data_offsets": [begin, end],
            "dtype": info["dtype"],
            "shape": info["shape"],
            "bytes": nbytes,
            "output_data_offset": offset,
        }
        out_header[name] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
        total_payload += nbytes

    header_bytes = json.dumps(out_header, separators=(",", ":"), sort_keys=True).encode()
    shard_name = "model-sparse-mtp.safetensors"
    shard_path = out_root / shard_name
    tmp_path = out_root / (shard_name + ".tmp")
    data_base = 8 + len(header_bytes)

    tensor_hashes = {}
    with open(tmp_path, "wb") as dst:
        dst.write(struct.pack("<Q", len(header_bytes)))
        dst.write(header_bytes)
        for name in wanted:
            meta = tensor_meta[name]
            shard = meta["source_shard"]
            header_len = shard_headers[shard]["header_len"]
            begin, end = meta["source_data_offsets"]
            abs_begin = 8 + header_len + begin
            abs_end = 8 + header_len + end - 1
            hasher = hashlib.sha256()
            stream_range_to_file(base + shard, abs_begin, abs_end, dst, data_base + meta["output_data_offset"], hasher)
            tensor_hashes[name] = hasher.hexdigest()
            print(f"{name}\t{meta['bytes']}\t{hasher.hexdigest()}", flush=True)

    os.replace(tmp_path, shard_path)
    shard_bytes = shard_path.stat().st_size
    shard_sha = hashlib.sha256()
    with open(shard_path, "rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            shard_sha.update(chunk)

    reduced_index = {
        "metadata": {"total_size": total_payload},
        "weight_map": {name: shard_name for name in wanted},
    }
    (out_root / "model.safetensors.index.json").write_text(json.dumps(reduced_index, indent=2) + "\n")

    for name, meta in tensor_meta.items():
        meta["sha256"] = tensor_hashes[name]
    manifest = {
        "schema": "qwen4boom.sparse-mtp-extract.v1",
        "repo": args.repo,
        "revision": args.revision,
        "tensor_count": len(wanted),
        "payload_bytes": total_payload,
        "sparse_safetensors": shard_name,
        "sparse_safetensors_bytes": shard_bytes,
        "sparse_safetensors_sha256": shard_sha.hexdigest(),
        "tensors": tensor_meta,
        "small_files": small_files,
    }
    (out_root / "sparse_mtp_extract_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("tensor_count", "payload_bytes", "sparse_safetensors_bytes", "sparse_safetensors_sha256")}, indent=2))


if __name__ == "__main__":
    main()
