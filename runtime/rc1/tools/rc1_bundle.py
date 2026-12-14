#!/usr/bin/env python3
"""Streaming Qwen4-Boom RC1 bundle builder/validator.

The bundle is a byte-exact random-access container, not a model codec and not a
mock model. It never decompresses sections wholesale. It is deliberately
fail-closed: missing input files or hash mismatches are errors.
"""

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
from pathlib import Path

MAGIC = b"QBMRC1\x00\x01"
VERSION = 1
HEADER_SIZE = 4096
ALIGNMENT = 4096
CHUNK = 1024 * 1024


class BundleError(RuntimeError):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def align_up(x, alignment=ALIGNMENT):
    return (x + alignment - 1) // alignment * alignment


def load_spec(path):
    with open(path, "r", encoding="utf-8") as f:
        spec = json.load(f)
    if spec.get("schema_version") != "qwen4-boom.bundle-spec.v1":
        raise BundleError("unsupported or missing schema_version")
    sections = spec.get("sections")
    if not isinstance(sections, list) or not sections:
        raise BundleError("spec must contain a non-empty sections list")
    seen = set()
    for i, s in enumerate(sections):
        name = s.get("name")
        source = s.get("source")
        codec = s.get("codec")
        if not name or name in seen:
            raise BundleError(f"section {i}: missing or duplicate name")
        if not source:
            raise BundleError(f"section {name}: missing source")
        if not codec:
            raise BundleError(f"section {name}: missing codec")
        if not os.path.isfile(source):
            raise BundleError(f"section {name}: source does not exist: {source}")
        seen.add(name)
    return spec


def copy_hashed(src, dst, expected_sha256=None):
    h = hashlib.sha256()
    total = 0
    with open(src, "rb") as fin:
        while True:
            b = fin.read(CHUNK)
            if not b:
                break
            dst.write(b)
            h.update(b)
            total += len(b)
    digest = h.hexdigest()
    if expected_sha256 and digest.lower() != expected_sha256.lower():
        raise BundleError(f"sha256 mismatch for {src}: got {digest}")
    return total, digest


def build(spec_path, output, manifest_path=None):
    spec = load_spec(spec_path)
    output = Path(output)
    manifest_path = Path(manifest_path) if manifest_path else output.with_suffix(output.suffix + ".manifest.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    sections_meta = []
    offset = HEADER_SIZE
    for s in spec["sections"]:
        size = os.path.getsize(s["source"])
        sections_meta.append({
            "name": s["name"],
            "codec": s["codec"],
            "source": s["source"],
            "offset": offset,
            "size": size,
            "sha256": s.get("sha256"),
        })
        offset = align_up(offset + size)

    fd, tmpname = tempfile.mkstemp(prefix=output.name + ".", dir=str(output.parent))
    os.close(fd)
    try:
        with open(tmpname, "r+b") as out:
            header = bytearray(HEADER_SIZE)
            header[:8] = MAGIC
            struct.pack_into("<II", header, 8, VERSION, len(sections_meta))
            out.write(header)
            actual = []
            for meta in sections_meta:
                if out.tell() != meta["offset"]:
                    raise BundleError("internal offset error")
                size, digest = copy_hashed(meta["source"], out, meta.get("sha256"))
                meta = dict(meta)
                meta["sha256"] = digest
                actual.append(meta)
                pad = align_up(out.tell()) - out.tell()
                if pad:
                    out.write(b"\x00" * pad)
            total_size = out.tell()
        os.replace(tmpname, output)
    except Exception:
        try:
            os.unlink(tmpname)
        except FileNotFoundError:
            pass
        raise

    bundle_hash = sha256_file(output)
    manifest = {
        "schema_version": "qwen4-boom.rc1-bundle-manifest.v1",
        "bundle_file": str(output),
        "bundle_size_bytes": total_size,
        "bundle_sha256": bundle_hash,
        "format": {
            "magic_hex": MAGIC.hex(),
            "version": VERSION,
            "header_size": HEADER_SIZE,
            "section_alignment_bytes": ALIGNMENT,
            "endianness": "little",
        },
        "sections": [
            {k: v for k, v in meta.items() if k != "source"} | {"source_sha256_recorded": True}
            for meta in actual
        ],
        "component_status": spec.get("component_status", "UNSPECIFIED"),
        "notes": [
            "container assembly does not imply codec correctness, model quality, generation capability or size compliance",
            "sections are stored byte-exactly; no wholesale decompression is performed",
        ],
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    return manifest


class BundleReader:
    def __init__(self, path):
        self.path = Path(path)
        self.f = open(self.path, "rb")
        header = self.f.read(HEADER_SIZE)
        if len(header) != HEADER_SIZE or header[:8] != MAGIC:
            raise BundleError("not a Qwen4-Boom RC1 bundle")
        self.version, self.section_count = struct.unpack_from("<II", header, 8)
        if self.version != VERSION:
            raise BundleError(f"unsupported bundle version {self.version}")

    def close(self):
        self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def read_slice(self, offset, length):
        if offset < HEADER_SIZE or length < 0:
            raise BundleError("invalid slice")
        self.f.seek(offset)
        data = self.f.read(length)
        if len(data) != length:
            raise BundleError("short read")
        return data


def validate(bundle_path, manifest_path):
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("schema_version") != "qwen4-boom.rc1-bundle-manifest.v1":
        raise BundleError("unsupported manifest schema")
    bundle_size = os.path.getsize(bundle_path)
    if bundle_size != manifest["bundle_size_bytes"]:
        raise BundleError(f"bundle size mismatch: {bundle_size} != {manifest['bundle_size_bytes']}")
    digest = sha256_file(bundle_path)
    if digest != manifest["bundle_sha256"]:
        raise BundleError("bundle sha256 mismatch")
    with BundleReader(bundle_path) as reader:
        if reader.section_count != len(manifest["sections"]):
            raise BundleError("section count mismatch")
        for s in manifest["sections"]:
            h = hashlib.sha256()
            remaining = s["size"]
            offset = s["offset"]
            while remaining:
                n = min(remaining, CHUNK)
                h.update(reader.read_slice(offset, n))
                offset += n
                remaining -= n
            if h.hexdigest() != s["sha256"]:
                raise BundleError(f"section {s['name']} sha256 mismatch")
    return {"ok": True, "bundle_sha256": digest, "sections": len(manifest["sections"])}


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("spec")
    b.add_argument("output")
    b.add_argument("--manifest")
    v = sub.add_parser("validate")
    v.add_argument("bundle")
    v.add_argument("manifest")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "build":
            result = build(args.spec, args.output, args.manifest)
        else:
            result = validate(args.bundle, args.manifest)
    except BundleError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
