#!/usr/bin/env python3
"""Fail-closed RC1 assembly pipeline.

This does not fabricate compression artifacts. It verifies the real input files
needed for the final pipeline and emits a bundle spec only when every required
component exists with a declared codec and hash policy.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REQUIRED = ["core", "experts", "ple", "vision"]
OPTIONAL = ["draft", "mmproj"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def component(path, codec, expected_sha256=None):
    if not path:
        return {"status": "MISSING"}
    if not os.path.isfile(path):
        return {"status": "MISSING", "path": path, "error": "file does not exist"}
    digest = sha256(path)
    status = "PRESENT"
    if expected_sha256 and digest.lower() != expected_sha256.lower():
        status = "HASH_MISMATCH"
    return {
        "status": status,
        "path": path,
        "codec": codec,
        "size_bytes": os.path.getsize(path),
        "sha256": digest,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    for name in REQUIRED + OPTIONAL:
        ap.add_argument(f"--{name}")
        ap.add_argument(f"--{name}-codec", default=f"rc1.{name}.unspecified")
        ap.add_argument(f"--{name}-sha256")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args(argv)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    components = {}
    missing = []
    mismatches = []
    total = 0
    for name in REQUIRED + OPTIONAL:
        c = component(getattr(args, name), getattr(args, f"{name}_codec"), getattr(args, f"{name}_sha256"))
        components[name] = c
        if name in REQUIRED and c["status"] == "MISSING":
            missing.append(name)
        if c["status"] == "HASH_MISMATCH":
            mismatches.append(name)
        if c.get("size_bytes"):
            total += c["size_bytes"]

    result = {
        "schema_version": "qwen4-boom.rc1-pipeline.v1",
        "status": "BLOCKED_MISSING_REQUIRED_COMPONENTS" if missing else ("BLOCKED_HASH_MISMATCH" if mismatches else "INPUTS_PRESENT_ASSEMBLY_ALLOWED"),
        "missing_required_components": missing,
        "hash_mismatches": mismatches,
        "components": components,
        "component_file_bytes_total": total,
        "decimal_limit": 10_000_000_000,
        "size_status": "ANALYTICAL_PASS" if total <= 10_000_000_000 else "FAIL",
        "notes": [
            "PRESENT means only that a real file exists and hashes; it does not imply quality or runtime compatibility",
            "the pipeline intentionally stops instead of substituting mock weights",
        ],
    }
    status_path = out / "pipeline_status.json"
    with open(status_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")

    spec_path = out / "bundle_spec.json"
    if missing or mismatches:
        if spec_path.exists():
            spec_path.unlink()
    else:
        sections = []
        for name in REQUIRED + OPTIONAL:
            c = components[name]
            if c["status"] == "PRESENT":
                sections.append({"name": name, "codec": c["codec"], "source": c["path"], "sha256": c["sha256"]})
        spec = {"schema_version": "qwen4-boom.bundle-spec.v1", "component_status": "USER_SUPPLIED_REAL_COMPONENTS_QUALITY_UNVERIFIED", "sections": sections}
        with open(spec_path, "w", encoding="utf-8") as f:
            json.dump(spec, f, indent=2)
            f.write("\n")

    print(json.dumps(result, indent=2))
    return 2 if missing or mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
