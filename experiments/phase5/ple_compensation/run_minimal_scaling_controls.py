#!/usr/bin/env python3
"""One-parameter scaling controls for Phase 5 compensation interpretation.

These controls test whether the small low-rank improvement is merely global attenuation.
Fitting uses calibration positions only; validation is never used for fitting.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))

from phase5_common import CACHE, DOMAINS, LOCAL, REPO, RESULTS, REVISION, WIDTH, json_dump, load_ple_weights, ple_forward, scalar_rms_quantize_rows
from qwen4boom.hf_stream import HfStreamingCheckpoint

TOTAL_ROWS = 160_003_584
BASE_HEADER_BYTES = 64


def relerr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a - b).flatten(0, -2).norm(dim=-1) / (b.flatten(0, -2).norm(dim=-1) + 1e-20)


def output_loss(out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (out - target).pow(2).mean() / target.pow(2).mean().clamp_min(1e-20)


def quantized_embeddings(e_teacher: torch.Tensor, bits: int) -> torch.Tensor:
    sh = e_teacher.shape
    q = scalar_rms_quantize_rows(e_teacher.reshape(-1, WIDTH).numpy(), bits)
    return torch.from_numpy(q.reshape(sh)).float()


def summarize(vals: np.ndarray) -> dict[str, float | int]:
    return {
        "positions": int(len(vals)),
        "mean": float(np.mean(vals)),
        "median": float(np.median(vals)),
        "p90": float(np.percentile(vals, 90)),
        "max": float(np.max(vals)),
    }


def bf16_scalar(x: float) -> float:
    return float(torch.tensor(x, dtype=torch.float32).to(torch.bfloat16).float())


def resolve_activation_path(manifest: dict, explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    raw = manifest.get("output") or str(LOCAL / "teacher_activations_s256_all.npz")
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--activations", default=None, help="Optional explicit teacher archive; defaults to TEACHER_EXTRACTION_MANIFEST output.")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    manifest = json.loads((RESULTS / "TEACHER_EXTRACTION_MANIFEST.json").read_text())
    z = np.load(resolve_activation_path(manifest, args.activations))
    ck = HfStreamingCheckpoint(REPO, revision=REVISION, cache_dir=CACHE, timeout=60)
    w = load_ple_weights(ck)
    domains = list(DOMAINS)

    packed = {}
    for split in ("calibration", "validation"):
        items = []
        for m in manifest["sequences_meta"]:
            if m["split"] != split:
                continue
            p = f"s{m['index']}"
            items.append({
                "domain": m["domain"],
                "embedding": torch.from_numpy(z[f"{p}_ple_embedding"]).float(),
                "hidden_r": torch.from_numpy(z[f"{p}_hidden_r"]).float(),
                "out": torch.from_numpy(z[f"{p}_ple_out"]).float(),
            })
        items = sorted(items, key=lambda x: domains.index(x["domain"]))
        packed[split] = {
            "items": items,
            "embedding": torch.stack([x["embedding"] for x in items]),
            "hidden_r": torch.stack([x["hidden_r"] for x in items]),
            "out": torch.stack([x["out"] for x in items]),
        }

    rows = []
    fits = {"evidence": "MEASURED(bounded local functional control)", "validation_used_for_fitting": False, "activation_archive": str(resolve_activation_path(manifest, args.activations)), "methods": {}}
    for bits in (1, 2):
        eq = {}
        outs0 = {}
        for split in ("calibration", "validation"):
            eq[split] = quantized_embeddings(packed[split]["embedding"], bits)
            with torch.no_grad():
                _, _, outs0[split] = ple_forward(eq[split], packed[split]["hidden_r"], w)

        eqc = eq["calibration"]
        etc = packed["calibration"]["embedding"]
        hrc = packed["calibration"]["hidden_r"]
        otc = packed["calibration"]["out"]
        alpha_row = float((eqc * etc).sum() / (eqc * eqc).sum().clamp_min(1e-20))

        def alpha_objective(alpha: float) -> float:
            with torch.no_grad():
                _, _, out = ple_forward(eqc * alpha, hrc, w)
            return float(output_loss(out, otc))

        opt = minimize_scalar(alpha_objective, bounds=(0.5, 1.5), method="bounded", options={"xatol": 1e-4})
        alpha_out = float(opt.x)
        beta_out = float((outs0["calibration"] * otc).sum() / (outs0["calibration"] * outs0["calibration"]).sum().clamp_min(1e-20))
        alpha_row_deploy = bf16_scalar(alpha_row)
        alpha_out_deploy = bf16_scalar(alpha_out)
        beta_out_deploy = bf16_scalar(beta_out)
        methods = {
            "none": ("none", 1.0),
            "embed_scale_rowfit": ("embedding_scale", alpha_row_deploy),
            "embed_scale_outputfit": ("embedding_scale", alpha_out_deploy),
            "output_scale_ls": ("output_scale", beta_out_deploy),
        }
        fits["methods"][f"scalar{bits}"] = {
            "embed_scale_rowfit_alpha_unrounded": alpha_row,
            "embed_scale_outputfit_alpha_unrounded": alpha_out,
            "output_scale_ls_beta_unrounded": beta_out,
            "embed_scale_rowfit_alpha_bf16_deployed": alpha_row_deploy,
            "embed_scale_outputfit_alpha_bf16_deployed": alpha_out_deploy,
            "output_scale_ls_beta_bf16_deployed": beta_out_deploy,
            "embed_scale_outputfit_calibration_loss_unrounded_alpha": float(opt.fun),
            "deployment_dtype": "BF16",
            "parameter_bytes_per_control": 2,
            "metadata_bytes_per_control": 16,
        }

        for method, (kind, factor) in methods.items():
            for split in ("calibration", "validation"):
                if kind == "none":
                    out = outs0[split]
                elif kind == "embedding_scale":
                    with torch.no_grad():
                        _, _, out = ple_forward(eq[split] * factor, packed[split]["hidden_r"], w)
                elif kind == "output_scale":
                    out = outs0[split] * factor
                else:
                    raise ValueError(kind)
                errs = relerr(out, packed[split]["out"]).reshape(len(domains), -1).numpy()
                for di, domain in enumerate(domains):
                    base = TOTAL_ROWS * (2 + bits * WIDTH // 8) + BASE_HEADER_BYTES
                    comp = 0 if method == "none" else 2 + 16
                    rows.append({
                        "bits": bits,
                        "method": method,
                        "split": split,
                        "domain": domain,
                        **summarize(errs[di]),
                        "fitted_factor": factor,
                        "control_parameters": 0 if method == "none" else 1,
                        "compensation_bytes": comp,
                        "total_bytes": base + comp,
                        "fits_2p9gb": bool(base + comp <= 2_900_000_000),
                    })

    out_csv = RESULTS / "MINIMAL_SCALING_CONTROLS.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    json_dump(RESULTS / "MINIMAL_SCALING_FITS.json", fits)
    print(json.dumps({"event": "minimal_scaling_controls_complete", "rows": len(rows), "output": str(out_csv)}))


if __name__ == "__main__":
    main()
