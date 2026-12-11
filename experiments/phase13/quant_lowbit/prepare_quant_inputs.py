"""Prepare layer-10 expert fp32 inputs + real activation imatrices for production-path ggml quantization."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as TF

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/phase6/entropy_expert_coding"))
sys.path.insert(0, str(ROOT / "experiments/phase8/width_adaptive"))
from phase6_core import load_layer_activation  # noqa: E402
import run_phase8_width_oracle as p8  # noqa: E402
from qwen4boom.hf_stream import HfStreamingCheckpoint  # noqa: E402


def main():
    t0 = time.time()
    layer = 10
    out = Path("/tmp/p13/ql_inputs")
    out.mkdir(parents=True, exist_ok=True)
    dump = Path("data/phase8_activation_dump_full")
    x, ids = load_layer_activation(dump, layer)
    x = x.float()
    corpus_path = dump / "capture_corpus.txt"
    tokenizer_path = dump / "capture_tokenizer.json"
    labels_path = dump / "capture_corpus.txt.domains"
    ck = HfStreamingCheckpoint(p8.REPO_ID, p8.REVISION, "data/phase5_hf_cache")
    if not tokenizer_path.exists():
        ck.fetch_small_file("tokenizer-compat/tokenizer.json")
        tokenizer_path = ck.cache_dir / "small/tokenizer-compat/tokenizer.json"
    rows_total = len(x)
    doc_ids, row_domain, docs, _n, _csha, _lsha = p8.exact_document_map(rows_total, corpus_path, tokenizer_path, labels_path)
    _a, rows_by_split, _dd, _ex, _sm = p8.document_splits(doc_ids, row_domain, rows_total)
    cal_rows = rows_by_split["calibration"]

    # imatrix gate/up: mean x^2 over calibration rows (input dim 2048)
    imat_gu = (x[cal_rows] ** 2).mean(dim=0).numpy().astype(np.float32)
    imat_gu.tofile(out / "imat_gateup.f32")

    # load all 256 experts, write flat fp32 per projection, accumulate down imatrix
    down_acc = torch.zeros(512)
    down_cnt = 0
    bufs = {"gate": [], "up": [], "down": []}
    for e in range(256):
        g, u, d, _h1, _h2 = p8.load_bf16_expert(ck, layer, e)
        g = np.asarray(g, np.float32); u = np.asarray(u, np.float32); d = np.asarray(d, np.float32)
        bufs["gate"].append(g); bufs["up"].append(u); bufs["down"].append(d)
        if e % 64 == 0:
            print("loaded", e, time.time() - t0, flush=True)
    for proj in ("gate", "up", "down"):
        arr = np.stack(bufs[proj])  # (256, out, in)
        arr.tofile(out / f"experts_{proj}.f32")
        print("wrote", proj, arr.shape, flush=True)

    # down imatrix: activation statistics pooled over routed (row, expert) pairs, calibration only
    gt = torch.from_numpy(np.stack(bufs["gate"]))
    ut = torch.from_numpy(np.stack(bufs["up"]))
    xt = x[cal_rows]
    for r in range(len(cal_rows)):
        xi = xt[r]
        top = ids[cal_rows[r]]
        for e in top:
            act = TF.silu(gt[e] @ xi) * (ut[e] @ xi)
            down_acc += act ** 2
            down_cnt += 1
    imat_down = (down_acc / max(down_cnt, 1)).numpy().astype(np.float32)
    imat_down.tofile(out / "imat_down.f32")
    json.dump({"cal_rows": len(cal_rows), "down_pairs": down_cnt, "runtime": time.time() - t0},
              open(out / "prep_meta.json", "w"))
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
