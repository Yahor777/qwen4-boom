"""Export and validate CPU sufficient statistics without checkpoints or weights."""
import argparse
import base64
import json
import zlib
from pathlib import Path

import numpy as np
import torch

from fetch import ROOT, REV

HERE = Path(__file__).parent
CORPUS = json.loads((HERE / "corpus.json").read_text())
SIZES = {"quick": [28 * 1024] * 6 + [4 * 8192], "middle": [94 * 1024] * 6 + [11 * 8192],
         "tail": [94 * 1024] * 6 + [12 * 8192]}


def packed(cosine):
    upper = cosine[np.triu_indices(256)].astype("<f4")
    return base64.b64encode(zlib.compress(upper.tobytes(), 9)).decode("ascii")


def unpacked(value):
    values = np.frombuffer(zlib.decompress(base64.b64decode(value)), dtype="<f4")
    matrix = np.zeros((256, 256), dtype=np.float32)
    i, j = np.triu_indices(256)
    matrix[i, j] = matrix[j, i] = values
    return matrix


def validate(run, i, layer):
    assert layer["layer"] == i and layer["tokens"].tolist() == SIZES[run]
    stats = layer["stats"]
    assert stats.shape == (7, 3, 256) and np.isfinite(stats).all() and stats.min() >= 0
    assert np.array_equal(stats[:, 0].sum(axis=1), layer["tokens"] * 8)
    assert np.array_equal(stats[:, 0].astype(np.int64), stats[:, 0])
    assert np.allclose(stats[:, 1].sum(axis=1), layer["tokens"], rtol=0.004)
    assert np.all(stats[:, 1] <= stats[:, 0]) and np.all(stats[:, 2][stats[:, 0] == 0] == 0)
    cosine = layer["cosine"]
    assert layer["probes"] == (56 if run == "quick" else 84)
    assert np.isfinite(cosine).all() and np.abs(cosine).max() < 1.0001
    assert np.allclose(cosine, cosine.T, atol=1e-5) and np.allclose(cosine.diagonal(), 1, atol=1e-4)
    return layer


def read(run, i):
    path = ROOT / run / f"layer-{i:02}.pt"
    if path.exists():
        layer = torch.load(path, weights_only=True)
        for key in ["stats", "tokens", "cosine"]:
            layer[key] = layer[key].numpy()
    else:
        layer = json.loads((HERE / run / f"layer-{i:02}.json").read_text())
        assert layer["revision"] == REV and layer["corpus"] == CORPUS["full"]["sha256"]
        assert layer["run"] == run
        layer["cosine"] = unpacked(layer["cosine"])
        layer["stats"] = np.asarray(layer["stats"])
        layer["tokens"] = np.asarray(layer["tokens"])
    return validate(run, i, layer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", choices=SIZES)
    run = parser.parse_args().run
    (HERE / run).mkdir(exist_ok=True)
    for path in sorted((ROOT / run).glob("layer-??.pt")):
        i = int(path.stem.split("-")[1])
        layer = read(run, i)
        out = dict(layer, revision=REV, corpus=CORPUS["full"]["sha256"], run=run,
                   stats=layer["stats"].tolist(), tokens=layer["tokens"].tolist(),
                   cosine=packed(layer["cosine"]))
        np.testing.assert_allclose(unpacked(out["cosine"]), layer["cosine"], atol=1e-5)
        (HERE / run / f"layer-{i:02}.json").write_text(json.dumps(out, allow_nan=False) + "\n")
