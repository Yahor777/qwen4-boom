"""Compare gguf-py suffix matrices to pinned CPU GGML and captured logits."""
import ctypes as ct
import json
from pathlib import Path

import gguf
import numpy as np

from verify import load, require


def compare():
    entry = load("BEST_RUNNABLE_MANIFEST.json")["files"][0]
    reader = gguf.GGUFReader(entry["file"])
    tensors = {t.name: t for t in reader.tensors}
    lib = ct.CDLL("llama/cpu/bin/libggml-base.so")
    shapes = {
        "output_hc_down.weight": ("Q8_0", 256, 8192),
        "output_hc_up.weight": ("Q8_0", 8192, 256),
        "output.weight": ("Q6_K", 248320, 2048),
    }
    doc = Path("tf/rare_ru")
    rows = (doc / "tokens").stat().st_size // 4
    hidden = np.fromfile(doc / "result_norm", "<f4").reshape(rows, 2048)
    logits = np.fromfile(doc / "logits", "<f4").reshape(rows, 248320)
    output = np.empty_like(logits)
    checked = {}
    for name, (kind, height, width) in shapes.items():
        tensor = tensors[name]
        require(tensor.tensor_type.name == kind and tuple(tensor.shape) == (width, height), name)
        block, size = gguf.GGML_QUANT_SIZES[tensor.tensor_type]
        row_bytes = width // block * size
        require(width % block == 0 and tensor.n_bytes == height * row_bytes, name)
        native = getattr(lib, "dequantize_row_" + kind.lower().replace("_k", "_K"))
        native.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int64]
        native.restype = None
        for start in range(0, height, 512):
            raw = tensor.data[start:start + 512]
            require(raw.flags.c_contiguous and raw.nbytes == len(raw) * row_bytes, name)
            ref = np.empty((len(raw), width), dtype=np.float32)
            native(raw.ctypes.data, ref.ctypes.data, ref.size)
            values = gguf.dequantize(raw, tensor.tensor_type)
            require(np.array_equal(values, ref), (name, start))
            if name == "output.weight":
                output[:, start:start + len(raw)] = hidden @ values.T
        checked[name] = dict(type=kind, rows=height, columns=width, matches_ggml=True)
    relative = float(np.linalg.norm(output - logits) / np.linalg.norm(logits))
    require(relative < 0.05, relative)
    print(json.dumps(dict(checked=checked, document=doc.name, tokens=rows,
                          f32_projection_relative_l2=relative,
                          top1=float(np.mean(output.argmax(1) == logits.argmax(1)))), indent=2))


if __name__ == "__main__":
    compare()
