"""Count actual fallback index bytes and row straddles at 4 KiB page size."""
import json
import struct
from pathlib import Path

import gguf
import numpy as np

from verify import digest, load, require


def straddles(base, count, width):
    offsets = (base + np.arange(4096) * width) % 4096
    crossing = offsets + width > 4096
    full, rest = divmod(count, 4096)
    return dict(count=int(full * crossing.sum() + crossing[:rest].sum()),
                first_rank=int(crossing.argmax()), file_offset=base + width * int(crossing.argmax()))


path = Path("hybrid.gguf")
require(digest(path) == load("BEST_RUNNABLE_MANIFEST.json")["fallback"]["files"][0]["sha256"], "model")
model = gguf.GGUFReader(str(path))
tensor = next(t for t in model.tensors if t.name == "per_layer_token_embd.packed")
base = int(tensor.data_offset)
with path.open("rb") as stream:
    stream.seek(base)
    magic, version, width, rows, n2, ids, q1, q2, total = struct.unpack("<8sII6Q", stream.read(64))
    require((magic, version, width, total) == (b"QPLEH01\0", 1, 128, tensor.n_bytes), "header")
    require(ids + n2 * 4 <= q1 and q1 + (rows-n2)*18 <= q2 and q2 + n2*36 <= total, "offsets")
    stream.seek(base + ids)
    index = np.fromfile(stream, dtype="<u4", count=n2)
    require(len(index) == n2 and index[-1] < rows and np.all(index[1:] > index[:-1]), "index")
print(json.dumps(dict(tensor_offset=base, tensor_bytes=total, rows=rows, q2_rows=n2,
                      resident_id_vector_bytes=n2*4, q1_payload_bytes=(rows-n2)*18,
                      q2_payload_bytes=n2*36, header_and_padding=total-n2*40-(rows-n2)*18,
                      q1_straddles=straddles(base+q1, rows-n2, 18),
                      q2_straddles=straddles(base+q2, n2, 36)), indent=2))
