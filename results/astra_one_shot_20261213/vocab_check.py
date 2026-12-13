"""Hash the complete serialized GGUF tokenizer fields, including lengths and types."""
from pathlib import Path
import hashlib
import json

import gguf


def hashes(path):
    r = gguf.GGUFReader(path)
    result = {}
    for k, field in r.fields.items():
        if k.startswith("tokenizer.ggml."):
            h = hashlib.sha256()
            for part in field.parts:
                h.update(part)
            result[k] = h.hexdigest()
    return result


tf = hashes("wolle-one-checkpoint-Q3_K_XL.gguf")
hy = hashes("hybrid.gguf")
diff = sorted(k for k in set(tf)|set(hy) if tf.get(k) != hy.get(k))
print(diff)
Path("vocabulary.json").write_text(json.dumps(dict(tf=tf,hy=hy,diff=diff),indent=2)+"\n")
if any(k not in tf or tf[k] != hy.get(k) for k in ("tokenizer.ggml.tokens","tokenizer.ggml.merges")):
    raise ValueError("unaligned vocabulary")
