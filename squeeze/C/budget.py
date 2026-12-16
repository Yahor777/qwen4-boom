"""Compare supported IQ2 GGUF layouts with and without the MTP block."""
import json

import gguf
import numpy as np

from quant import OUT, Q, layout, mix_types


def grid(reader, no_mtp_header):
    rows = []
    for count in (96, 112, 128):
        for typ in (Q.IQ2_XXS, Q.IQ2_XS, Q.IQ2_S):
            active = routed = mtp = 0
            for tensor in reader.tensors:
                name = tensor.name
                elements = tensor.n_elements
                target = tensor.tensor_type
                if "_exps.weight" in name:
                    elements = elements // 96 * count
                    target = typ
                elif name.endswith(".ffn_gate_inp.weight"):
                    elements = elements // 96 * count
                elif target == Q.Q8_0 and tensor.shape[0] % 256 == 0:
                    target = Q.Q4_K
                block, width = gguf.GGML_QUANT_SIZES[target]
                size = elements // block * width
                size += -size % reader.alignment
                if name.startswith("blk.40."):
                    mtp += size
                else:
                    active += size
                    if "_exps.weight" in name:
                        routed += size
            rows.append(dict(experts=count, type=typ.name, routed=routed,
                             main=active + no_mtp_header, with_mtp=active + reader.data_offset + mtp))
    return rows


if __name__ == "__main__":
    reader = gguf.GGUFReader(str(OUT / "reap96-Q8_0-00001-of-00002.gguf"))
    scores = np.array(json.loads((OUT / "reap96.json").read_bytes())["scores"])
    targets = mix_types(reader, scores)
    header, plan = layout(reader, "iq2mix", targets)
    rows = grid(reader, len(header))
    for row in rows:
        print(row["experts"], row["type"], row["routed"] / 2**30, row["main"] / 2**30)
    out = dict(grid=rows, mixed_bytes=plan[-1][3] + plan[-1][2],
               overrides={k: v.name for k, v in targets.items() if "_exps." in k and v != Q.IQ2_XXS})
    (OUT / "budget.json").write_text(json.dumps(out, indent=2) + "\n")
