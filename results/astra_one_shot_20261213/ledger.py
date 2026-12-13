"""GGUF unique ranges and conditional per-step payload. Run beside local weights."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import gguf

# Bytes of scales, minima and auxiliary quantization data per block.
# IQ3_XXS also carries 4 bits of scale per 32 in its sign/index words.
OVERHEAD = {"Q3_K":14,"IQ4_XS":8,"IQ3_XXS":6,"Q6_K":18,"Q8_0":2,"BF16":0,"F32":0,"F16":0}


def census(path, writer):
    reader = gguf.GGUFReader(str(path))
    tensors = sorted(reader.tensors,key=lambda t:t.data_offset)
    offset = reader.data_offset
    payload = Counter()
    active = Counter()
    params = Counter()
    for t in tensors:
        size = int(t.n_bytes)
        dtype = t.tensor_type.name
        count, width = gguf.GGML_QUANT_SIZES[t.tensor_type]
        elements = int(t.n_elements)
        if elements*width != size*count or t.data_offset < offset or t.data_offset%reader.alignment:
            raise ValueError(t.name)
        category = "dense"
        used = size
        if path.name.startswith("mmproj"):
            category,used = "vision",0
        elif t.name.startswith("blk.40."):
            category,used = "mtp",0
        elif "_exps." in t.name:
            assert t.shape[-1] == 256
            category,used = "routed",size*8//256
        elif t.name == "token_embd.weight":
            category,used = "embedding",size//248320
        elif "ple." in t.name or "ngram" in t.name:
            raise ValueError("unexpected PLE")
        aux = elements//count*OVERHEAD[dtype]
        payload[category] += size
        active[category] += used
        params[category] += elements
        # llama-model.cpp i_gpu_start = 41 + 1 - ngl, cross-checked against buffer totals.
        def placement(ngl):
            if category == "vision":
                return "mtmd"
            if category == "mtp":
                return "unused"
            if t.name.startswith("output") or (t.name.startswith("blk.") and int(t.name.split(".")[1]) >= 42-ngl):
                return "CUDA0"
            return "CPU_Mapped"
        writer.writerow([path.name,t.name,dtype,"x".join(map(str,t.shape)),category,t.data_offset,
                         t.data_offset-offset,size,size-aux,aux,used,placement(30),placement(3)])
        offset = t.data_offset+size
    assert offset <= path.stat().st_size
    with path.open("rb") as f:
        sha = hashlib.sha256()
        for chunk in iter(lambda:f.read(8<<20),b""):
            sha.update(chunk)
    return dict(file=path.name,sha256=sha.hexdigest(),bytes=path.stat().st_size,
                tensors=len(tensors),parameters=params,stored=payload,active=active,
                alignment=int(reader.alignment),header_including_pad=int(reader.data_offset),
                non_tensor_total=path.stat().st_size-sum(payload.values()),trailing=path.stat().st_size-offset)


with open("tensors.csv","w") as f:
    writer = csv.writer(f,lineterminator="\n")
    writer.writerow("file name type ggml_ne class offset gap_before bytes code_or_raw_bytes scale_aux_bytes logical_bytes_per_text_token inferred_ngl30 inferred_ngl3".split())
    files = [census(Path(name),writer) for name in ("wolle-one-checkpoint-Q3_K_XL.gguf","mmproj-BF16.gguf")]
result = dict(files=files, total_bytes=sum(x["bytes"] for x in files),
              logical_step=sum(files[0]["active"].values()),
              boundary="Top8/256 plus one embedding row, dense tensors once. No vision or MTP per text step. CPU mmap file extents, no per-tensor physical residency inference. GGML static codebooks in runtime. IQ3_XXS aux includes embedded scales. Excludes activations, recurrent updates, KV, dequantization and cache effects.")
Path("ledger.json").write_text(json.dumps(result,indent=2)+"\n")
