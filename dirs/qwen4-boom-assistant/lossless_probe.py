"""Small random-access exact compression probe of existing packed GGUF weights.
Reads at most ~2 MiB of tensor payload, no inference, no weight output.
"""
import json, sys, pathlib, random, zlib, lzma, math, collections, time
sys.dont_write_bytecode=True
sys.path.insert(0,"E:/qwen4-boom-llama.cpp/gguf-py")
import gguf
root=pathlib.Path("E:/qwen4-boom-models")
p=root/"Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf"
if not p.exists(): raise SystemExit("Q3D6 not retained; skip without substitution")
r=gguf.GGUFReader(p)
rng=random.Random(1206)
rows=[]
for t in r.tensors:
    if t.name not in {f"blk.{l}.{x}.weight" for l in (0,10,20,39) for x in ("ffn_gate_up_exps","ffn_down_exps")} and t.name not in ("output.weight","per_layer_token_embd.weight"): continue
    n=int(t.n_bytes); off=int(t.data_offset)
    for _ in range(3):
        start=rng.randrange(0,n-65536+1)
        with p.open("rb") as f:
            f.seek(off+start)
            data=f.read(65536)
        assert len(data)==65536
        counts=collections.Counter(data)
        H=-sum((v/len(data))*math.log2(v/len(data)) for v in counts.values())
        a=zlib.compress(data,9); b=lzma.compress(data,preset=1)
        assert zlib.decompress(a)==data and lzma.decompress(b)==data
        rows.append({"tensor":t.name,"type":str(t.tensor_type),"offset_in_tensor":start,"bytes":len(data),"zlib9_bytes":len(a),"xz1_bytes":len(b),"byte_entropy_bits":H})
out={"model":p.name,"sample_bytes":sum(x["bytes"] for x in rows),"rows":rows,"note":"random raw packed byte slices, exact roundtrip; empirical codec ratios, not entropy bound on all possible structured codecs; GGUF metadata parsing not included in sample count"}
for family in ("expert","output","PLE"):
    xs=[x for x in rows if ("exps" in x["tensor"] if family=="expert" else x["tensor"]==("output.weight" if family=="output" else "per_layer_token_embd.weight"))]
    if not xs:continue
    print(family,len(xs),sum(x["bytes"] for x in xs), "zlib ratio",sum(x["zlib9_bytes"] for x in xs)/sum(x["bytes"] for x in xs),"xz ratio",sum(x["xz1_bytes"] for x in xs)/sum(x["bytes"] for x in xs),"mean byte entropy",sum(x["byte_entropy_bits"] for x in xs)/len(xs))
pathlib.Path(__file__).with_name("lossless_probe.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
