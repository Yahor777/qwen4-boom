"""Full vocabulary, teacher-forced next-token comparisons. No generation speeds."""
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from dictionary import VOCAB, digest, read, routes

torch.set_num_threads(4)


def score(doc, name):
    ref = Path("tf")/doc
    alt = Path(name)/doc
    if (ref/"tokens").read_bytes() != (alt/"tokens").read_bytes():
        raise ValueError("token mismatch "+doc)
    ids = torch.tensor(np.fromfile(ref/"tokens","<i4"), device="cuda",dtype=torch.long)
    n = len(ids)
    if name not in ("hy","tf"):
        # Verify that the callback consumed exactly the intended dictionary and routes.
        torch.testing.assert_close(read(ref,"ffn_moe_logits-39",256,n),
                                   read(alt,"ffn_moe_logits-39",256,n),rtol=0,atol=0)
        raw = Path(name+".bin").read_bytes()
        q = np.frombuffer(raw,"u1",count=262144)
        scales = np.frombuffer(raw,"<f2",offset=262144)
        codes = np.stack((q&15,q>>4),1).reshape(-1,64).astype("f4")-8
        w = torch.tensor(codes*scales[:,None],device="cuda").view(256,2048)
        expected = routes(read(ref,"ffn_moe_logits-39",256,n)) @ w
        torch.testing.assert_close(read(alt,"ffn_moe_out-39",2048,n),expected,atol=2e-6,rtol=1e-5)
    teacher = read(ref,"logits",VOCAB,n)[:-1].log_softmax(1)
    student = read(alt,"logits",VOCAB,n)[:-1].log_softmax(1)
    nll = -student.gather(1,ids[1:,None]).mean().item()
    return dict(rows=n-1, token_sha256=digest(ref/"tokens"), logits_sha256=digest(alt/"logits"),
                nll=nll, ppl=math.exp(nll),
                KL_tf_to_model=(teacher.exp()*(teacher-student)).sum(1).mean().item(),
                KL_model_to_tf=(student.exp()*(student-teacher)).sum(1).mean().item(),
                top1_match=(teacher.argmax(1)==student.argmax(1)).float().mean().item())


def summarize(scores):
    weights = np.array([s["rows"] for s in scores.values()])
    means = {k:np.average([s[k] for s in scores.values()],weights=weights)
             for k in ("nll","KL_tf_to_model","KL_model_to_tf","top1_match")}
    return dict(**means, ppl=math.exp(means["nll"]),rows=int(weights.sum()))


def compare(results, names, controls, field):
    # Average seeds within document before paired cluster resampling.
    def values(group):
        return np.mean([[v[field] for v in results[name]["docs"].values()] for name in group],axis=0)
    delta = values(names)-values(controls)
    bootstrap = np.random.default_rng(42).choice(delta,(10000,len(delta))).mean(1)
    return dict(doc_mean=delta.mean(),ci95=np.quantile(bootstrap,[.025,.975]).tolist())


def main():
    docs = [row.split("\t")[0] for row in Path("held.tsv").read_text().splitlines()]
    runs = json.loads(Path("training.json").read_text())["runs"]
    output = {}
    for name in ["tf","hy",*runs]:
        start = time.monotonic()
        if name in runs:
            if digest(Path(name+".bin")) != runs[name]["sha256"]:
                raise ValueError(name)
            with open(name+".log","w") as log:
                subprocess.run(["./capture","wolle-one-checkpoint-Q3_K_XL.gguf","0","held.tsv",name,
                                name+".bin"],stderr=log,check=True)
        scores = {doc:score(doc,name) for doc in docs}
        output[name] = dict(docs=scores, overall=summarize(scores), seconds=time.monotonic()-start)
        print(name, output[name]["overall"],flush=True)
        Path("scores.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    groups = {mode:[n for n in runs if n.startswith(mode+"_")] for mode in ("kl","scale","mse","gumbel")}
    comparisons = {"tf_minus_hy_NLL":compare(output,["tf"],["hy"],"nll")}
    for mode in ("mse","scale"):
        comparisons["kl_minus_"+mode+"_KLD"] = compare(output,groups["kl"],groups[mode],"KL_tf_to_model")
    for mode in ("scale","gumbel"):
        comparisons[mode+"_minus_zero_KLD"] = compare(output,groups[mode],["zero"],"KL_tf_to_model")
    comparisons["gumbel_minus_scale_KLD"] = compare(output,groups["gumbel"],groups["scale"],"KL_tf_to_model")
    Path("paired.json").write_text(json.dumps(comparisons,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
