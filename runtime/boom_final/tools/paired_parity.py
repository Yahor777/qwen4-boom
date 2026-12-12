"""Find first divergence of paired eager/streamed same-checkpoint evidence.

Inputs are evidence packets, not commands: no binary starts, no models load.
Forced prefix logits are row summaries from full-vocabulary dumps exported
by a launcher; this script checks rows sampled and refuses a partial grid.
"""
import argparse,json,math,re
from pathlib import Path
KEYS=("checkpoint","vocabulary","input_manifest","build","greedy_sampler","protocol")
def err(s):raise ValueError(s)
def sha(v):return isinstance(v,str) and re.fullmatch(r"[a-f0-9]{64}",v) is not None
def inte(x):return type(x) is int and x>=0
def token_list(x):return isinstance(x,list) and bool(x) and all(inte(y) for y in x)
def compare(a,b,p):
    req=p.get("required_cases")
    if not isinstance(req,dict) or not req:err("no frozen cases")
    if not all(sha(p.get(k)) for k in ("checkpoint","vocabulary","input_manifest","build","greedy_sampler","protocol")):err("unbound protocol")
    max_abs=p.get("max_abs")
    if type(max_abs) not in (int,float) or not math.isfinite(max_abs) or max_abs<0:err("invalid max_abs")
    for x,mode in ((a,"eager"),(b,"streamed")):
        if x.get("execution")!=mode or type(x.get("rc")) is not int or x["rc"]!=0 or x.get("fixed_token_ids") is not True:err("unusable process or wrong mode")
        if x.get("greedy") is not True or x.get("speculation") is not False or x.get("prompt_cache") is not False:err("sampler/cache profile differs")
        if any(x.get(k)!=p[k] for k in KEYS):err("identity mismatch")
        if not isinstance(x.get("cases"),dict) or set(x["cases"])!=set(req):err("cases mismatch")
    out={}
    for k,c in req.items():
        u,v=(x["cases"][k] for x in (a,b))
        if not token_list(c.get("input_ids")) or not token_list(c.get("forced_ids")):err(f"bad case {k} prefix")
        if any(not token_list(x.get("input_ids")) or not token_list(x.get("forced_ids")) or x["input_ids"]!=c["input_ids"] or x["forced_ids"]!=c["forced_ids"] for x in (u,v)):err(f"wrong fixed case {k}")
        gen=[x.get("generated_ids") for x in (u,v)]
        count=c.get("generation_steps")
        if not inte(count) or count<1 or any(not token_list(g) or len(g)!=count for g in gen):err(f"incomplete greedy case {k}")
        vocab_size=c.get("vocab_size")
        if not inte(vocab_size) or not 1<=vocab_size<=300000:err("invalid vocabulary")
        if max(c["input_ids"]+c["forced_ids"]+gen[0]+gen[1])>=vocab_size:err("bad token id")
        expected=c.get("logit_positions")
        raw_argmax=p.get("raw_argmax_logits") is True
        if not isinstance(expected,list) or not expected or any(not inte(y) for y in expected) or sorted(set(expected))!=expected:err(f"bad declared logit positions {k}")
        if expected[-1]>=len(c["input_ids"])+len(c["forced_ids"]):err("logit position out of forced trace")
        probes=[]
        for x in (u,v):
            rows=x.get("logits")
            if not isinstance(rows,list) or any(not isinstance(y,dict) or not inte(y.get("position")) for y in rows) or [z.get("position") for z in rows]!=expected:err(f"missing/duplicate/unaligned logit position {k}")
            ll=[z.get("values") for z in rows]
            if any(not isinstance(ys,list) or len(ys)!=vocab_size or any(type(y) not in (int,float) or not math.isfinite(y) for y in ys) for ys in ll):err("incomplete or nonfinite full logits")
            probes.append(ll)
        first_tok=next((i for i,(l,r) in enumerate(zip(*gen)) if l!=r),None)
        first_logit=None; err_abs=0.0; argmax_delta=None; self_inconsistent=None
        for pos,x,y in zip(expected,*probes):
            e=max(abs(l-r) for l,r in zip(x,y))
            if not math.isfinite(e):err("numerical overflow")
            err_abs=max(err_abs,e)
            tx=max(range(vocab_size),key=lambda j:x[j])
            ty=max(range(vocab_size),key=lambda j:y[j])
            if tx!=ty and argmax_delta is None:argmax_delta={"position":pos,"eager":tx,"streamed":ty}
            if e>max_abs and first_logit is None:first_logit=pos
            # This condition is opt-in: the captured full logits must be those
            # actually consumed by unpenalized raw argmax, and forced and
            # free-running prefix IDs must agree before the inspected step.
            i=pos-(len(c["input_ids"])-1)
            if raw_argmax and self_inconsistent is None and 0<=i<count:
                failures=[mode for mode,ids,top in (("eager",gen[0],tx),("streamed",gen[1],ty)) if ids[:i]==c["forced_ids"][:i] and ids[i]!=top]
                if failures:self_inconsistent={"position":pos,"output_index":i,"execution":failures}
        out[k]=dict(first_greedy_mismatch=first_tok,first_logit_tolerance_mismatch=first_logit,first_logit_argmax_mismatch=argmax_delta,first_raw_argmax_inconsistency=self_inconsistent,max_abs=err_abs,positions=expected,generated=count)
    exact=all(row["first_greedy_mismatch"] is None and row["first_logit_tolerance_mismatch"] is None and row["first_logit_argmax_mismatch"] is None and row["first_raw_argmax_inconsistency"] is None for row in out.values())
    return {"scope":"paired exact greedy and fixed-path logit check only, pair agreement is not correctness; no sampling/noninferiority proof","verdict":"MATCH" if exact else "MISMATCH","cases":out}
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("protocol",type=Path);q.add_argument("eager",type=Path);q.add_argument("streamed",type=Path)
    a=q.parse_args();d=[json.loads(f.read_text()) for f in (a.eager,a.streamed,a.protocol)]
    try:r=compare(*d)
    except (ValueError,TypeError,KeyError,AttributeError,OverflowError) as e:
        print(json.dumps({"verdict":"REJECTED","reason":str(e)}));return 2
    print(json.dumps(r,indent=2));return 2 if r["verdict"]!="MATCH" else 0
if __name__=="__main__": raise SystemExit(main())
