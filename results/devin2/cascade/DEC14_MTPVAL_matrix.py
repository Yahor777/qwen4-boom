import json, subprocess, sys, time, urllib.request, os, signal

PORT = int(sys.argv[1]) if len(sys.argv)>1 else 8199
TAG = sys.argv[2] if len(sys.argv)>2 else "cpu"
OUT = "/home/ubuntu/work/devin2/mtp_exact"
PROMPTS = {
 "en": "Explain in two sentences why the sky is blue.",
 "ru": "Объясни кратко, почему небо голубое.",
 "pl": "Wyjaśnij krótko, czym jest fotosynteza.",
 "code": "Write a Python function that checks if a string is a palindrome.",
 "math": "Compute step by step: 17*23 + 48.",
}
def comp(prompt):
    body = json.dumps({"prompt":prompt,"n_predict":96,"temperature":0.0,"top_k":1,"seed":42,"cache_prompt":False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", data=body, headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)
res = {}
for k,p in PROMPTS.items():
    d = comp(p)
    res[k] = {
        "content": d.get("content",""),
        "tokens_predicted": d.get("tokens_predicted"),
        "tokens_evaluated": d.get("tokens_evaluated"),
        "truncated": d.get("truncated"),
        "timings": d.get("timings",{}),
        "spec_accepted": d.get("spec_accepted"),
        "spec_drafted": d.get("spec_drafted"),
    }
    print(k, res[k]["tokens_predicted"], round(res[k]["timings"].get("predicted_per_second",0),2), file=sys.stderr)
json.dump(res, open(f"{OUT}/matrix_{TAG}.json","w"), ensure_ascii=False, indent=1)
print(f"MATRIX-{TAG}-DONE")
