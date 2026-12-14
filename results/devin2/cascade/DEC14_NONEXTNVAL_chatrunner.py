import json, sys, urllib.request, base64

def chat(prompt, port, n=256, image=None):
    if image:
        b64=base64.b64encode(open(image,'rb').read()).decode()
        msg={"role":"user","content":[{"type":"image_url","image_url":{"url":f"data:image/png;base64,{b64}"}},{"type":"text","text":prompt}]}
    else:
        msg={"role":"user","content":prompt}
    body={"messages":[msg],"max_tokens":n,"temperature":0.0,"seed":42}
    req=urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=900) as r:
        return json.load(r)

PROMPTS={
 "en":"Explain in two sentences why the sky is blue.",
 "ru":"Объясни кратко, почему небо голубое.",
 "pl":"Wyjaśnij krótko, czym jest fotosynteza.",
 "code":"Write a Python function that checks if a string is a palindrome.",
 "math":"Compute step by step: 17*23 + 48.",
 "json":"Return only valid JSON describing a book with fields title, author, year.",
}
VISION=[
 ("red","What is the dominant color in this image? Answer with one word.","red"),
 ("blue","What is the dominant color in this image? Answer with one word.","blue"),
 ("circle","What shape is shown in this image? Answer with one word.","circle"),
 ("digit7","What digit is shown in this image? Answer with one digit.","7"),
 ("cat","What animal is shown in this image? Answer with one word.","cat"),
 ("rightblue","What color is the object on the right side of this image? Answer with one word.","blue"),
]
def out(d):
    m=d["choices"][0]["message"]
    return {"content":m.get("content",""),"reasoning":m.get("reasoning_content","")[:600],"finish":d["choices"][0].get("finish_reason"),"usage":d.get("usage")}
def text(port,tag):
    res={}
    for k,p in PROMPTS.items():
        res[k]=out(chat(p,port)); res[k]["prompt"]=p
        print(tag,k,len(res[k]["content"]),file=sys.stderr)
    json.dump(res,open(f"/home/ubuntu/work/devin2/nonextn_val/chat_{tag}.json","w"),ensure_ascii=False,indent=1)
    print(f"CHAT-{tag}-DONE")
def vision(port,tag):
    res={}
    for case,prompt,exp in VISION:
        try:
            r=out(chat(prompt,port,image=f"/home/ubuntu/work/devin2/nonextn_val/images/{case}.png"))
            r["expected"]=exp; r["pass"]=exp.lower() in r["content"].lower(); r["prompt"]=prompt
            res[case]=r
        except Exception as e:
            res[case]={"error":str(e),"expected":exp,"pass":False,"prompt":prompt}
        print(tag,case,res[case].get("pass"),file=sys.stderr)
    json.dump(res,open(f"/home/ubuntu/work/devin2/nonextn_val/chatvision_{tag}.json","w"),ensure_ascii=False,indent=1)
    print(f"CHATVISION-{tag}-DONE")
if __name__=="__main__":
    port=int(sys.argv[1]); tag=sys.argv[2]; mode=sys.argv[3]
    if mode=="text": text(port,tag)
    else: vision(port,tag)
