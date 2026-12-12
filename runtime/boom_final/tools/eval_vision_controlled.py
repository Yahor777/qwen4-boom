#!/usr/bin/env python3
"""Controlled offline vision smoke benchmark for Qwen4-Boom.

Generates small deterministic images with known ground truth, sends them to a
running OpenAI-compatible llama.cpp server, and records exact prompts/responses.
This is a functional lower bound, not a broad vision-quality benchmark.
"""
import argparse,base64,hashlib,json,os,time,urllib.error,urllib.request
from io import BytesIO
from pathlib import Path

from PIL import Image,ImageDraw,ImageFont


def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def png_b64(img):
    b=BytesIO();img.save(b,format='PNG');return base64.b64encode(b.getvalue()).decode()

def font(size):
    for p in ['/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']:
        if os.path.exists(p):return ImageFont.truetype(p,size)
    return ImageFont.load_default()

def gen_case(case,outdir):
    img=Image.new('RGB',(384,384),'white');d=ImageDraw.Draw(img)
    if case['id']=='red_square':
        d.rectangle((112,112,272,272),fill='red')
    elif case['id']=='blue_circle':
        d.ellipse((112,112,272,272),fill='blue')
    elif case['id']=='green_triangle':
        d.polygon([(192,88),(88,296),(296,296)],fill='green')
    elif case['id']=='three_red_squares':
        for x in [42,162,282]:d.rectangle((x-32,176,x+32,240),fill='red')
    elif case['id']=='text_qwen':
        f=font(72);d.text((58,142),'QWEN',fill='black',font=f)
    elif case['id']=='two_bars':
        d.rectangle((100,120,150,320),fill='blue');d.rectangle((230,220,280,320),fill='blue')
        d.line((60,320,330,320),fill='black',width=4)
    else:raise ValueError(case['id'])
    path=outdir/(case['id']+'.png');img.save(path)
    case=dict(case);case['image_path']=str(path);case['image_sha256']=sha256_file(path);case['image_b64']=png_b64(img)
    return case

def cases():
    return [
        {'id':'red_square','prompt':'What color is the square? Answer with one word.','expected':['red']},
        {'id':'blue_circle','prompt':'What shape is shown? Answer with one word.','expected':['circle']},
        {'id':'green_triangle','prompt':'What color is the triangle? Answer with one word.','expected':['green']},
        {'id':'three_red_squares','prompt':'How many red squares are visible? Answer with only the number.','expected':['3','three']},
        {'id':'text_qwen','prompt':'What word is written in the image? Answer with only the word.','expected':['qwen']},
        {'id':'two_bars','prompt':'Which bar is taller, the left bar or the right bar? Answer with one word: left or right.','expected':['left']},
    ]

def post(url,payload,timeout):
    req=urllib.request.Request(url,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=timeout) as r:return json.loads(r.read().decode())

def post_with_retries(url,payload,timeout,retries,delay):
    last=None
    for attempt in range(max(1,retries)):
        try:
            return post(url,payload,timeout),attempt+1
        except urllib.error.HTTPError as e:
            last=e
            if e.code!=503 or attempt+1>=max(1,retries):raise
            time.sleep(delay)
    raise last

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--server-url',default='http://127.0.0.1:9940')
    ap.add_argument('--output-dir',required=True)
    ap.add_argument('--model',default='')
    ap.add_argument('--model-sha256',default='')
    ap.add_argument('--mmproj-sha256',default='')
    ap.add_argument('--timeout',type=float,default=180)
    ap.add_argument('--max-tokens',type=int,default=32)
    ap.add_argument('--request-retries',type=int,default=4)
    ap.add_argument('--retry-delay',type=float,default=5.0)
    args=ap.parse_args()
    outdir=Path(args.output_dir);outdir.mkdir(parents=True,exist_ok=True)
    rows=[]
    for case0 in cases():
        case=gen_case(case0,outdir)
        payload={'model':args.model or 'local','messages':[{'role':'user','content':[{'type':'text','text':case['prompt']},{'type':'image_url','image_url':{'url':'data:image/png;base64,'+case['image_b64']}}]}],'temperature':0,'top_k':1,'max_tokens':args.max_tokens,'stream':False,'chat_template_kwargs':{'enable_thinking':False}}
        t0=time.perf_counter()
        try:
            res,http_attempts=post_with_retries(args.server_url.rstrip('/')+'/v1/chat/completions',payload,args.timeout,args.request_retries,args.retry_delay)
            wall=time.perf_counter()-t0
            msg=(res.get('choices') or [{}])[0].get('message') or {}
            text=msg.get('content') or ''
            norm=' '.join(text.lower().strip().replace('.','').split())
            passed=any(x in norm for x in case['expected'])
            rows.append({'id':case['id'],'prompt':case['prompt'],'expected':case['expected'],'response_text':text,'normalized_response':norm,'pass':passed,'wall_seconds':wall,'http_attempts':http_attempts,'usage':res.get('usage'),'timings':res.get('timings'),'image_path':case['image_path'],'image_sha256':case['image_sha256']})
        except Exception as e:
            rows.append({'id':case['id'],'prompt':case['prompt'],'expected':case['expected'],'error':repr(e),'pass':False,'image_path':case['image_path'],'image_sha256':case['image_sha256']})
    passed=sum(1 for r in rows if r.get('pass'))
    doc={'schema':'qwen4boom.controlled-vision-eval.v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'status':'PASS' if passed==len(rows) else 'FAIL','passed':passed,'total':len(rows),'server_url':args.server_url,'model':args.model,'model_sha256':args.model_sha256,'mmproj_sha256':args.mmproj_sha256,'boundary':'controlled synthetic functional smoke only; not broad vision quality or BF16 noninferiority proof','rows':rows}
    path=outdir/'controlled_vision_eval.json';path.write_text(json.dumps(doc,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'status':doc['status'],'passed':passed,'total':len(rows),'output':str(path)},indent=2))
    return 0 if passed==len(rows) else 1

if __name__=='__main__':raise SystemExit(main())
