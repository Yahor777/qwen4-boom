import sys,json,unicodedata
sys.path.insert(0,'/tmp/llama-v6test/gguf-py')
from gguf import GGUFReader
p='/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf'
r=GGUFReader(p);f=r.fields['tokenizer.ggml.tokens']
# inverse of GPT2/Qwen byte-level bytes_to_unicode mapping
def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~")+1))+list(range(ord("¡"), ord("¬")+1))+list(range(ord("®"), ord("ÿ")+1))
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8+n)
            n += 1
    return dict(zip(bs, cs))
B2U=bytes_to_unicode(); U2B={chr(v):k for k,v in B2U.items()}
def decode_bytelevel_token(raw):
    mapped=raw.decode('utf-8')
    try:
        original=bytes(U2B[ch] for ch in mapped)
        return original.decode('utf-8','replace'),original
    except KeyError:
        return mapped,raw

rows=[]
raws=[f.parts[idx].tobytes() for idx in f.data]
for j,raw in enumerate(raws):
    txt,orig=decode_bytelevel_token(raw)
    has_cyr=any('CYRILLIC' in unicodedata.name(ch,'') for ch in txt)
    has_lat=any('LATIN' in unicodedata.name(ch,'') for ch in txt)
    rows.append((j,txt,has_cyr,has_lat,orig.hex()))
# contiguous runs of cyrillic-containing ids
cyr=[i for i,t,c,l,h in rows if c]
print('cyr count',len(cyr),'firstlast',cyr[:10],cyr[-10:])
for lo,hi in [(0,16384),(16384,32768),(32768,65536),(65536,131072),(131072,196608),(196608,248320)]:
 print(lo,hi,'cyr',sum(lo<=i<hi for i in cyr),'total',hi-lo)
# min prefix coverage
for p in [32768,65536,131072,196608,248320]: print('prefix',p,'coverage',sum(i<p for i in cyr)/max(1,len(cyr)))
# frequency high rows script distribution
freq=json.load(open('/home/ubuntu/repos/qwen4-boom/results/boom_final/nonexpert_core_b65086/OUTPUT_HEAD_FREQUENCY_ROWS.json'))
cyrset=set(cyr)
for h in ['4096','8192','16384']:
 arr=freq['tiers'][h]['rows']; print('H',h,'cyr rows',sum(i in cyrset for i in arr),'of',len(arr),'outside prefix65536',sum(i>=65536 for i in arr),'cyr outside65536',sum(i>=65536 and i in cyrset for i in arr))
# samples by range
for lo,hi in [(0,32768),(32768,65536),(65536,131072),(131072,196608),(196608,248320)]:
 vals=[(i,t) for i,t,c,l,h in rows if c and lo<=i<hi]
 print('range',lo,hi,'samples',vals[:20])
# save compact rows
json.dump({'tokens':[{'id':i,'text':t,'cyrillic':c,'latin':l,'hex':h} for i,t,c,l,h in rows]},open('/tmp/token_script_rows.json','w'),ensure_ascii=False)
