"""Read one C++ capture from trusted launcher outputs. Never launches any command."""
import json
from pathlib import Path

def need(ok,msg):
    if not ok: raise ValueError(msg)
def read_capture(raw_bytes,ledger_path,*,process_rc,mode,cache_mib,ubatch,device,lazy,expected,expected_deferred):
    need(type(process_rc) is int and process_rc==0,'bad process status')
    def strict(data):
        def obj(pairs):
            d=dict(pairs)
            if len(d)!=len(pairs):raise ValueError("duplicate key")
            return d
        return json.loads(data,object_pairs_hook=obj)
    a=strict(raw_bytes); b=strict(Path(ledger_path).read_bytes())
    need(type(a) is dict and a.get('schema')=='a1.raw.v1' and type(b) is dict and b.get('schema')=='qwen4boom.bounded-io-ledger.v1','bad trace/ledger version')
    need(mode in ('eager','streamed') and a.get('execution')==mode and a.get('device_requested')==device and a.get('lazy')==lazy,'execution mode')
    need(b.get('use_direct_io') is True and b.get('use_mmap') is False,'non-direct mode')
    n=b.get('external_deferred_tensor_bytes')
    need(type(n) is int and type(expected_deferred) is int and n==expected_deferred and ((mode=='eager' and n==cache_mib==0) or (mode=='streamed' and n>0 and cache_mib>0)),'wrong deferred byte count')
    total=b['total']
    need(all(type(total[k]) is int and total[k]==0 for k in ('buffered_read_bytes','fallback_events')) and type(total['direct_read_bytes']) is int and total['direct_read_bytes']>0,'unexpected loader fallbacks')
    for k,target in [('ubatch',ubatch),('batch',max(len(expected['input_ids']),ubatch)),('cache_mib',cache_mib),('vocab_size',expected['vocab_size'])]:
        need(type(a[k]) is int and a[k]==target,k)
    c=a['case']
    need(c['input_ids']==expected['input_ids'] and c['forced_ids']==expected['forced_ids'] and len(c['generated_ids'])==expected['generation_steps'],'bad fixed IDs or length')
    need([v['position'] for v in c['logits']]==expected['logit_positions'],'logit positions')
    # Acceptance still requires the separate paired comparator, all identity hashes
    # from the real launcher, fresh path ownership and independently verified exit.
    return c
