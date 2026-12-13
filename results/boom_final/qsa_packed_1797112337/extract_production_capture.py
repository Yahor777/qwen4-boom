#!/usr/bin/env python3
"""Extract production indexer_top_k qcap captures into pager replay schema.

Input: directory with indexer_top_k-<layer>.qcap files from patched llama-cli runs
(LLAMA_QSA_PACKED_DISABLE=1, one sequence per invocation).
Output: jsonl lines {seq,layer,pos,pools[],tail[],tail_derivation} for replay3.

Tensor layout: indexer_top_k [n_top_pool, n_tokens] I32, unordered pool ids.
Decode-time records have n_tokens == 1; prefill records n_tokens > 1.
Boundary: reference-selection semantics, not packed-kernel internal trace.
"""
import struct, sys, os, json, hashlib

def load_qcap(path):
    data = open(path, 'rb').read()
    sha = hashlib.sha256(data).hexdigest()
    off = 0
    recs = []
    while off < len(data):
        magic, name_len, elem, ndim, flags = struct.unpack_from('<8sIIII', data, off)
        ne = struct.unpack_from('<4q', data, off + 24)
        payload = struct.unpack_from('<Q', data, off + 88)[0]
        body = data[off + 96 + name_len: off + 96 + name_len + payload]
        fmt = '<%di' % (payload // 4) if elem in (0, 26) or payload % 4 == 0 else None
        vals = list(struct.unpack(fmt, body)) if fmt else list(body)
        recs.append({'ne': ne[:ndim], 'elem': elem, 'vals': vals})
        off += 96 + name_len + payload
    return recs, sha

def extract(capdir, seq, pos_offset, kpool, out, manifest):
    layers = sorted(f for f in os.listdir(capdir) if f.startswith('indexer_top_k'))
    total_records = 0
    for lf in layers:
        layer = int(lf.split('-')[1].split('.')[0]) if '-' in lf else 0
        recs, sha = load_qcap(os.path.join(capdir, lf))
        manifest['files'].append({'file': lf, 'sha256': sha, 'records': len(recs)})
        pos = pos_offset
        for rec in recs:
            n_top, n_tok = rec['ne'][0], rec['ne'][1]
            for t in range(n_tok):
                # column t of [n_top, n_tok] row-major ne0-fastest: element (p,t) at p + t*n_top
                sel = sorted(rec['vals'][t*n_top:(t+1)*n_top])
                tail_len = (pos + 1) % kpool
                tail = list(range(pos - tail_len + 1, pos + 1)) if tail_len else []
                out.write(json.dumps({
                    'seq': seq, 'layer': layer, 'pos': pos,
                    'pools': [p for p in sel if p >= 0],
                    'tail': tail,
                    'tail_derivation': 'external: pos mod kpool, input tensor not capturable via cb_eval',
                    'n_tokens_in_record': n_tok}) + '\n')
                pos += 1
                total_records += 1
    return total_records

def main():
    # usage: extract_production.py <capdir> <seq> <pos_offset> <kpool> <out.jsonl>
    capdir, seq, pos_offset, kpool, outpath = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    manifest = {'capdir': capdir, 'seq': seq, 'files': [], 'boundary': 'reference-selection semantics, not packed-kernel internal trace'}
    with open(outpath, 'w') as out:
        n = extract(capdir, seq, pos_offset, kpool, out, manifest)
    manifest['total_records'] = n
    mpath = outpath + '.manifest.json'
    json.dump(manifest, open(mpath, 'w'), indent=1)
    print(json.dumps({'records': n, 'manifest': mpath}))

if __name__ == '__main__':
    main()
