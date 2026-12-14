#!/usr/bin/env python3
# Independent semantic replay of the real-indexer pool trace with corrected
# (pool, layer) cache keys. This is not a physical I/O measurement.
import struct, collections, json, sys, hashlib, os

path = sys.argv[1] if len(sys.argv) > 1 else '/tmp/pool_access_trace_real_indexer.bin'
b = open(path, 'rb').read()
off = 4
nt, = struct.unpack_from('<I', b)
trace = []
mx = 0
for _ in range(nt):
    pos, n = struct.unpack_from('<iI', b, off)
    off += 8
    ids = list(struct.unpack_from('<%di' % n, b, off))
    off += 4*n
    mx = max(mx, max(ids))
    trace.append(ids)
span = mx + 1

def aligned_bytes(pool, layer):
    raw = pool*43520 + layer*4352
    base = raw//512*512
    bias = raw-base
    return ((bias+4352+511)//512)*512

out = {
    'schema': 'qwen4boom.payload-cache-semantic-replay.v1',
    'trace_sha256': hashlib.sha256(b).hexdigest(),
    'trace_positions': nt,
    'trace_max_pool_id': mx,
    'inferred_source_pool_span': span,
    'results': [],
}
for eq in (64, 256):
    cap_entries = eq*10
    lru = collections.OrderedDict()
    hits = misses = aligned = 0
    for ids in trace:
        for layer in range(10):
            for p0 in ids:
                p = p0*32768//span
                k = (p, layer)
                if k in lru:
                    hits += 1
                    lru.move_to_end(k, last=False)
                else:
                    misses += 1
                    aligned += aligned_bytes(p, layer)
                    lru[k] = None
                    lru.move_to_end(k, last=False)
                    if len(lru) > cap_entries:
                        lru.popitem(last=True)
    out['results'].append({'mode': 'slice-pool-layer-key', 'cache_pool_equivalent': eq, 'entries_capacity': cap_entries, 'hits': hits, 'misses': misses, 'aligned_bytes': aligned, 'aligned_bytes_per_position': aligned/nt})
    lru = collections.OrderedDict()
    hits = misses = 0
    for ids in trace:
        for layer in range(10):
            for p0 in ids:
                p = p0*32768//span
                if p in lru:
                    hits += 1
                    lru.move_to_end(p, last=False)
                else:
                    misses += 1
                    lru[p] = None
                    lru.move_to_end(p, last=False)
                    if len(lru) > eq:
                        lru.popitem(last=True)
    out['results'].append({'mode': 'wholepool-key', 'cache_pool_equivalent': eq, 'entries_capacity': eq, 'hits': hits, 'misses': misses, 'aligned_bytes': misses*43520, 'aligned_bytes_per_position': misses*43520/nt})
print(json.dumps(out, indent=2))
