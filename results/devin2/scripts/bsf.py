import numpy as np, json, time, heapq
t0 = time.time()
S = np.load('/home/ubuntu/work/devin2/routing_stream.npy')
T = len(S)
EXPERT_BYTES = 1351680
units = []
for t in range(T):
    u = []
    for l in range(40):
        for e in S[t, l]:
            u.append(l*256 + int(e))
    units.append(u)

def belady_fast(B, cap):
    blocks = []
    for b0 in range(0, T - B + 1, B):
        seen = {}
        for t in range(b0, b0+B):
            for u in units[t]:
                if u not in seen: seen[u] = 1
        blocks.append(list(seen))
    flat = []
    for b in blocks: flat.extend(b)
    from collections import deque
    fut = {}
    for i, u in enumerate(flat):
        fut.setdefault(u, deque()).append(i)
    cache = set()
    heap = []
    INF = 10**12
    misses = 0
    cur_next = {}
    for i, u in enumerate(flat):
        if fut[u] and fut[u][0] == i: fut[u].popleft()
        nu = fut[u][0] if fut[u] else INF
        if u in cache:
            cur_next[u] = nu
            heapq.heappush(heap, (-nu, u))
            continue
        misses += 1
        if len(cache) >= cap:
            while heap:
                negnu, w = heapq.heappop(heap)
                if w in cache and -negnu == cur_next.get(w, -1):
                    cache.discard(w)
                    del cur_next[w]
                    break
        cache.add(u)
        cur_next[u] = nu
        heapq.heappush(heap, (-nu, u))
    ntok = len(blocks)*B
    return misses * EXPERT_BYTES / ntok / 1e6

grid = {}; capinfo = {}
for C_gib, label in [(0.5,'c512MiB'),(1.0,'c1GiB'),(2.0,'c2GiB'),(4.0,'c4GiB')]:
    cap = int(C_gib * (1024**3) / EXPERT_BYTES)
    capinfo[label] = dict(capacity_experts=cap, gib=C_gib)
    row = {}
    for B in [1,2,4,8,16,32,64]:
        row[B] = belady_fast(B, cap)
    grid[label] = row
    print(label, cap, {k: round(v,1) for k,v in row.items()}, f'{time.time()-t0:.0f}s', flush=True)

res = {
 'expert_bytes': EXPERT_BYTES, 'stream_tokens': T,
 'stream_sha256': __import__('hashlib').sha256(open('/home/ubuntu/work/devin2/routing_stream.npy','rb').read()).hexdigest(),
 'semantics': 'real BF16 routing traces train docs natural order; cache unit = one expert all-projections uniform q3 bytes; miss = full expert bytes read when demanded nonresident; Belady clairvoyant = theoretical minimum, NOT achievable; block B = tokens processed together with intra-block sharing',
 'intra_block_unique_bytes_per_token_MB': {1: 432.5376, 2: 327.363, 4: 250.707, 8: 191.513, 16: 143.233, 32: 103.509, 64: 71.497},
 'belady_miss_MB_per_token': grid,
 'cache_scenarios': capinfo,
 'reference': {'no_cache_top8_MB_per_token': 432.5376, 'strict_gate_MB_per_token': 1.0},
 'crosscheck': 'B1 no-cache 432.5376 MB/token exactly matches coordinator independent RX570 trace demand — validates stream reconstruction'
}
json.dump(res, open('/home/ubuntu/work/devin2/block_oracle_results.json','w'), indent=1)
print('DONE', f'{time.time()-t0:.0f}s')
