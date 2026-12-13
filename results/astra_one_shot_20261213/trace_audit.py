"""Replay the 93-position trace at decimal and binary cache limits. Linux only."""
import hashlib
import json
import mmap
import os
from pathlib import Path
import resource
import struct
import tempfile
import time
from collections import OrderedDict

TRACE = "5da78d29dccd0f543787d4bb1e84a7b4689611680e1bef5eeacc3da9cb08c89e"
WIDTH = 4352
STRIDE = 43520
LAYERS = list(range(3, 40, 4))
START = {1: 6791, 2: 4591, 3: 5461}


def validate(rows):
    if len(rows) != 930:
        raise ValueError("incomplete trace")
    order_mismatch = 0
    expected = {(seq, start+i, layer) for seq,start in START.items() for i in range(31) for layer in LAYERS}
    for r in rows:
        seq, pos, layer = r["seq"], r["pos"], r["layer"]
        expected.remove((seq,pos,layer))
        tail = list(range(pos+1-(pos+1)%4, pos+1))
        ids = r["pools"]
        if (len(ids) != 512 or len(set(ids)) != 512 or r["n_tokens_in_record"] != 1
                or any(type(i) is not int or not 0 <= i < (pos+1)//4 for i in ids)
                or r["tail"] != tail):
            raise ValueError("invalid pool or tail")
        order_mismatch += tail != tail[::-1]
    return order_mismatch


def io():
    fields = dict(x.split(": ") for x in Path("/proc/self/io").read_text().splitlines())
    return [int(fields[k]) for k in ("read_bytes", "write_bytes")]


def delta(start):
    return [b-a for a,b in zip(start, io())]


def payload(key):
    return struct.pack("<4I", *key) * (WIDTH//16)


def demand(fd, cache, key, offset, buf, slots):
    # Compare actual bytes on every hit, including sequence and generation.
    want = payload(key)
    hit = key in cache
    if hit:
        data = cache[key]
    else:
        n = os.preadv(fd, [buf], offset & ~511)
        if n != len(buf):
            raise IOError("short read")
        bias = offset % 512
        data = buf[bias:bias+WIDTH]
    if data != want:
        raise ValueError("corrupt, stale or misaddressed")
    if not hit and len(cache) == slots:
        cache.popitem(last=False)
    cache[key] = data
    cache.move_to_end(key)
    return hit


def replay(rows, slots, directory):
    path = Path(directory)/"fixture"
    # Sequence segments packed into one file. Tail remains live in memory.
    base = {}
    before = io()
    with path.open("wb") as f:
        for seq, start in START.items():
            base[seq] = f.tell()
            for pool in range((start+31)//4):
                for layer in LAYERS:
                    f.write(payload((seq,0,layer,pool)))
        f.flush()
        os.fdatasync(f.fileno())
        size = f.tell()
    build = delta(before)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    cache = OrderedDict()
    result = []
    with mmap.mmap(-1,4608) as buf:
        for seq in START:
            sub = [r for r in rows if r["seq"] == seq]
            hits = 0
            t = time.monotonic()
            before = io()
            high = 0
            for r in sub:
                for pool in r["pools"]:
                    offset = base[seq]+STRIDE*pool+WIDTH*LAYERS.index(r["layer"])
                    hits += demand(fd,cache,(seq,0,r["layer"],pool),offset,buf,slots)
                    high = max(high,len(cache)*WIDTH)
            counts = delta(before)
            result.append(dict(seq=seq, hits=hits, demands=512*len(sub), peak_payload=high,
                               requested_read=(512*len(sub)-hits)*len(buf), proc_io=counts,
                               seconds=time.monotonic()-t))
        for key,off,exc in [((1,1,3,0),0,ValueError), ((2,0,3,0),0,ValueError),
                            ((4,0,3,0),size,IOError)]:
            saved = list(cache)
            try:
                demand(fd,cache,key,off,buf,slots)
            except exc:
                if saved != list(cache):
                    raise RuntimeError("published fault")
            else:
                raise RuntimeError("fault accepted")
        last = next(reversed(cache))
        cache[last] = bytes(WIDTH)
        try:
            demand(fd,cache,last,0,buf,slots)
        except ValueError:
            pass
        else:
            raise RuntimeError("corrupt hit")
    os.close(fd)
    total = sum(x["proc_io"][0] for x in result)
    if total != sum(x["requested_read"] for x in result):
        raise ValueError("storage attribution differs from requested bytes")
    return dict(slots=slots, cap_payload=slots*WIDTH, build_bytes=size, build_proc_io=build,
                proc_read_total=total, counterfactual_wrong_divisor_16=total/16,
                seq=result, proc_read_per_position=sum(x["proc_io"][0] for x in result)/93,
                requested_per_position=sum(x["requested_read"] for x in result)/93,
                maxrss_kib_cumulative=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                rejected=["wrong epoch","wrong sequence","short read","corrupt hit"])


if __name__ == "__main__":
    raw = Path("trace").read_bytes()
    if hashlib.sha256(raw).hexdigest() != TRACE:
        raise ValueError("trace hash")
    rows = sorted(map(json.loads,raw.splitlines()),key=lambda r:(r["seq"],r["pos"],r["layer"]))
    tail_mismatches = validate(rows)
    unique_keys = {(r["seq"], r["layer"], pool) for r in rows for pool in r["pools"]}
    out = dict(trace=TRACE, n_positions=93, reversed_tail_order_records=tail_mismatches,
               cold_unique_keys=len(unique_keys), cold_first_read_bytes=len(unique_keys)*4608,
               semantics="Reference top2048 tokens = 512 completed pools plus live tail. File fixture uses synthetic bytes. Linux O_DIRECT /proc (read,write), not sector telemetry. Cold start per sequence via disjoint keys. No prefill or live append.",
               layout="4352 B q8 K+V per layer/pool, 512 alignment, 4608 per demand. Payload cap excludes Python objects and staging.",
               cold_no_hit_request_ceiling=512*10*4608, runs=[])
    with tempfile.TemporaryDirectory(dir=".") as td:
        for cap in (640*WIDTH, 2560*WIDTH, 57_000_000, 57*1024**2):
            run = replay(rows, cap//WIDTH, td)
            run["requested_cap_bytes"] = cap
            out["runs"].append(run)
    print(json.dumps(out,indent=2))
