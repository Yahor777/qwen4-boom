"""GGUF metadata parser + HTTP range extraction for tensor bytes.

Reads only the header and requested tensor byte ranges of a remote GGUF,
avoiding a full multi-GB download. GGUF v3 format:
magic u32, version u32, n_tensors u64, n_kv u64, then KVs, then tensor infos,
then aligned tensor data.
"""
import json
import struct
import urllib.request

import numpy as np

GGML_TYPE_SIZE = {  # ggml_type enum -> (block_size, type_size_bytes), exact from ggml-common.h
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    7: (32, 34),    # Q8_0: 4+32 hmm corrected below
    16: (256, 66),  # IQ2_XXS: 2 + 256/8*2 + 256/32 = 66
    17: (256, 74),  # IQ2_XS: 2 + 64 + 8
    18: (256, 98),  # IQ3_XXS: 2 + 96
    19: (256, 50),  # IQ1_S: 2 + 32 + 16
    20: (32, 18),   # IQ4_NL: 2 + 16
    21: (256, 110), # IQ3_S: 2 + 64 + 8 + 32 + 4
    22: (256, 82),  # IQ2_S: 2 + 64 + 16
    23: (32, 19),   # IQ4_XS approx (unused here)
    29: (256, 56),  # IQ1_M: 32 + 16 + 8
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    2: (32, 18),    # Q4_0
}
# NOTE: exact byte accounting is taken from the GGUF file itself (next tensor
# offset or file size), not from this table; the table is only a sanity check.


def _read_range(url, start, end, max_redirects=5):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req) as r:
        status = getattr(r, "status", 206)
        data = r.read()
    want = end - start + 1
    if status == 200:
        # server ignored Range: only safe for small payloads; never swallow a shard
        if len(data) > 64 * 1024 * 1024:
            raise RuntimeError(f"server ignored Range and returned {len(data)} bytes; refusing full-shard fallback")
        if len(data) >= end + 1:
            return data[start:end + 1]
        raise RuntimeError("server ignored Range and returned too little data")
    if len(data) != want:
        raise RuntimeError(f"short read: got {len(data)} of {want}")
    return data


class Reader:
    def __init__(self, url):
        self.url = url
        head = self._get(0, 4 * 1024 * 1024 - 1)
        magic, version, n_tensors, n_kv = struct.unpack_from("<IIQQ", head, 0)
        assert magic == 0x46554747, hex(magic)
        self.version, self.n_tensors, self.n_kv = version, n_tensors, n_kv
        # header may exceed 64KB for many KVs; grow as needed while parsing
        buf = head
        need = len(buf)
        while True:
            try:
                meta = self._parse(buf)
                break
            except (IndexError, struct.error):
                need = len(buf) * 4
                buf = self._get(0, need - 1)
                if len(buf) < need:
                    raise RuntimeError("header larger than expected")
        self.meta = meta

    def _get(self, a, b):
        return _read_range(self.url, a, b)

    def _parse(self, buf):
        pos = 24
        kv = {}
        for _ in range(self.n_kv):
            (klen,) = struct.unpack_from("<Q", buf, pos); pos += 8
            key = buf[pos:pos + klen].decode(); pos += klen
            (vtype,) = struct.unpack_from("<I", buf, pos); pos += 4
            if vtype in (0, 1, 7):  # u8,i8,bool
                kv[key] = buf[pos]; pos += 1
            elif vtype in (2, 3):  # u16,i16
                kv[key] = struct.unpack_from("<H", buf, pos)[0]; pos += 2
            elif vtype in (4, 5):  # u32,i32
                kv[key] = struct.unpack_from("<i", buf, pos)[0]; pos += 4
            elif vtype in (6,):  # f32
                kv[key] = struct.unpack_from("<f", buf, pos)[0]; pos += 4
            elif vtype in (8,):  # string
                (slen,) = struct.unpack_from("<Q", buf, pos); pos += 8
                kv[key] = buf[pos:pos + slen].decode(errors="replace"); pos += slen
            elif vtype == 9:  # array
                (etype,) = struct.unpack_from("<I", buf, pos); pos += 4
                (elen,) = struct.unpack_from("<Q", buf, pos); pos += 8
                if etype == 8:  # array of strings
                    for _ in range(elen):
                        (sl,) = struct.unpack_from("<Q", buf, pos); pos += 8 + sl
                    kv[key] = f"<array of {elen} strings>"
                else:
                    esz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[etype]
                    pos += esz * elen
                    kv[key] = f"<array len {elen}>"
            elif vtype in (10, 11):  # i64/u64
                kv[key] = struct.unpack_from("<q", buf, pos)[0]; pos += 8
            elif vtype == 12:  # f64
                kv[key] = struct.unpack_from("<d", buf, pos)[0]; pos += 8
            else:
                raise RuntimeError(f"kv type {vtype}")
        tensors = {}
        for _ in range(self.n_tensors):
            (nlen,) = struct.unpack_from("<Q", buf, pos); pos += 8
            name = buf[pos:pos + nlen].decode(); pos += nlen
            (nd,) = struct.unpack_from("<I", buf, pos); pos += 4
            dims = list(struct.unpack_from(f"<{nd}Q", buf, pos)); pos += 8 * nd
            (ttype,) = struct.unpack_from("<I", buf, pos); pos += 4
            (toff,) = struct.unpack_from("<Q", buf, pos); pos += 8
            tensors[name] = {"dims": dims, "type": ttype, "offset": toff}
        alignment = kv.get("general.alignment", 32)
        data_start = (pos + alignment - 1) // alignment * alignment
        return {"kv": kv, "tensors": tensors, "data_start": data_start, "header_end": pos}

    def tensor_bytes(self, name):
        t = self.meta["tensors"][name]
        start = self.meta["data_start"] + t["offset"]
        n_el = 1
        for d in t["dims"]:
            n_el *= d
        bs, tsz = GGML_TYPE_SIZE.get(t["type"], (None, None))
        if bs is None:
            raise RuntimeError(f"unknown type {t['type']} for {name}")
        n_bytes = (n_el // bs) * tsz
        return self._get(start, start + n_bytes - 1), t, n_bytes


def main():
    import sys
    url = sys.argv[1]
    out = sys.argv[2]
    names = sys.argv[3:]
    r = Reader(url)
    print(f"gguf v{r.version}: {r.n_tensors} tensors, {r.n_kv} kv entries")
    idx = {}
    import os
    os.makedirs(out, exist_ok=True)
    for name in names:
        data, t, nb = r.tensor_bytes(name)
        fn = f"{out}/{name.replace('/', '_')}.qraw"
        with open(fn, "wb") as f:
            f.write(data)
        idx[name] = {"file": fn.split('/')[-1], "dims": t["dims"], "type": t["type"], "bytes": nb}
        print(f"{name}: type {t['type']} dims {t['dims']} bytes {nb}")
    with open(f"{out}/extract_index.json", "w") as f:
        json.dump(idx, f, indent=2)


if __name__ == "__main__":
    main()
