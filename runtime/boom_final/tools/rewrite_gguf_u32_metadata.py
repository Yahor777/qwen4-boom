#!/usr/bin/env python3
import argparse
import shutil
import struct


def scan_u32(path, target):
    with open(path, "rb") as f:
        data = f.read(1024*1024)
    magic, version, n_tensors, n_kv = struct.unpack_from("<IIQQ", data, 0)
    if magic != 0x46554747:
        raise ValueError("not a GGUF file")
    pos = 24
    scalar_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    for _ in range(n_kv):
        key_len = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
        key = data[pos:pos + key_len]
        pos += key_len
        value_type = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        value_pos = pos
        if value_type == 8:
            size = struct.unpack_from("<Q", data, pos)[0]
            pos += 8 + size
        elif value_type == 9:
            elem_type = struct.unpack_from("<I", data, pos)[0]
            pos += 4
            count = struct.unpack_from("<Q", data, pos)[0]
            pos += 8
            if elem_type == 8:
                for _ in range(count):
                    size = struct.unpack_from("<Q", data, pos)[0]
                    pos += 8 + size
            else:
                pos += scalar_sizes[elem_type]*count
        else:
            pos += scalar_sizes[value_type]
        if key.decode() == target:
            if value_type != 4:
                raise ValueError(f"{target} is not uint32")
            return value_pos, struct.unpack_from("<I", data, value_pos)[0]
    raise KeyError(target)


def main():
    ap = argparse.ArgumentParser(description="Copy a GGUF and rewrite one scalar uint32 metadata value in place")
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("key")
    ap.add_argument("value", type=lambda x: int(x, 0))
    args = ap.parse_args()

    shutil.copyfile(args.input, args.output)
    pos, old = scan_u32(args.output, args.key)
    with open(args.output, "r+b") as f:
        f.seek(pos)
        f.write(struct.pack("<I", args.value))
    _, new = scan_u32(args.output, args.key)
    print({"key": args.key, "old": old, "new": new, "offset": pos})


if __name__ == "__main__":
    main()
