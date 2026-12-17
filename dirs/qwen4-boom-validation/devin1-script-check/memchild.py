import sys, time
limit = int(sys.argv[1]) if len(sys.argv) > 1 else 256
chunks = []
try:
    for i in range(limit):
        b = bytearray(1024 * 1024)
        b[0] = 1
        b[-1] = 1
        chunks.append(b)
        if (i + 1) % 64 == 0:
            print('allocated_mb', i + 1, flush=True)
        time.sleep(0.004)
    print('survived', limit, flush=True)
except MemoryError:
    print('memory_error', len(chunks), flush=True)
    sys.exit(42)
