import os, sys, time
path = 'diskchild.bin'
mb = int(sys.argv[1]) if len(sys.argv) > 1 else 128
block = b'x' * (1024 * 1024)
start = time.time()
with open(path, 'wb') as f:
    for i in range(mb):
        f.write(block)
        if (i + 1) % 16 == 0:
            f.flush()
            time.sleep(0.12)
    f.flush()
    os.fsync(f.fileno())
print('wrote_mb', mb, 'seconds', time.time() - start, flush=True)
total = 0
time.sleep(0.2)
with open(path, 'rb') as f:
    while True:
        b = f.read(1024 * 1024)
        if not b:
            break
        total += len(b)
        if total % (16 * 1024 * 1024) == 0:
            time.sleep(0.05)
print('read_bytes', total, flush=True)
