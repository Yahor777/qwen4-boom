// incremental pool-append write amplification: measures physical write_bytes for
// pool-at-a-time updates (43520B stride) vs file size growth, with/without fsync,
// ext4 data=ordered cloud NVMe - derived evidence only, NOT target NTFS behavior
#include <stdio.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <string.h>
#include <stdlib.h>
static uint64_t io_bytes(const char * key) {
    FILE * f = fopen("/proc/self/io", "r"); char l[256]; uint64_t v = 0;
    while (fgets(l, sizeof l, f)) if (!strncmp(l, key, strlen(key))) { sscanf(l + strlen(key), "%lu", &v); break; }
    fclose(f); return v;
}
int main() {
    const char * path = "/tmp/wtest_pools.bin";
    int n_pools = 2000;
    size_t stride = 43520;
    // preallocate full file (the design: fixed layout file, pools written in place)
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    size_t total = (size_t) n_pools*stride;
    uint8_t * zero = aligned_alloc(4096, 1 << 20);
    memset(zero, 0, 1 << 20);
    for (size_t off = 0; off < total; off += 1 << 20) if (write(fd, zero, 1 << 20) != 1 << 20) return 1;
    fsync(fd);
    // scenario A: incremental pool completion writes at random-ish offsets, no per-pool fsync
    uint8_t * buf = aligned_alloc(4096, stride);
    memset(buf, 0x5A, stride);
    uint64_t w0 = io_bytes("write_bytes:");
    for (int i = 0; i < n_pools; ++i) {
        off_t off = (off_t) ((i*7919)%n_pools)*stride;
        if (pwrite(fd, buf, stride, off) != (ssize_t) stride) return 1;
    }
    fsync(fd);
    uint64_t wA = io_bytes("write_bytes:") - w0;
    // scenario B: same but fdatasync after every pool (durability-per-pool design)
    w0 = io_bytes("write_bytes:");
    for (int i = 0; i < n_pools; ++i) {
        off_t off = (off_t) ((i*104729)%n_pools)*stride;
        if (pwrite(fd, buf, stride, off) != (ssize_t) stride) return 1;
        fdatasync(fd);
    }
    uint64_t wB = io_bytes("write_bytes:") - w0;
    close(fd);
    double logical = (double) n_pools*stride;
    printf("{\"pools\":%d,\"logical_bytes\":%.0f,\"write_bytes_no_fsync\":%lu,\"ampl_no_fsync\":%.3f,\"write_bytes_fsync_per_pool\":%lu,\"ampl_fsync_per_pool\":%.3f,\"note\":\"ext4 data=ordered cloud NVMe, in-place updates to preallocated file; NTFS target behavior NOT measured\"}\n",
        n_pools, logical, wA, wA/logical, wB, wB/logical);
    unlink(path);
    return 0;
}
