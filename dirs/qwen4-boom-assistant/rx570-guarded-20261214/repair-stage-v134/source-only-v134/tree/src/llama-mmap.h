#pragma once

#include <cstdint>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>
#include <cstdio>

// default staging buffer size for direct I/O reads, 64MB works well for NVMe drives
#define LLAMA_DIRECT_IO_BUFFER_SIZE (64 * 1024 * 1024)

// Qwen4-Boom bounded-runtime controls. The defaults preserve upstream behavior;
// the environment variables make the direct I/O path measurably bounded.
size_t llama_boom_direct_io_stage_bytes();
bool llama_boom_direct_io_fail_closed();

struct llama_file_io_stats {
    uint64_t logical_read_bytes         = 0;
    uint64_t system_read_request_bytes  = 0;
    uint64_t system_read_returned_bytes = 0;
    uint64_t read_syscalls              = 0;
    uint64_t direct_read_bytes          = 0;
    uint64_t buffered_read_bytes        = 0;
    uint64_t logical_write_bytes        = 0;
    uint64_t system_write_request_bytes = 0;
    uint64_t system_write_returned_bytes = 0;
    uint64_t write_syscalls             = 0;
    uint64_t alignment_padding_bytes    = 0;
    uint64_t fallback_events            = 0;
    uint64_t stage_allocations          = 0;
    uint64_t stage_allocated_peak_bytes = 0;
};

struct llama_file;
struct llama_mmap;
struct llama_mlock;

using llama_files  = std::vector<std::unique_ptr<llama_file>>;
using llama_mmaps  = std::vector<std::unique_ptr<llama_mmap>>;
using llama_mlocks = std::vector<std::unique_ptr<llama_mlock>>;

struct llama_file {
    llama_file(const char * fname, const char * mode, bool use_direct_io = false);
    llama_file(FILE * file);
    ~llama_file();

    // independent direct-I/O handle using an already validated alignment, without another alignment probe
    static std::unique_ptr<llama_file> open_direct_clone(const char * fname, size_t alignment);

    size_t tell() const;
    size_t size() const;

    int file_id() const; // fileno overload

    void seek(size_t offset, int whence) const;

    void read_raw(void * ptr, size_t len);
    void read_raw_unsafe(void * ptr, size_t len);
    void read_aligned_chunk(void * dest, size_t size);
    uint32_t read_u32();

    void write_raw(const void * ptr, size_t len) const;
    void write_u32(uint32_t val) const;

    size_t read_alignment() const;
    bool has_direct_io() const;
    const char * name() const;
    llama_file_io_stats io_stats() const;
    void account_alignment_padding(uint64_t bytes);
private:
    llama_file(const char * fname, size_t direct_alignment, bool direct_clone);

    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mmap {
    // list of [first, last) byte ranges within a file
    using ranges = std::vector<std::pair<size_t, size_t>>;

    llama_mmap(const llama_mmap &) = delete;
    llama_mmap(struct llama_file * file, size_t prefetch = (size_t) -1, bool numa = false,
               const ranges & lazy_ranges = {});
    ~llama_mmap();

    size_t size() const;
    void * addr() const;

    void unmap_fragment(size_t first, size_t last);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mlock {
    llama_mlock();
    ~llama_mlock();

    void init(void * ptr);
    void grow_to(size_t target_size);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_memory_range {
    const void * addr;
    size_t size;
};

using llama_memory_ranges = std::vector<llama_memory_range>;

// Prefetch the host pages covering these memory ranges.
void llama_prefetch(llama_memory_ranges mr);
