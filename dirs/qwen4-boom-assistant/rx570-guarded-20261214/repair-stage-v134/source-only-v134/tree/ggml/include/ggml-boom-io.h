#pragma once

#include "ggml.h"

#include <stdint.h>

#define GGML_BOOM_IO_PACED_CHUNK_MAX (1024*1024)

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_boom_io_stats {
    uint64_t gguf_read_request_bytes;
    uint64_t gguf_read_returned_bytes;
    uint64_t gguf_read_syscalls;
    uint64_t paced_read_bytes;
    uint64_t paced_read_requests;
    uint64_t paced_wait_nanoseconds;
};

GGML_API uint64_t ggml_boom_io_max_bps(void);
GGML_API void     ggml_boom_pace_read_request(uint64_t bytes);
GGML_API void     ggml_boom_account_gguf_read(uint64_t requested, uint64_t returned);
GGML_API void     ggml_boom_io_stats_snapshot(struct ggml_boom_io_stats * stats);

#ifdef __cplusplus
}
#endif
