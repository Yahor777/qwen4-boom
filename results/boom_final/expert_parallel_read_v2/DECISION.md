# QD2 parallel expert-read producer v2

Status: **INCONCLUSIVE / positive unpaced diagnostic, neutral at 800 MB/s pacing**. This is not a target RX570 result and is not a GO recommendation. The patch is opt-in (`LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1`) and requires `LLAMA_BOOM_EXPERT_STREAM_PIPELINE=1`.

## Hypothesis

The dominant unpaced critical-path term after pipeline v3 is serial direct-I/O reads of independent expert jobs. A bounded second reader can overlap one independent job read with one primary read while preserving exact byte payloads, hit/miss decisions, ledger accounting, and slot-map publication order.

## v2 corrections relative to v1

1. The helper file no longer calls `llama_boom_probe_direct_io_alignment`. `llama_file::open_direct_clone` copies the already validated direct-I/O alignment and opens a fresh independent descriptor/handle.
2. Windows no longer relies on `ReOpenFile` position semantics. The clone uses a fresh `CreateFileA(... FILE_FLAG_NO_BUFFERING ...)` handle.
3. G4/greedy regression evidence was added across math/code/RU/EN and b8/b2 shapes.

Official evidence: Microsoft Kernel Objects says file objects contain the file pointer, a new file handle creates a new file object, and only duplication/inheritance shares a file object. Linux `open(2)` says each `open()` creates a new open file description recording file offset.

## Exact inputs

Rollup-v6 preimages:

- `src/llama-moe-cache.cpp` `d358f04a78cd8b55bc81f822db26428a8e2d9f531a8ca151263c7e73a4f0f738`
- `src/llama-mmap.cpp` `96312ec354f0907cdd02bd15f452e0120b113b6554d0d47ee9f648bf6a1d747c`
- `src/llama-mmap.h` `0ea286413dc64e8bbffe11bd4b792f0a583d71dbc9fd7c0f715de55ee1869484`

Patch: `llama-pr65-expert-parallel-read-qd2-v2.patch` sha256 `3785dfbd3925e4847ecf52540568e3f875b96569b4b0b2c0db6bbe92d1cbbb26` (30080 bytes).

Postimages:

- `src/llama-moe-cache.cpp` `8834f19c1488dba5c8e55cd6077a046a2aa9091a3d9edf23e5fae83ec8bf8895`
- `src/llama-mmap.cpp` `1f522fbf29ccec33b4e181f2e9d3cd0d5704ce0778f38d49c83c152931dd9aa6`
- `src/llama-mmap.h` `30f9cb2180861bd89bccf7ccd137188a3b947c5d6857d39097bf8dab5a6b78a7`

Validation: git apply --check PASS, git apply PASS, postimage hash match PASS, git apply -R PASS, reverse hash match PASS. Linux Vulkan `llama-completion` build PASS. Windows cross-compile not run because MinGW is unavailable on this cloud VM.

## Commands

Representative runtime command:

```sh
LLAMA_BOOM_STREAM_EXPERTS=1 LLAMA_BOOM_IO_FAIL_CLOSED=1 LLAMA_BOOM_EXPERT_STREAM_PIPELINE=1 LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1 GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1 GGML_VK_DISABLE_COOPMAT=1 GGML_VK_DISABLE_COOPMAT2=1 GGML_VK_DISABLE_BFLOAT16=1 GGML_VK_DISABLE_F16=1 llama-completion -m Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf   -c 512 -b 8 -ub 8 -ngl all -t 4 --lazy-mode on --load-mode dio -cmoe   --moe-cache-mib 1024 --moe-cache-cpu-share 0.0 --fit off   -p '2+2=' -n 32 --temp 0 --seed 123 --no-warmup -no-cnv --simple-io
```

Pipeline-v3 control is the same command with `LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ` unset. Pipeline-off control is the same command with both pipeline and parallel-read unset.

## Results, cloud/T4 diagnostic only

Unpaced n32 means over 2 repeats, exact stdout `6f8edfeac219731a294822c4d10a69ba47195bfc734845ec79180330ff5b225d` in all rows:

| configuration | ms/token | tok/s |
|---|---:|---:|
| pipeline off | 346.857 | 2.883 |
| pipeline v3 | 289.833 | 3.450 |
| QD2 producer v2 | 245.446 | 4.074 |

QD2/v3 mean ratio: 1.181x; QD2/off ratio: 1.413x. These values are diagnostic, not RX570 evidence.

At `LLAMA_BOOM_IO_MAX_BPS=800000000` n32: pipeline v3 304.950 ms/token vs QD2 305.599 ms/token, stdout exact. Thus the producer is not a demonstrated improvement when this host is already centrally paced to the owner-shaped rate.

n12 exactness/stat equality between pipeline v3 and QD2: stdout, upload FNV1a (`50e80d40f1408763`), read/upload bytes (`3299450880`), hit/miss counts (`1972/2441`), aggregate ledger logical/system/direct bytes, syscall count, padding, fallback count, and GGUF metadata ledger fields all exactly equal. Read time: `4.488536054s` -> `2.816926058s`; event sync `0.134843493s` -> `0.157830979s`. Helper read wall `2.533879501s`, helper CPU `0.163765741s` (CPU/wall about 6.46%).

## G4/greedy regression evidence

Pipeline v3 and QD2 produced byte-identical stdout for all five bounded greedy cases: math b8, code b8, Russian b8, English b8, and math b2/ub2 owner-shaped control. See `qd2_greedy_exactness_matrix_v2.json`. This is evidence of numerical/greedy parity under varied expert slot traffic, but it is not a formal proof of cache-slot placement independence.

## Probe and position-independence evidence

`strace -f -e trace=pread64` control: GGUF probe pread count is 8 for both pipeline v3 and QD2 v2 (12 total pread lines including dynamic linker in both). Therefore the second clone adds no alignment-probe `pread` bytes. All ordinary payload reads use `read` on independent file descriptors and remain inside the central `llama_file` counters/pacer.

## Correctness/resource contract

- One helper thread; per-thread independent `llama_file` and cursor; no shared file-position access.
- Every read object registers in the existing central llama-file ledger. No second alignment probe in v2.
- Helper exceptions are propagated before dependent slot-map publication; hard failure, no silent fallback.
- Four pinned stages of 1,050,112 bytes each in this test: +2,100,224 bytes versus pipeline v3's two stages on Linux alignment-512. Estimated Windows alignment-4096 extra is 2,121,728 bytes.
- `slot_map` upload remains after all dependent data copies and helper completion.
- No cross-layer eviction overlap is introduced.

## Limitations / negative boundary

- Default OFF and integration should remain opt-in diagnostic.
- No target-hardware RX570/WDDM claim.
- Paced 800 MB/s control is neutral on this host, so this does not establish end-to-end value under the final disk-rate gate.
- Windows-specific clone path is code-reviewed but not cross-compiled here.
- Queue depth beyond 2 is not justified by this artifact.
