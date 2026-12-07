# Environment audit

Measurement date: 2026-12-07 (session VM).  These are measurements of the research VM, not of the target RX 570 machine.

## CPU

- Model: Intel Xeon Platinum 8259CL @ 2.50 GHz
- Visible CPUs: 8
- Sockets/cores/threads: 1 socket, 8 cores, 1 thread per core
- ISA relevant to local inference: AVX2, AVX-512F/DQ/BW/VL, AVX512-VNNI, FMA, F16C
- L1d/L1i: 128 KiB each aggregate; L2 4 MiB; L3 35.8 MiB
- Virtualization: KVM

## Memory

- System RAM: 31 GiB total, about 29 GiB available at audit time
- Swap: none

## Storage

- Root filesystem: 124 GiB total, 112 GiB available at audit time
- Root disk: `/dev/vda`, 128 GiB
- Host share: `/dev/vdb`, 339 MiB, not suitable for model storage
- Cloud-init device: 33 MiB
- `data/hf_cache` after Phase 1 bounded experiments: about 81 MiB

## GPU

- PCI device present: NVIDIA TU104GL Tesla T4
- `nvidia-smi`: **not available** because the NVIDIA driver is not installed in this VM image
- PyTorch CUDA: not available; PyTorch was not installed for the Phase 1 CPU/Numpy experiments
- Consequence: no measured CUDA/T4 kernel benchmark is claimed in Phase 1

## Operating system and software

- OS: Ubuntu 22.04 lineage, Linux kernel `6.8.0-1060-aws`
- Python: 3.10.12
- pip: 22.0.2
- numpy: 2.2.6
- scipy: 1.15.3
- scikit-learn: 1.7.2
- pandas: 2.3.3
- zstandard: 0.25.0
- huggingface-hub: 2.6.0
- safetensors: 0.8.0
- zstd CLI: 1.4.8

## Process/resource limits

Relevant `ulimit` values:

- open files: 65,536
- max user processes/pending signals: 128,357
- stack size: 8 MiB
- max locked memory: 8 MiB
- CPU time, virtual memory, data segment, file size: unlimited

No cgroup memory/cpu limit values were exposed at the paths checked.

## Network connectivity

Measured HTTPS reachability:

- `https://huggingface.co`: HTTP 200 in about 0.032 s
- `https://github.com`: HTTP 200 in about 0.050 s
- `https://arxiv.org`: HTTP 200 in about 0.065 s

Hugging Face HTTP range requests worked and returned HTTP 206 for safetensors byte ranges.

## Download and storage budget

The complete BF16 checkpoint payload is 113,646,523,896 bytes (105.842 GiB).  Downloading it blindly would leave only about 6 GiB free on the root filesystem before accounting for temporary copies, caches, converted formats, experiment outputs, or OS noise.  That is not a safe research budget.

Phase 1 therefore used:

- metadata and shard headers only for global inventory;
- HTTP range requests for selected tensors and tensor slabs;
- a local cache cap by design rather than full checkpoint replication;
- representative early/middle/late and seeded expert samples.

A prudent temporary-cache budget for this VM is **2 GiB**, with individual experiment samples kept in the low tens/hundreds of MiB.  Phase 1 actual cache use was about **81 MiB**.

## Reproducibility caveat

The measurements are tied to this VM and software versions.  CPU results use NumPy/OpenBLAS and must not be represented as RX 570, Vulkan, or NVIDIA T4 measurements.
