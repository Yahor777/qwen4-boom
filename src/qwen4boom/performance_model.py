"""Hardware-aware first-order token-rate model.

The model intentionally exposes every input because Phase 1 conclusions depend
on uncertainty ranges rather than a single optimistic point estimate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any


@dataclass(frozen=True)
class HardwareLimits:
    vram_bandwidth_Bps: float
    ram_bandwidth_Bps: float
    pcie_bandwidth_Bps: float
    ssd_bandwidth_Bps: float
    gpu_flops: float
    cpu_flops: float


@dataclass(frozen=True)
class TokenCost:
    vram_bytes_per_token: float
    ram_bytes_per_token: float
    pcie_bytes_per_token: float
    ssd_bytes_per_token: float
    gpu_flops_per_token: float
    cpu_flops_per_token: float
    serial_overhead_s: float = 0.0
    kernel_launch_overhead_s: float = 0.0
    decode_overhead_s: float = 0.0
    cache_miss_penalty_s: float = 0.0


def estimate_tokens_per_second(hw: HardwareLimits, cost: TokenCost) -> dict[str, Any]:
    bounds = {
        "vram_bandwidth": hw.vram_bandwidth_Bps / cost.vram_bytes_per_token if cost.vram_bytes_per_token else math.inf,
        "ram_bandwidth": hw.ram_bandwidth_Bps / cost.ram_bytes_per_token if cost.ram_bytes_per_token else math.inf,
        "pcie_bandwidth": hw.pcie_bandwidth_Bps / cost.pcie_bytes_per_token if cost.pcie_bytes_per_token else math.inf,
        "ssd_bandwidth": hw.ssd_bandwidth_Bps / cost.ssd_bytes_per_token if cost.ssd_bytes_per_token else math.inf,
        "gpu_flops": hw.gpu_flops / cost.gpu_flops_per_token if cost.gpu_flops_per_token else math.inf,
        "cpu_flops": hw.cpu_flops / cost.cpu_flops_per_token if cost.cpu_flops_per_token else math.inf,
    }
    throughput_bound = min(bounds.values())
    bottleneck = min(bounds, key=bounds.get)
    overhead = cost.serial_overhead_s + cost.kernel_launch_overhead_s + cost.decode_overhead_s + cost.cache_miss_penalty_s
    if overhead > 0:
        throughput_bound = min(throughput_bound, 1.0 / overhead)
        if 1.0 / overhead <= bounds[bottleneck]:
            bottleneck = "serial_or_kernel_overhead"
    return {
        "tokens_per_second_upper_bound": throughput_bound,
        "bottleneck": bottleneck,
        "resource_bounds_tokens_per_second": bounds,
        "hardware": asdict(hw),
        "token_cost": asdict(cost),
    }


RX570_POLARIS_ESTIMATE = HardwareLimits(
    # Publicly documented class-scale capabilities, not measurements on the target machine.
    vram_bandwidth_Bps=224e9,
    ram_bandwidth_Bps=25e9,
    pcie_bandwidth_Bps=7.5e9,
    ssd_bandwidth_Bps=100e6,
    gpu_flops=1.0e12,
    cpu_flops=50e9,
)

T4_RESEARCH_ESTIMATE = HardwareLimits(
    vram_bandwidth_Bps=320e9,
    ram_bandwidth_Bps=25e9,
    pcie_bandwidth_Bps=12e9,
    ssd_bandwidth_Bps=500e6,
    gpu_flops=8.1e12,
    cpu_flops=100e9,
)
