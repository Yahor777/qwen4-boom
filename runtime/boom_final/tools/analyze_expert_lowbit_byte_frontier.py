#!/usr/bin/env python3
"""Static expert low-bit byte frontier: type-size arithmetic only, no quality/runtime claim."""
import json
import time
from pathlib import Path

OUT = Path(__file__).resolve().parents[3] / 'results' / 'boom_final' / 'EXPERT_LOWBIT_BYTE_FRONTIER.json'
Q3_PAYLOAD = 1351680
TYPES = {
    'q3_K_production': {'type_size_per_256': 110, 'bits_per_weight': 110*8/256},
    'q2_K': {'type_size_per_256': 84, 'bits_per_weight': 84*8/256},
    'iq2_xxs': {'type_size_per_256': 66, 'bits_per_weight': 66*8/256},
    'iq1_m': {'type_size_per_256': 56, 'bits_per_weight': 56*8/256},
    'iq1_s': {'type_size_per_256': 50, 'bits_per_weight': 50*8/256},
}
# RX570 long trace cumulative replay from MOE_FREQUENCY_MISS_DISTRIBUTION.json.
CUMULATIVE_MB = {1: 159.7374965010291, 2: 101.19251702440458, 3: 70.97147991767127, 4: 53.367712555130844}
STEADY_RANGES_MB = {'cache4GiB_rx570_long': (38.0, 51.0), 'cache5GiB_rx570_long': (24.0, 39.0)}
UNIQUE_RATIO = {'batch1': 1.0, 'batch2': 1.627, 'batch3': 2.063}


def main():
    q3 = TYPES['q3_K_production']['type_size_per_256']
    rows = []
    for name, info in TYPES.items():
        ratio = info['type_size_per_256']/q3
        entry = dict(info)
        entry.update({
            'payload_bytes_per_expert_read': round(Q3_PAYLOAD*ratio),
            'byte_ratio_vs_q3k': ratio,
            'traffic_saving_vs_q3k': 1 - ratio,
            'cumulative_replay_mb_per_token': {str(k): v*ratio for k, v in CUMULATIVE_MB.items()},
            'steady_range_mb_per_token': {k: [lo*ratio, hi*ratio] for k, (lo, hi) in STEADY_RANGES_MB.items()},
            'ideal_batch_scan_per_output_mb': {},
            'required_mean_accepted_positions_at_cache5_hi39_for_14mb': 2.063*39.0*ratio/14.0,
        })
        for batch, unique_ratio in UNIQUE_RATIO.items():
            positions = {'batch1': 1.0, 'batch2': 2.0, 'batch3': 3.0}[batch]
            entry['ideal_batch_scan_per_output_mb'][batch] = {
                'cache4_hi51': 51.0*ratio*unique_ratio/positions,
                'cache5_hi39': 39.0*ratio*unique_ratio/positions,
                'assumption': '100% acceptance/positions denominator; no rollback/checkpoint/compute/physical amplification',
            }
        rows.append((name, entry))
    out = {
        'schema': 'qwen4boom.expert-lowbit-byte-frontier.v1',
        'status': 'STATIC_BYTE_ARITHMETIC_ONLY_NOT_QUALITY_KERNEL_OR_TARGET_SPEED_PROOF',
        'created_epoch': time.time(),
        'method': 'Production routed expert tensors are uniformly Q3_K. Payload scales exactly by ggml type_size/256 because tensor shapes are unchanged. Cache traffic baselines come from offline RX570-long ClassLRU replay; cumulative rows include warmup. Batch rows use measured full-width unique routed ratios 1.627/2.063 and ideal positions denominator.',
        'production_expert_payload_bytes_q3k': Q3_PAYLOAD,
        'types': dict(rows),
        'interpretation': [
            'Q2_K alone cannot reach 14 MB/accepted token in these cache/batch scenarios.',
            'IQ1-range compression plus large cache and high accepted-token yield is the first byte arithmetic that approaches the provisional expert budget, but homogeneous IQ1/IQ2 quality is already known negative and Polaris/Vulkan kernel cost is unproven.',
            'At cache5GiB high-end 39 MB/token, required mean accepted positions in a batch3 verifier are impossible for Q3/Q2/IQ2_XXS and about 2.93/2.61 for IQ1_M/IQ1_S before all other traffic and overhead. This is a boundary condition, not a candidate proof.',
            'Frequency-tiering alone is bounded by MOE_FREQUENCY_MISS_DISTRIBUTION.json and is not represented here.'
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({'output': str(OUT)}, indent=2))


if __name__ == '__main__':
    main()
