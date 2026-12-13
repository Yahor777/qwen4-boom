"""Joint feasibility frontier per owner math-first gate: compute for candidate representations
packed params / active scan bytes per token / memory placement vs strict gates, with accepted-token
amortization as explicit variable. No training — arithmetic + measured quality evidence only."""

import json

# strict simultaneous gates (owner spec)
GATES = dict(
    ram_bytes=2*1024**3, vram_bytes=3*1024**3, ssd_bps=100_000_000,
    target_toks=100, package_bytes=20_000_000_000,
    rx570_theoretical_bw=224e9, rx570_realistic_frac=(0.5, 0.7),
    host_bw_optimistic=50e9, host_bw_realistic=40e9,
)

# measured/owner-pinned constants (PR65 ledger + owner math-first gate)
C = dict(
    dense_nonrouted_scan_per_token=1_777_373_696,   # core active scan bytes/token current compressed
    inactive_scan=297_066_656, routed_total=13_841_203_200,
    ple_packed=3_232_072_536, vision=614_194_528, package_current=19_761_910_616,
    expert_active_scan_current=432_537_600,          # per owner: existing active expert scan
    fullkv_f16_per_seq_128k=25*(1024**3)/10,         # 2.5GiB per seq at 128k (10x128Ki = 25GiB total)
    kv_q4_one_owner_10x1Mi=5.625*1024**3,
    pooled_indexer_per_layer_cell=2560,
    ssm_recurrent_per_seq=66_165_146,
)

def scan_budget_per_token(bw_gbs, toks=100):
    return bw_gbs / toks

print("=== strict per-token scan budgets ===")
for frac in GATES['rx570_realistic_frac']:
    bw = GATES['rx570_theoretical_bw']*frac
    print(f"RX570 {frac:.0%} theoretical: {bw/1e9:.1f} GB/s -> {scan_budget_per_token(bw)/1e6:.1f} MB/token TOTAL scan budget")
print(f"host optimistic 50GB/s -> {scan_budget_per_token(50e9)/1e6:.0f} MB/token if host-scanned")
print()

# amortization: speculative accepted-token yield amortizes a scan over multiple outputs
print("=== amortization frontier (scan bytes/token = raw scan / yield) ===")
for raw_scan_mb in [1777, 1000, 500, 250, 100]:
    for yld in [1, 2, 3, 4]:
        eff = raw_scan_mb/yld
        fits70 = eff*100 <= 0.7*224e9/1e6
        print(f"raw {raw_scan_mb}MB scan, yield {yld}: effective {eff:.0f}MB/token -> {'FITS 70%' if fits70 else 'fails'}")
print()

# existing measured quality evidence cost of reducing scan
print("=== measured quality cost per scan-reduction lever (from program evidence) ===")
evidence = [
 ("dense core current compressed", 1777, "baseline compressed, quality ALREADY FAIL vs BF16 (KLD 0.2-0.43 vs UDQ3 0.05)"),
 ("output head q4 uniform", -0.063*1000, "+0.0084 KLD downstream measured for 63.57MB/token saving"),
 ("bank16 student experts", None, "0.22 chain relL2sq composite/3layers — fatal, tested-family closed"),
 ("CLA KV sharing", None, "frozen adaptation closed decisively; retrain infeasible in budget"),
]
for name, scan, note in evidence:
    print(f"  {name}: {note}")
print()

print("=== core arithmetic blocker ===")
need70 = 1e9*(1777.373696e6/1e9 - 0.7*224e9/100/1e9)
print(f"even at ZERO quality cost, dense nonrouted scan alone must drop from 1777MB to <1568MB/token at 70% ideal — and to <1120 at 50%")
print(f"with yield-2 amortization requirement halves; yield-4 quarters — but accepted-token yield unmeasured at production quality")
print(f"PLUS attention KV strict-RAM failure at 128Kx10seq (q4 one-owner 5.6GiB > 5GiB combined)")
print(f"PLUS SSD 100MB/s decimal vs cold traffic")
