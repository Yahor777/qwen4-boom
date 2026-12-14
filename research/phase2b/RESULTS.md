# Phase 2B results: functional compression, strict bounds, and decision inputs

## 1. Scope

Phase 2B did not build a production runtime and did not weaken the original constraints. It corrected methodological defects from Phase 2, re-measured representative functional-compression hypotheses, and tested whether any hypothesis supplies enough evidence to justify a larger implementation phase.

Units: bytes internally; SSD target exactly 100,000,000 bytes/s; memory/cache in GiB unless explicitly marked decimal GB.

## 2. Environment and reproducibility

Repository branch: `devin/phase2b-functional-limits`. Main was not modified or merged.

Relevant measurements were produced with local artifacts already present on the VM; models were not downloaded again. Activation collection used the locally patched llama.cpp imatrix tool in `/home/ubuntu/repos/llama.cpp`, not an upstream contribution. Research activation dump: `/home/ubuntu/data/qwen4_activation_dump_2048`, 2048 rows per tensor. Layer-0 hashes:

- gate activations SHA256 `2237d53a822907d2d940cec4bc709eb0f00aea0e9c24af95d1b6e62a4b206014`;
- routed ids SHA256 `75b2b7e482ad6ffa7f9b842a1cf9cdea7d0d5d81ee87662ebae5192b7b58cbe1`;
- BF16 PLE GGUF SHA256 after all patching/restoration `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49`, exactly matching the Phase 2 artifact hash.

Main scripts:

- `experiments/phase2b_cache_lp.py`;
- `experiments/phase2b_cache_lp_validation.py`;
- `experiments/phase2b_speculation_traffic.py`;
- `experiments/phase2b_expert_functional.py`;
- `experiments/phase2b_ple_mixed_eval.py`;
- `experiments/phase2b_prepare_domain_texts.py`;
- `experiments/phase2b_domain_ppl.py`;
- `experiments/phase2b_domain_mixed_runner.sh`.

Router validation: reconstructed top-8 experts exactly matched captured ids for all 2048 layer-0 rows. This confirms that the captured tensor is the router input and that llama.cpp top-k normalization semantics were reproduced correctly for the measured rows.

### Main reproduction commands

Representative commands (paths are session-local absolute paths):

```bash
python3 experiments/phase2b_cache_lp.py
python3 experiments/phase2b_cache_lp.py --tokens 64 --out results/phase2b/cache_lp_64tokens.json
python3 experiments/phase2b_cache_lp_validation.py
python3 experiments/phase2b_speculation_traffic.py
python3 experiments/phase2b_expert_functional.py --layers 0 --max-tokens 1024 --joint-passes 0 --dump /home/ubuntu/data/qwen4_activation_dump_2048 --out results/phase2b/expert_functional_layer0_1024_independent.json
python3 experiments/phase2b_expert_functional.py --layers 10 --max-tokens 512 --joint-passes 0 --dump /home/ubuntu/data/qwen4_activation_dump_2048 --out results/phase2b/expert_functional_layer10_512_independent.json
python3 experiments/phase2b_expert_functional.py --layers 39 --max-tokens 512 --joint-passes 0 --dump /home/ubuntu/data/qwen4_activation_dump_2048 --out results/phase2b/expert_functional_layer39_512_independent.json
python3 experiments/phase2b_prepare_domain_texts.py
python3 experiments/phase2b_domain_ppl.py
./experiments/phase2b_domain_mixed_runner.sh
python3 experiments/ngram_surrogate_eval.py --text data/phase2b/math_2048.txt --method scalar_lloyd_1bit_rms --backup /home/ubuntu/models/qwen4-ista/ngram_row_backup_math_all1.npz --out results/phase2b/domain_all1_math.json
python3 experiments/ngram_surrogate_eval.py --text data/phase2b/math_2048.txt --method scalar_lloyd_2bit_rms --backup /home/ubuntu/models/qwen4-ista/ngram_row_backup_math_all2.npz --out results/phase2b/domain_all2_math.json
```

Seeds are explicit in scripts where random saliency or randomized validation is used. Deterministic experiments do not consume random seeds.

## 3. Corrected performance bounds

The old count-based Belady approximation was not a strict byte-aware bound. It was replaced with exact-object fractional interval LP. LP is an optimistic relaxation, not a strict system limit. A constructed counterexample has fractional LP optimum 8 versus exhaustive integer optimum 6, proving that it can overestimate integral cache performance.

For the bounded 32-token teacher-forced WikiText trace:

| cache | LP hit bytes | LP miss MB/token | bandwidth-only upper bound |
|---|---:|---:|---:|
| 0.5 GiB | 0.728 | 103.0 | 0.970 tok/s |
| 1.0 GiB | 0.787 | 80.75 | 1.238 tok/s |
| 2.0 GiB | 0.787 | 80.75 | 1.238 tok/s |
| 4.0 GiB | 0.787 | 80.75 | 1.238 tok/s |

A 64-token stability check increases reuse but not enough: LP hit bytes at 1 GiB is 0.811 with 71.40 MB/token (1.401 tok/s); at 4 GiB, 0.842 with 59.78 MB/token (1.673 tok/s). Thus cold-start artifacts explain part of the deficit but not the two-orders-of-magnitude gap.

Flattening in the 32-token table is a trace-length/cold-miss artifact and should not be generalized. These numbers still exclude compute, latency, IOPS, dense weights, KV/state, staging, allocator behavior and real generation.

Perfect-window traffic reuse for non-overlapping oracle windows:

| window length | unique MB/position | ideal accepted tok/s |
|---:|---:|---:|
| 1 | 378.40 | 0.264 |
| 2 | 290.22 | 0.345 |
| 4 | 223.42 | 0.448 |
| 8 | 172.58 | 0.579 |
| 16 | 129.76 | 0.771 |
| 32 | 92.92 | 1.076 |

At 75% useful acceptance the 32-token ideal falls to 0.807 accepted tok/s; at 50%, 0.538. Therefore even idealized speculation does not reach the necessary <1 MB/accepted-token traffic condition for 100 tok/s.

## 4. Expert neuron/channel pruning

Measured layers: 0 (1024 rows), 10 and 39 (512 rows each). Errors are relative routed-MoE output error, before downstream propagation. Shared expert is excluded from this routed-component measurement.

Output-contribution pruning, direct/independent-refit:

| layer | width 448 | 384 | 256 | 192 | 128 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| 0 direct | 0.155 | 0.242 | 0.393 | 0.466 | 0.553 | 0.653 |
| 0 refit | 0.154 | 0.239 | 0.382 | 0.448 | 0.523 | 0.600 |
| 10 direct | 0.259 | 0.378 | 0.570 | 0.649 | 0.734 | 0.832 |
| 10 refit | 0.261 | 0.382 | 0.576 | 0.657 | 0.744 | 0.845 |
| 39 direct | 0.148 | 0.237 | 0.399 | 0.489 | 0.584 | 0.709 |
| 39 refit | 0.149 | 0.236 | 0.390 | 0.475 | 0.563 | 0.679 |

Width 256 is a 2x expert-width reduction but causes about 39–57% routed-output error. Width 128 is a 4x reduction and causes 55–73%. This is a strong negative screen for cheap static pruning at the compression ratios needed to approach 10 GB.

Saliency at layer 0 width 256 showed activation, routing-weighted activation and output contribution around 0.39–0.40 direct error; pure weight magnitude was worse (0.623). This matters, but does not rescue the compression ratio.

## 5. Joint compression / cross-expert compensation

Cheap coordinate correction over active neighbors did not improve held-out layer error in the tested setup. It sometimes worsened error because the correction problem is ill-conditioned and sample-limited. This is not a mathematical impossibility proof for all joint compression methods, but there is currently no evidence of the required >=20% improvement over strong independent baselines at equal bytes.

Conclusion: joint cooperative compression remains possible in theory, but cheap screening failed. Continuing it requires a better estimator and more diverse calibration data, not runtime construction.

## 6. Variable compute / reduced active experts

Fixed renormalized top-k routed-output errors:

| layer | k=1 | k=2 | k=4 | k=6 |
|---|---:|---:|---:|---:|
| 0 | 1.343 | 0.859 | 0.423 | 0.182 |
| 10 | 2.186 | 1.328 | 0.661 | 0.328 |
| 39 | 1.878 | 1.163 | 0.566 | 0.262 |

Even k=6 produces 18–33% routed-component error. Router probability mass concentrated in the top experts is much lower than output contribution because expert output magnitudes differ. Dynamic top-k may reduce active compute/SSD traffic for some tokens, but it does not reduce stored weight bytes and the measured approximation error is large.

## 7. PLE mixed precision and broader domain evidence

Head-level mixed precision at about 3.36 decimal GB failed the <=1% WikiText validation screen:

- heads 0,1,2 as 2-bit: 4.5872 vs BF16 4.4655 (+2.73%);
- heads 8,9,10 as 2-bit: 4.6264 (+3.60%);
- heads 0,8,9 as 2-bit: 4.6231 (+3.53%);
- all rows 2-bit: 4.5161 (+1.13%);
- all rows 1-bit: 4.5926 (+2.85%).

Small-domain probes exposed a larger hidden failure. BF16 versus heads-0,1,2 mixed PLE:

| domain | BF16 PPL | mixed h012 PPL | change |
|---|---:|---:|---:|
| JavaScript | 2.1541 | 2.1394 | -0.68% |
| JSON/tool-like | 1.0691 | 1.0657 | -0.32% |
| math | 3.5519 | 4.4792 | +26.11% |
| Polish | 5.2514 | 5.2974 | +0.88% |
| Python | 2.2821 | 2.2733 | -0.39% |
| Russian | 7.2866 | 7.3437 | +0.78% |

Small negative changes are noise-level and must not be interpreted as improvements. The math-domain result is decisive evidence that WikiText-only validation hides domain-specific degradation. Scalar ablations on the math probe are worse: all-rows 2-bit PPL 4.1102 (+15.72%) and all-rows 1-bit PPL 4.6420 (+30.70%) versus BF16 3.5519. This means the failure is primarily low-bit PLE quantization itself, not merely the selected mixed allocation.

These are small numerical PPL probes, not execution correctness or capability benchmarks, but they are sufficient to reject the tested compression configurations under the stated no-hidden-degradation requirement.

## 8. Storage Pareto frontier

Decimal GB before tokenizer/metadata/container overhead; 1-bit PLE is 2.880 GB and non-expert core is 3.418 GB:

| expert width fraction | PLE | total decimal GB | layer-0 direct routed error | fits 10 GB before metadata |
|---:|---|---:|---:|---|
| 1.0 | 1-bit | 18.407 | 0.000 | no |
| 1.0 | 2-bit | 20.967 | 0.000 | no |
| 0.875 | 1-bit | 16.893 | 0.155 | no |
| 0.75 | 1-bit | 15.380 | 0.242 | no |
| 0.5 | 1-bit | 12.352 | 0.393 | no |
| 0.375 | 1-bit | 10.839 | 0.466 | no |
| 0.25 | 1-bit | 9.325 | 0.553 | nominally yes |
| 0.125 | 1-bit | 7.812 | 0.653 | nominally yes |

Only width 25% and below nominally fit 10 GB before metadata when paired with 1-bit PLE, but both components have independently measured severe quality degradation. There is no evidence that their errors cancel; independent destructive errors should not be assumed additive in either direction without end-to-end measurement.

## 9. Best confirmed candidate

The best measured quality/size candidate remains the Phase 2 configuration:

**ISTA IQ3_XXS core + scalar Lloyd 2-bit PLE**, logical size about 19.53 GiB (about 20.97 decimal GB) and WikiText heldout PPL 7.5805 versus 7.4901 BF16 PLE (+1.21%). This is still twice the storage target and lacks code/math/multilingual/long-context capability proof. Phase 2B does not improve the confirmed size/quality point.

## 10. Overall Phase 2B conclusion

No tested mathematical representation closes the gap to the original combined target. The strongest barriers are independent and compounding:

1. quality-preserving expert storage reduction is not demonstrated;
2. low-bit PLE compression has hidden domain degradation;
3. exact-object optimistic cache bounds remain orders of magnitude above SSD bandwidth requirements;
4. idealized expert reuse/speculation does not fix the bandwidth deficit;
5. reducing active experts causes large output error and does not reduce stored model bytes.

Therefore Phase 2B strengthens, rather than overturns, the Phase 2 NO-GO for production runtime under the unchanged constraints.
