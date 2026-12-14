# Phase14 Agent4 interrupted handoff

Phase15 replaced priorities before Phase14 packaging was completed. Useful measured local results are preserved here and in `results/phase14/quality/`.

Key measured facts:

- CPS3+CPMLP13+PLEEXC13 controlled downstream: mean-domain KLD 0.299060, worst math 1.005172, top1 0.863866; toy strict generation 3/3 pass, but catastrophic KLD.
- CP2+MLP 33B/row controlled downstream: mean-domain KLD 0.118379, worst math 0.337082, top1 0.922689, pooled PPL ratio 1.039329; toy strict generation 3/3 pass, but quality gates fail.
- Exact BF16 control is exact (-3.3e-07 mean domain KLD, top1 1.0).
- LAMQ Triton QSA kernels measured incompatible on T4 sm_75 for important long-context paths: shared memory requirement 73728/81920/147456 vs hardware 65536.
- Controlled llama-server continuous batching functional at 10 slots, aggregate 19.333 completion tok/s on small completions, but greedy serial exact match only 6/10 at 10 clients; controlled surrogate quality itself poor and this is not UD-IQ1/RX570 evidence.
- Stratified small recovery pilot corrected the old domain-confounded split. At 2870 training positions, endpoint error reduction only 1.44% independent / 0.70% progressive, below positive scaling threshold; do not scale this family without a better objective/data.
- All40 MoE input activations and top8 routing IDs captured for 3584 screening positions in one pass; 40/40 layers complete, raw data outside git at `/home/ubuntu/data/phase14_quality/all40_imatrix`, hashes in `results/phase14/quality/CAPTURE_MANIFEST.json`.

No release candidate resulted from Phase14. Phase15 should reuse the measurements and captures but not treat them as final-quality evidence.
