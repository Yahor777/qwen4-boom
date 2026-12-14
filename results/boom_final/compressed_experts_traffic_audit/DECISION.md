# DECISION: compressed-experts traffic artifact audit

Статус: **CORRECTIONS REQUIRED**. Artifact `COMPRESSED_EXPERT_TRAFFIC_CEILING.json` sha256 `46929f14984fecc63ce07ca68e71770f5344f5610080b0d750cc2996a2ffec8e` можно использовать только как coarse first-order ID-only sensitivity screen, не как exact ClassLRU replay и не как strict ceiling.

Коротко:

- Arithmetic внутри JSON consistent; `1,351,680B` действительно соответствует homogeneous q3d6/denseC full expert pair (`901,120+450,560`).
- Simplified single-group/cpu_share0 ClassLRU replay в целом соответствует runtime policy, но это не exact replay исходных traces.
- Главная correctness error: `n_ids==8` не isolates decode. T4 rows содержат 2 leading layer39 prompt-tail records: истинно 111 complete sweeps, не `111.05`. Owner rows содержат 3 leading layer39 records plus trailing partial sweep: чисто evidenced 62 complete sweeps, не `62.525`.
- T4 traces — KarLex IQ1_S, heterogeneous 3-group/cpu_share0.5 provenance; replaying them as homogeneous q3d6/denseC cache is transfer assumption, not measured target replay.
- Capacity idealized upward by about one slot plus alignment/padding; tiny compressed vectors charged zero bytes; routing/future hidden state held fixed. Поэтому reduction factors не strict ceiling.
- Owner `pdh`/`warm` traces byte-identical and correctly caveated, but duplicate rows remain in JSON and must be counted once.
- Script/JSON mismatch: committed script не emits `trace_provenance_note`/`ordering_evidence`, writes `/tmp`, uses wall-clock/absolute paths; artifact hash not byte-reproducible from script.

Bottom line: qualitative signal remains potentially important (`k1/k2` large traffic reduction, `k4` moderate), but exact numbers need sweep-aware corrected replay and nonzero tiny-vector/target-routing accounting before any implementation or strict claim. No compressed-experts implementation or duplicate probes were run.

Details and machine-readable findings: `COMPRESSED_EXPERT_TRAFFIC_AUDIT.json`.
