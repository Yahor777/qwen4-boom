# External MTP draft resident-under-streaming runtime fix

Status: **bounded diagnostic patch validated compile/startup and required for the completed external streaming matrix; default OFF; not canonical integration**.

## Проблема

Production-shaped streaming target использует process-wide `LLAMA_BOOM_STREAM_EXPERTS=1`. External MTP draft загружается в том же процессе после target. В неисправленном runtime этот же env применялся и к draft model, но speculative draft context намеренно получает `moe_cache_size = 0` потому что MoE cache принадлежит target context. Результат — external sidecar вообще не мог загрузиться в streaming mode:

```text
llama_init_from_model: failed to initialize the context: streamed MoE experts require a nonzero MoE cache size
common_speculative_init_result: failed to create MTP context
srv load_model: failed to create MTP context
```

Это не quality failure и не evidence против MTP economics; это runtime compatibility blocker.

## Patch

`llama-spec-draft-resident-streamfix-v1.patch` добавляет default-off diagnostic env:

- `LLAMA_BOOM_SPEC_DISABLE_DRAFT_EXPERT_STREAM=1`

Когда флаг включён, external draft model загружается с временно unset `LLAMA_BOOM_STREAM_EXPERTS`; сразу после load target env восстанавливается. Поэтому draft experts остаются resident в draft model, как ожидается для малого sidecar, а target streaming semantics не меняются.

Границы:

- patch applies only to external draft model loading (`has_draft`);
- integrated MTP on the same target model is not solved by this patch;
- env manipulation is initialization-time only and not a per-request runtime switch;
- no canonical enablement.

## Validation already completed

- exact preimage sha256 `2aa4b3b954c9658b276a3e4476b167fc8643bfb49e45e36b251cf333ed681e8e` bytes `152,704`;
- postimage sha256 `9a8004b4bdd97c46e5e1dbbea4ef256f7cd5f1f74cb42ec85294d18ce3b6947b` bytes `153,229`;
- patch sha256 `53bdc6ebe6a01f4c85c6e9b92935f031c9c34aff236a2c029fa4db7d49c5aa7c`;
- patch apply/reverse dry-run PASS;
- `cmake --build build-vulkan --target llama-server -j8` PASS;
- manual Vulkan streaming server startup with q3d6 target + rv64-europlus draft PASS;
- one bounded math n16 request produced exact same token array/hash as no-spec control: token sha256 `3fd7cb15d7fe5857edc45c9eebbf3b683a943dec5807be3cf4f19008c7b44988`; draft metrics 10 drafted / 5 accepted.

The completed rv64 streaming matrix using this patch is documented in `../mtp_reconstruction_accepted_token_lane/DECISION.md`: greedy exactness PASS 4/4 for nmax1/nmax2 and repeats, but accepted-output economics negative (`0.819x` server decode and `1.247x` process-read bytes/output for nmax2). That result is diagnostic-only and not an RX570 claim.

No owner PC, no canonical integration, no weakening of exactness.
