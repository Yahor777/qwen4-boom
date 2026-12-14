# MoE ablation runtime diagnostic

`moe_ablate_env_v1.patch` sha256 `951aac5e79548f557b2272a46ec52c64ec5021a95ac49809894a81d10054a3fc` adds diagnostic env `LLAMA_BOOM_MOE_ABLATE_LAYERS` to qwen4exp. It accepts comma-separated zero-based layer ids or `all` and scales routed MoE output to zero after the normal expert computation. It is a quality-probe only: it does not reduce reads/compute and must not be canonicalized as a performance feature.

Local compile validation: `/tmp/build-v9joint-vulkan` `llama-server` target completed successfully after applying the patch. Reverse dry-run validation passed against the patched source. A one-chunk smoke PPL probe with layer0 masked moved PPL from 8.0582 baseline-shaped smoke to 9.7521, confirming the mask has an effect; this is not a quality result because the configuration and baseline were not matched rigorously.
