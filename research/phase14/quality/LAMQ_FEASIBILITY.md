# Phase14 — LAMQ feasibility

Источник: `ShinMegamiBoson/lookatmyquant` commit `42cd33945fe88e9908b16f2dfe5f41d025f16cb0`, package `0.7.0`, MIT repo license; лицензии весов отдельно.

**Вердикт: BLOCKED/NEGATIVE для локальной проверки на T4, не incompatible для всех конфигураций вообще.**

Measured facts:

- CUDA/Triton dependencies уже близки к pinned: torch `2.14.1+cu130`, transformers `5.20.2`, triton `3.8.0`; GPU Tesla T4 `sm_75`.
- После установки `python3-dev` synthetic tests запустились: `8 failed, 6 passed, 14 subtests passed`.
- Критическая ошибка T4: Triton `OutOfResources: shared memory Required 73728/81920/147456, Hardware limit 65536` в QSA group scoring и sparse attention replay paths, включая `kv_len4096` для bf16/q8_0/q4_0. Это measured incompatibility long-context kernels на sm_75 в текущем виде.
- Полная загрузка 11.8/14.0GB не выполнялась: на VM свободно только около6GB, compact disk footprint publisher — около19.77/21.94GB. Нет fake compatibility и нет unverified requantization.
- CUDA Qwen4 runtime документирован как single-sequence text generation. Continuous batching в README относится к packed Inkling на Apple MLX, не является evidence для Qwen4 CUDA. Поэтому `PARALLEL10_PASS` для LAMQ CUDA остаётся FAIL/UNVERIFIED как minimum blocker.
- RX570/Vulkan upstream не подтверждён.

Publisher benchmark results remain **UNREPRODUCED**. Старый distilled 11.4GB и новые zero-finetune 11.8/14.0GB recipes не смешиваются.
