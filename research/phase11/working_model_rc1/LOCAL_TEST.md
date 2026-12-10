# Phase 11 — LOCAL_TEST

Локальный Ryzen5600+RX570 test сейчас **не запрашивается**: нет integrated RC1 artifact, который можно честно передать пользователю для end-to-end измерения.

Когда Agent1 предоставит integrated runtime и точную artifact identity, минимальный local protocol должен быть:

1. записать exact physical bytes и SHA256 всех model files;
2. target-only greedy baseline и speculative greedy run на identical prompts;
3. verify output exact equality, rollback/KV/GDN correctness и per-domain accepted tokens/step;
4. measure end-to-end accepted output tokens/s, RSS RAM, VRAM, SSD traffic и load time;
5. не использовать synthetic kernel/drafter-only speed как model speed;
6. сохранить CSV/JSON и логи генерации.

PR38 содержит preliminary `LOCAL_MICROBENCH.ps1`, но до integrated target+draft artifact он не является RC1 validation.
